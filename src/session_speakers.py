#!/usr/bin/env python
"""
Stage 1b - One set of speakers per session from the diarization of ALL its channels.

A sub-folder of the dataset (a "group") holds time-aligned recordings of one consultation: doctor-side mic, patient-side
mic, center mic, phone. Each file was diarized on its own (uncapped, ceiling --max-speakers). This step turns those
per-file results into one session-wide speaker list and writes, for every file, an RTTM whose labels are the SAME
persons (P1, P2, ...) at the SAME times, so that src/anonymize.py --groups --trust-labels gives each person one target
voice in every channel. Runs inside the `seedvc` env (CAM++ timbre embeddings).

Per group:
  1. per file and cluster: speech time, CAM++ embedding, median pitch; the file's signal-to-noise ratio
  2. within a file, merge clusters that are the same voice. Rule (calibrated on two-mic consultations): a cluster
     joins the voice it is most similar to when that similarity beats the similarity between the file's two main
     voices by --merge-margin. Fragments of a speaker (crosstalk, a laugh, a turned head) score 0.8-0.9 against their
     speaker; two different people score 0.6-0.76 against each other.
  3. master = the file with the most distinct voices (ties: the cleanest file); its voices are the persons
  4. every other file's voices are matched to the persons by time overlap (the channels are aligned), with the
     embedding as fallback; a voice that matches no person becomes a new person (the master can gain, never lose)
  5. per file, a person is present when the file has energy in that person's turns; absent persons are left out of
     that file's RTTM (their turns become background in the conversion); uncertain cases are flagged, never dropped

Output: <out-rttm-dir>/<id>.rttm per file and <out-rttm-dir>/session_speakers.json (per group: master, persons,
per-file mapping, merges, presence, alignment, flags).

  python src/session_speakers.py --work runs/ds1 --rttm-dir runs/ds1/rttm_hyp --out-rttm-dir runs/ds1/rttm_session \
         --seedvc-root repos/seed-vc
"""
import os
import sys
import csv
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_rttm, merge_segments, log, write_json  # noqa: E402

MERGE_MARGIN = 0.03   # same-voice rule: cos(fragment, voice) >= cos(main voice A, main voice B) + margin
LINK_OVERLAP = 0.5    # a voice is a person when >= this fraction of its speech lies inside the person's turns
LINK_COS = 0.5        # embedding fallback when the time overlap is inconclusive (unaligned files)
PRESENT_DB = 6.0      # a person is present in a file when its turns have energy this far above the file's noise floor
PRESENT_FRAC = 0.3    # ... for at least this fraction of the turn frames
ALIGN_MAX_S = 5.0     # offsets beyond this mean the files are not the same recording


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True, help="run folder with manifest.csv and wav/ (from anonymize_dataset.py stage)")
    p.add_argument("--rttm-dir", default=None, help="per-file diarization RTTMs (default <work>/rttm_hyp, then <work>/rttm)")
    p.add_argument("--out-rttm-dir", required=True, help="session RTTMs (one per file, shared person labels)")
    p.add_argument("--seedvc-root", required=True, help="Seed-VC checkout (CAM++ weights in its checkpoints cache)")
    p.add_argument("--merge-margin", type=float, default=MERGE_MARGIN)
    p.add_argument("--link-overlap", type=float, default=LINK_OVERLAP)
    p.add_argument("--link-cos", type=float, default=LINK_COS)
    p.add_argument("--merge-gap", type=float, default=0.3)
    p.add_argument("--pad", type=float, default=0.1)
    p.add_argument("--min-seg", type=float, default=0.5)
    return p.parse_args()


# --------------------------------------------------------------------------- #
def load16(path):
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 16000, sr).astype("float32")
    return np.ascontiguousarray(x)


def frame_db(x, hop=800):
    import numpy as np
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    r = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(r)


def load_campplus(seedvc_root):
    """CAM++ speaker encoder as Seed-VC uses it (funasr/campplus), without loading the generator."""
    import torch
    root = Path(seedvc_root).resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("HF_HUB_CACHE", str(root / "checkpoints" / "hf_cache"))
    from modules.campplus.DTDNN import CAMPPlus
    from huggingface_hub import hf_hub_download
    ck = hf_hub_download("funasr/campplus", "campplus_cn_common.bin", cache_dir="./checkpoints")
    model = CAMPPlus(feat_dim=80, embedding_size=192)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.eval().to(device), device


def embed(model, device, w16):
    import torch
    import torchaudio
    if len(w16) < 16000:
        return None
    w = torch.from_numpy(w16)[None].to(device)
    feat = torchaudio.compliance.kaldi.fbank(w, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    with torch.no_grad():
        e = model(feat.unsqueeze(0))
    e = torch.nn.functional.normalize(e, dim=-1)[0].float().cpu().numpy()
    return e


def speech_of(x, segs, max_s=60.0):
    import numpy as np
    pieces, tot = [], 0.0
    for a, b in segs:
        pieces.append(x[int(a * 16000):int(b * 16000)])
        tot += b - a
        if tot > max_s:
            break
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype="float32")


def cos(a, b):
    import numpy as np
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def union(segs):
    out = []
    for a, b in sorted(segs):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlap_s(segs_a, segs_b):
    """Seconds shared by two segment lists."""
    a, b = union(segs_a), union(segs_b)
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def dur_s(segs):
    return sum(b - a for a, b in union(segs))


def subtract(segs, cover):
    """Parts of `segs` not covered by `cover` (both lists of (start, end))."""
    out = []
    cover = union(cover)
    for a, b in union(segs):
        cur = a
        for c, d in cover:
            if d <= cur:
                continue
            if c >= b:
                break
            if c > cur:
                out.append((cur, min(c, b)))
            cur = max(cur, d)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def shift(segs, lag, dur):
    return [(max(0.0, a + lag), min(dur, b + lag)) for a, b in segs if b + lag > 0 and a + lag < dur]


def align_lag(x_ref, x, max_s=ALIGN_MAX_S):
    """Time offset (s) of x relative to x_ref by envelope cross-correlation (10 ms hops). (lag, peak quality)."""
    import numpy as np
    from scipy.signal import fftconvolve
    hop = 160
    def env(y):
        n = len(y) // hop
        e = np.abs(y[:n * hop].reshape(n, hop)).mean(1)
        return (e - e.mean()) / (e.std() + 1e-9)
    e0, e1 = env(x_ref), env(x)
    n = min(len(e0), len(e1))
    if n < 100:
        return 0.0, 0.0
    maxlag = int(max_s * 100)
    cc = fftconvolve(e0[:n], e1[:n][::-1], mode="full")
    mid = n - 1
    seg = cc[mid - maxlag: mid + maxlag + 1]
    k = int(np.argmax(seg))
    lag_frames = k - maxlag
    quality = float(seg[k] / n)
    return -lag_frames * hop / 16000.0, quality   # positive: x starts later than x_ref


# --------------------------------------------------------------------------- #
def analyse_file(fid, wav, rttm, model, device, a):
    """Clusters of one file: segments, speech, embedding, pitch; the file's noise floor and SNR."""
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anonymize import estimate_f0_hz
    import torch
    x = load16(wav)
    dur = len(x) / 16000.0
    db = frame_db(x)
    floor = float(np.percentile(db, 10)) if len(db) else -90.0
    snr = float(np.percentile(db, 90) - floor) if len(db) else 0.0
    segs = merge_segments(read_rttm(rttm), a.merge_gap, a.pad, a.min_seg, dur)
    voices = {}
    for spk, lst in segs.items():
        w = speech_of(x, lst)
        f0 = estimate_f0_hz(torch.from_numpy(w)[None]) if len(w) >= 16000 else None
        voices[spk] = {"segs": lst, "speech": dur_s(lst), "emb": embed(model, device, w), "f0": f0, "merged": []}
    return {"id": fid, "x": x, "dur": dur, "floor": floor, "snr": snr, "voices": voices}


def merge_same_voice(st, model, device, margin, flags):
    """Within one file: a cluster joins the voice it resembles most when that similarity beats the mutual similarity
    of the file's main voices by `margin`. Returns the kept voices (re-embedded after merging)."""
    v = st["voices"]
    order = sorted(v, key=lambda s: -v[s]["speech"])
    kept = order[:2]
    for c in order[2:]:
        sims = {k: cos(v[c]["emb"], v[k]["emb"]) for k in kept}
        sims = {k: s for k, s in sims.items() if s is not None}
        mutual = max((cos(v[p]["emb"], v[q]["emb"]) or 0.0) for i, p in enumerate(kept) for q in kept[i + 1:]) if len(kept) > 1 else None
        if sims and mutual is not None and max(sims.values()) >= mutual + margin:
            k = max(sims, key=sims.get)
            v[k]["segs"] = sorted(v[k]["segs"] + v[c]["segs"])
            v[k]["speech"] = dur_s(v[k]["segs"])
            v[k]["merged"].append({"cluster": c, "speech_s": round(dur_s(v[c]["segs"]), 1), "cos": round(sims[k], 3),
                                   "mains_cos": round(mutual, 3)})
            del v[c]
        else:
            kept.append(c)
            flags.append({"file": st["id"], "voice": c, "reason": f"extra voice kept ({dur_s(v[c]['segs']):.1f} s): "
                          f"best similarity {max(sims.values()) if sims else float('nan'):.2f} does not beat the main voices' "
                          f"{mutual if mutual is not None else float('nan'):.2f} + {margin}"})
    for k in kept:
        if v[k]["merged"]:
            w = speech_of(st["x"], v[k]["segs"])
            v[k]["emb"] = embed(model, device, w)
    return kept


def process_group(gname, files, model, device, a, out_dir):
    import numpy as np
    flags = []
    states = []
    for fid, wav, rttm in files:
        st = analyse_file(fid, wav, rttm, model, device, a)
        st["kept"] = merge_same_voice(st, model, device, a.merge_margin, flags)
        states.append(st)
        log(f"  {fid}: SNR {st['snr']:.0f} dB, {len(st['voices']) + sum(len(x['merged']) for x in st['voices'].values())} clusters "
            f"-> {len(st['kept'])} voices (" + ", ".join(f"{k}={st['voices'][k]['speech']:.0f}s" for k in st["kept"]) + ")")
    # master: most distinct voices, then cleanest
    master = max(states, key=lambda s: (len(s["kept"]), s["snr"]))
    # alignment of every file to the master
    for st in states:
        if st is master:
            st["lag"], st["align_q"], st["aligned"] = 0.0, 1.0, True
            continue
        lag, q = align_lag(master["x"], st["x"])
        st["lag"], st["align_q"] = lag, q
        st["aligned"] = abs(lag) <= ALIGN_MAX_S and q > 0.05
        if not st["aligned"]:
            flags.append({"file": st["id"], "voice": None, "reason": f"not aligned with the master {master['id']} "
                          f"(offset {lag:+.2f} s, quality {q:.2f}): matched by voice only"})
    # persons = master's voices
    persons = {}
    for i, k in enumerate(sorted(master["kept"], key=lambda s: -master["voices"][s]["speech"]), 1):
        v = master["voices"][k]
        persons[f"P{i}"] = {"segs": list(v["segs"]), "emb": v["emb"], "f0": v["f0"], "speech": v["speech"],
                            "from": {master["id"]: k}}
    # other files: voices -> persons by time overlap (aligned) or embedding
    for st in states:
        if st is master:
            continue
        for k in sorted(st["kept"], key=lambda s: -st["voices"][s]["speech"]):
            v = st["voices"][k]
            segs_m = shift(v["segs"], -st["lag"], master["dur"]) if st["aligned"] else v["segs"]
            best, how = None, None
            if st["aligned"] and v["speech"] > 0:
                ov = {p: overlap_s(segs_m, P["segs"]) / max(v["speech"], 1e-6) for p, P in persons.items()}
                p = max(ov, key=ov.get)
                if ov[p] >= a.link_overlap:
                    best, how = p, f"overlap {ov[p]:.2f}"
            if best is None:
                sims = {p: cos(v["emb"], P["emb"]) for p, P in persons.items()}
                sims = {p: s for p, s in sims.items() if s is not None}
                if sims and max(sims.values()) >= a.link_cos:
                    best = max(sims, key=sims.get)
                    how = f"embedding {sims[best]:.2f}"
                    if st["aligned"]:
                        flags.append({"file": st["id"], "voice": k, "reason": f"{k} matched {best} by voice only "
                                      f"({how}); its turns do not coincide with {best}'s"})
            if best is None:
                pid = f"P{len(persons) + 1}"
                persons[pid] = {"segs": list(segs_m), "emb": v["emb"], "f0": v["f0"], "speech": v["speech"], "from": {}}
                best, how = pid, "new person"
                flags.append({"file": st["id"], "voice": k, "reason": f"{k} ({v['speech']:.1f} s) matches no person of the "
                              f"master: new person {pid}, converted with a voice of its own"})
            persons[best]["from"][st["id"]] = k
            v["person"], v["how"], v["segs_master_time"] = best, how, segs_m
            if "embedding" in how or st["aligned"] is False:
                persons[best]["segs"] = union(persons[best]["segs"] + segs_m)   # keep its turns too
    # fill: a channel can hear a person the master misses (a doctor-side mic hears the patient 16-30 dB down and
    # under-detects them). Wherever the master heard nobody, add the turns the other channels assign to each person.
    # Where the master did hear someone, the master's label stands (the fill never overrides it).
    # A gap is filled only when two channels agree on the person, or one near mic (SNR >= 20 dB) hears them: a single
    # noisy room mic also labels background noise as speech.
    master_union = union([seg for P in persons.values() for seg in P["segs"]])
    hop = 0.01
    n_fr = int(master["dur"] / hop) + 2
    votes = {pid: np.zeros(n_fr, dtype=np.int16) for pid in persons}
    strong = {pid: np.zeros(n_fr, dtype=bool) for pid in persons}
    for st in states:
        if st is master or not st["aligned"]:
            continue
        for k, v in st["voices"].items():
            if not v.get("person") or not v.get("segs_master_time"):
                continue
            for a_, b_ in subtract(v["segs_master_time"], master_union):
                i, j = int(a_ / hop), min(n_fr, int(b_ / hop))
                votes[v["person"]][i:j] += 1
                if st["snr"] >= 20:
                    strong[v["person"]][i:j] = True
    filled = {}
    for pid in persons:
        ok = (votes[pid] >= 2) | strong[pid]
        extra, start = [], None
        for i, flag in enumerate(ok):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                extra.append((start * hop, i * hop)); start = None
        if start is not None:
            extra.append((start * hop, n_fr * hop))
        extra = [(a_, b_) for a_, b_ in extra if b_ - a_ >= 0.3]
        if extra:
            persons[pid]["segs"] = union(persons[pid]["segs"] + extra)
            filled[pid] = dur_s(extra)
            master_union = union(master_union + extra)
    for pid, sec in filled.items():
        persons[pid]["speech"] = dur_s(persons[pid]["segs"])
    # pitch (and the embedding used for the gender decision) of every person from the channel where that person is
    # loudest above the floor: on the other person's mic the turns are dominated by bleed-through
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anonymize import estimate_f0_hz
    import torch
    for pid, P in persons.items():
        best, best_level = None, None
        for st in states:
            k = P["from"].get(st["id"])
            if not k:
                continue
            db = frame_db(st["x"])
            idx = [i for a_, b_ in st["voices"][k]["segs"] for i in range(int(a_ / 0.05), min(len(db), int(b_ / 0.05) + 1))]
            if not idx:
                continue
            level = float(np.median(db[idx])) - st["floor"]
            if best_level is None or level > best_level:
                best, best_level = st, level
        if best is not None:
            k = P["from"][best["id"]]
            w = speech_of(best["x"], best["voices"][k]["segs"])
            P["f0"] = estimate_f0_hz(torch.from_numpy(w)[None]) if len(w) >= 16000 else P["f0"]
            e_ = embed(model, device, w)
            if e_ is not None:
                P["emb"] = e_
            P["measured_on"] = best["id"]
            P["level_db"] = round(best_level, 1)
        log(f"  {pid}: +{sec:.0f} s of turns heard by other channels but not by the master")
        if sec > 10:
            flags.append({"file": master["id"], "voice": pid, "reason": f"the master missed {sec:.0f} s of {pid}'s speech that "
                          f"other channels heard (filled in)"})
    # per file: presence of every person, and the session RTTM
    files_out = {}
    for st in states:
        db = frame_db(st["x"])
        present = {}
        lines = []
        for pid, P in persons.items():
            segs = shift(P["segs"], st["lag"], st["dur"]) if st["aligned"] else (
                st["voices"][P["from"][st["id"]]]["segs"] if st["id"] in P["from"] else [])
            segs = [(a_, b_) for a_, b_ in segs if b_ > a_]
            if not segs:
                present[pid] = {"present": False, "why": "no turns in this file"}
                continue
            idx = [i for a_, b_ in segs for i in range(int(a_ / 0.05), min(len(db), int(b_ / 0.05) + 1))]
            frac = float(np.mean(db[idx] > st["floor"] + PRESENT_DB)) if idx else 0.0
            own = st["id"] in P["from"]
            ok = own or frac >= PRESENT_FRAC
            present[pid] = {"present": bool(ok), "energy_frac": round(frac, 2), "own_voice": own}
            if not ok:
                continue
            if not own and frac < 0.6:
                flags.append({"file": st["id"], "voice": pid, "reason": f"{pid} is faint in this file (energy in "
                              f"{frac:.0%} of its turns): converted from this file anyway"})
            for a_, b_ in segs:
                lines.append(f"SPEAKER {st['id']} 1 {a_:.3f} {b_ - a_:.3f} <NA> <NA> {pid} <NA> <NA>\n")
        (out_dir / f"{st['id']}.rttm").write_text("".join(sorted(lines, key=lambda l: float(l.split()[3]))), encoding="utf-8")
        files_out[st["id"]] = {"snr_db": round(st["snr"], 1), "lag_s": round(st["lag"], 3), "aligned": st["aligned"],
                               "voices": {k: {"speech_s": round(v["speech"], 1), "person": v.get("person"), "matched_by": v.get("how"),
                                              "merged_clusters": v["merged"]} for k, v in st["voices"].items()},
                               "persons": present}
    summary = {"master": master["id"],
               "persons": {p: {"speech_s": round(P["speech"], 1), "f0_hz": None if not P["f0"] else round(P["f0"], 1),
                               "measured_on": P.get("measured_on"), "level_db": P.get("level_db"),
                               "emb": None if P.get("emb") is None else [round(float(v), 5) for v in P["emb"]],
                               "in_files": P["from"]} for p, P in persons.items()},
               "files": files_out, "flags": flags}
    log(f"group {gname}: master {master['id']}, {len(persons)} persons: " +
        ", ".join(f"{p}[{P['speech']:.0f}s, {('%.0f Hz' % P['f0']) if P['f0'] else '? Hz'}]" for p, P in persons.items()))
    for fl in flags:
        log(f"CHECK group {gname}: {fl['file']}: {fl['reason']}")
    return summary


def main():
    a = parse_args()
    work = Path(a.work).resolve()
    rttm_dir = Path(a.rttm_dir) if a.rttm_dir else (work / "rttm_hyp" if (work / "rttm_hyp").is_dir() else work / "rttm")
    out_dir = Path(a.out_rttm_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (work / "manifest.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = {}
    for r in rows:
        wav = work / "wav" / f"{r['id']}.wav"
        rttm = rttm_dir / f"{r['id']}.rttm"
        if not rttm.exists():
            log(f"WARNING: no RTTM for {r['id']} in {rttm_dir}: skipped")
            continue
        groups.setdefault(r["group"], []).append((r["id"], wav, rttm))
    model, device = load_campplus(a.seedvc_root)
    result = {}
    for gname, files in groups.items():
        log(f"group {gname}: {len(files)} files")
        result[gname] = process_group(gname, files, model, device, a, out_dir)
    write_json(out_dir / "session_speakers.json", result)
    log(f"session RTTMs for {sum(len(f) for f in groups.values())} files -> {out_dir}")


if __name__ == "__main__":
    main()
