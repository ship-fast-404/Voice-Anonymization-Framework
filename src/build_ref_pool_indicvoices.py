#!/usr/bin/env python
"""
Build a reference-voice pool for one language from AI4Bharat's IndicVoices (hi, kn, te, ml, ta, ...) or Svarah
(Indian English), both CC BY 4.0 with consenting, labeled speakers. Streams the parquet shards from the Hugging Face
Hub (gated: accept the terms of ai4bharat/IndicVoices and ai4bharat/Svarah, and have a token), keeps the clean
utterances of every speaker, and picks --per-gender voices per gender spread over four age buckets (18-30, 30-45,
45-60, 60+; two per bucket by default) and over the pitch range. Each voice is cut to one ~--sec clip (the speaker's
cleanest utterances joined with short pauses), 16 kHz mono, named m<k>_<speaker>.wav / f<k>_<speaker>.wav, with the
gender and age taken from the dataset's metadata (not guessed from pitch). manifest.json has the fields that
src/anonymize.py reads (file, gender, source_file) plus the selection details.

  python src/build_ref_pool_indicvoices.py --lang hi --out-dir refs/hi --shards 2
  python src/build_ref_pool_indicvoices.py --lang en --out-dir refs/en            # Svarah

Runs in the seedvc env (pyarrow, soundfile, torch for the pitch estimate).
"""
import io
import re
import sys
import json
import argparse
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import log  # noqa: E402

LANGS = {"hi": "hindi", "kn": "kannada", "te": "telugu", "ml": "malayalam", "ta": "tamil", "bn": "bengali",
         "mr": "marathi", "gu": "gujarati", "pa": "punjabi", "or": "odia", "as": "assamese", "ur": "urdu"}
BUCKETS = ["18-30", "30-45", "45-60", "60+"]
PITCH_CLASS_HZ = 165.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", required=True, help="hi, kn, te, ml, ta, ... (IndicVoices) or en (Svarah)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--per-gender", type=int, default=8)
    p.add_argument("--per-bucket", type=int, default=2, help="voices per age bucket and gender before filling up")
    p.add_argument("--shards", type=int, default=2, help="parquet shards to scan (about 500 MB and 5000 utterances each)")
    p.add_argument("--split", default="valid", help="IndicVoices split to scan: valid (one shard, ~500 speakers per language) | train")
    p.add_argument("--sec", type=float, default=20.0, help="clip length to aim for (10 s combined prompt, 25 s pipeline L)")
    p.add_argument("--min-snr", type=float, default=25.0, help="utterances below this estimated SNR (dB) are not used")
    p.add_argument("--min-utt", type=float, default=2.0)
    p.add_argument("--max-utt", type=float, default=30.0)
    p.add_argument("--scenario", default="read,extempore",
                   help="comma list; only utterances whose scenario contains one of these words (IndicVoices: Read, Extempore, "
                        "Conversation); '' = any")
    p.add_argument("--max-rows", type=int, default=20000, help="stop scanning after this many rows")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def frame_db(x, hop=800):
    import numpy as np
    n = len(x) // hop
    if n < 2:
        return np.zeros(0)
    r = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(r)


def snr_db(x):
    import numpy as np
    d = frame_db(x)
    return float(np.percentile(d, 90) - np.percentile(d, 10)) if len(d) else 0.0


def bucket_of(age):
    """Map the dataset's age label to one of BUCKETS by its midpoint (handles '18-30', '25-35', '60+', '65')."""
    s = str(age or "").strip().lower()
    nums = [int(n) for n in re.findall(r"\d+", s)]
    if not nums:
        return None
    mid = nums[0] + 5 if s.endswith("+") or len(nums) == 1 else (nums[0] + nums[1]) / 2
    if mid < 30:
        return "18-30"
    if mid < 45:
        return "30-45"
    if mid < 60:
        return "45-60"
    return "60+"


def decode(audio):
    """audio column value ({'bytes', 'path'} or bytes) -> (float32 mono 16 kHz, ok)."""
    import numpy as np
    import soundfile as sf
    b = audio.get("bytes") if isinstance(audio, dict) else audio      # nested {'bytes','path'} or a flat bytes column
    if not b:
        return None
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    except Exception:
        return None
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 16000, sr).astype("float32")
    return np.ascontiguousarray(x)


def robust_f0(x):
    """Median pitch accepted only when the project's tracker and librosa's pyin agree within 20% (clean single-speaker
    clips: either estimator alone makes occasional octave-class errors); None otherwise."""
    import numpy as np
    import torch
    from anonymize import estimate_f0_hz
    t = estimate_f0_hz(torch.from_numpy(x)[None])
    try:
        import librosa
        y = x / (np.abs(x).max() + 1e-8) * 0.9
        f0, _, prob = librosa.pyin(y, fmin=60, fmax=450, sr=16000, frame_length=1024)
        f0 = f0[~np.isnan(f0) & (prob > 0.6)]
        py = float(np.median(f0)) if len(f0) >= 20 else None
    except ImportError:
        py = None
    if t and py and abs(t - py) <= 0.2 * max(t, py):
        return (t + py) / 2
    return None


def scan(a):
    """Stream the shards; return {speaker_id: {"gender", "age", "bucket", "meta", "utts": [(snr, f0, x)]}}."""
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfFileSystem, HfApi
    from anonymize import estimate_f0_hz
    fs, api = HfFileSystem(), HfApi()
    if a.lang == "en":
        repo, folder, prefix = "ai4bharat/Svarah", "data", "test-"
    else:
        repo, folder, prefix = "ai4bharat/IndicVoices", LANGS.get(a.lang, a.lang), f"{a.split}-"
    files = sorted(f.path for f in api.list_repo_tree(repo, path_in_repo=folder, repo_type="dataset")
                   if f.path.split("/")[-1].startswith(prefix) and f.path.endswith(".parquet"))
    if not files:
        sys.exit(f"no parquet shards under {repo}/{folder}")
    import random
    random.Random(a.seed).shuffle(files)
    files = files[:a.shards]
    speakers, rows, kept = {}, 0, 0
    want = [w.strip() for w in a.scenario.lower().split(",") if w.strip()]
    for path in files:
        log(f"scanning {repo}/{path}")
        with fs.open(f"datasets/{repo}/{path}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            names = set(pf.schema_arrow.names)      # top-level columns (pf.schema.names lists parquet leaves: bytes, path, ...)
            cols = [c for c in ["audio_filepath", "bytes", "duration", "speaker_id", "scenario", "task_name", "gender", "age_group",
                                "age-group", "district", "state", "native_place_state", "native_place_district",
                                "highest_qualification", "job_category", "occupation_domain", "lang"] if c in names]
            for batch in pf.iter_batches(batch_size=32, columns=cols):
                for row in batch.to_pylist():
                    rows += 1
                    if rows > a.max_rows:
                        break
                    dur = float(row.get("duration") or 0)
                    if not (a.min_utt <= dur <= a.max_utt):
                        continue
                    scen = str(row.get("scenario") or row.get("task_name") or "").lower()
                    if want and "scenario" in names and not any(w in scen for w in want):
                        continue
                    gender = str(row.get("gender") or "").strip().lower()
                    gender = "male" if gender.startswith("m") else "female" if gender.startswith("f") else None
                    if gender is None:
                        continue
                    age = row.get("age_group") or row.get("age-group")
                    spk = row.get("speaker_id")
                    if not spk:   # Svarah has no speaker id: the same metadata tuple is the same person (good enough for a pool)
                        key = "|".join(str(row.get(k) or "") for k in ("gender", "age-group", "native_place_state", "native_place_district",
                                                                      "highest_qualification", "job_category", "occupation_domain"))
                        spk = "svarah_" + hashlib.sha1(key.encode()).hexdigest()[:8]
                    S = speakers.setdefault(str(spk), {"gender": gender, "age": age, "bucket": bucket_of(age), "utts": [], "secs": 0.0,
                                                       "meta": {k: row.get(k) for k in ("district", "state", "native_place_state",
                                                                                         "native_place_district", "lang") if k in row}})
                    if S["secs"] >= a.sec * 2:          # enough material for this speaker
                        continue
                    x = decode(row.get("audio_filepath") if row.get("audio_filepath") is not None else row.get("bytes"))
                    if x is None or len(x) < 16000 * a.min_utt:
                        continue
                    s = snr_db(x)
                    if s < a.min_snr:
                        continue
                    f0 = robust_f0(x)
                    S["utts"].append((s, f0, x))
                    S["secs"] += len(x) / 16000.0
                    kept += 1
                if rows > a.max_rows:
                    break
        if rows > a.max_rows:
            break
    log(f"scanned {rows} rows, kept {kept} clean utterances from {len(speakers)} speakers "
        f"({sum(1 for S in speakers.values() if S['secs'] >= a.sec)} with >= {a.sec:.0f} s)")
    return speakers


def choose(speakers, a, gender):
    """--per-gender speakers: --per-bucket per age bucket by quality, spreading the pitch, then fill from any bucket."""
    import numpy as np
    cands = {}
    for sid, S in speakers.items():
        if S["gender"] != gender or S["secs"] < a.sec or not S["utts"]:
            continue
        f0s = [f for _, f, _ in S["utts"] if f]
        if not f0s:
            continue
        f0 = float(np.median(f0s))
        # a voice whose pitch class contradicts its labeled gender (a man at 184 Hz, a woman at 160 Hz) would be heard
        # as the other gender: not a target voice for a gender-preserving pipeline
        if (f0 < PITCH_CLASS_HZ) != (gender == "male"):
            continue
        cands[sid] = {"snr": float(np.mean(sorted([u[0] for u in S["utts"]], reverse=True)[:5])),
                      "f0": f0, "bucket": S["bucket"]}
    chosen = []

    def pick_from(pool):
        if not pool:
            return None
        if not chosen:
            return max(pool, key=lambda s: cands[s]["snr"])
        best_snr = max(cands[s]["snr"] for s in pool)
        ok = [s for s in pool if cands[s]["snr"] >= best_snr - 6]    # within 6 dB of the cleanest: spread the pitch
        return max(ok, key=lambda s: min(abs(cands[s]["f0"] - cands[c]["f0"]) for c in chosen))

    for b in BUCKETS:
        for _ in range(a.per_bucket):
            pool = [s for s in cands if cands[s]["bucket"] == b and s not in chosen]
            s = pick_from(pool)
            if s:
                chosen.append(s)
    while len(chosen) < a.per_gender:
        s = pick_from([s for s in cands if s not in chosen])
        if not s:
            break
        chosen.append(s)
    return chosen[:a.per_gender], cands


def cut_clip(S, sec):
    """Join the speaker's cleanest utterances with 0.25 s pauses up to `sec` (+ the last utterance), RMS -23 dBFS."""
    import numpy as np
    pieces, tot = [], 0.0
    gap = np.zeros(int(0.25 * 16000), dtype="float32")
    for snr, f0, x in sorted(S["utts"], key=lambda u: -u[0]):
        pieces += [x, gap]
        tot += len(x) / 16000.0 + 0.25
        if tot >= sec:
            break
    y = np.concatenate(pieces[:-1])
    y = y[: int((sec + 5) * 16000)]
    rms = float(np.sqrt((y ** 2).mean()) + 1e-9)
    y = y * (10 ** (-23 / 20) / rms)
    peak = float(np.abs(y).max())
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype("float32")


def main():
    a = parse_args()
    import soundfile as sf
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    speakers = scan(a)
    manifest = []
    for gender, prefix in (("male", "m"), ("female", "f")):
        chosen, cands = choose(speakers, a, gender)
        if len(chosen) < a.per_gender:
            log(f"WARNING: only {len(chosen)} {gender} voices qualify (want {a.per_gender}); scan more shards (--shards) or lower --min-snr")
        for k, sid in enumerate(chosen, 1):
            S = speakers[sid]
            y = cut_clip(S, a.sec)
            name = f"{prefix}{k}_{re.sub(r'[^A-Za-z0-9]', '', sid)[:16]}.wav"
            sf.write(str(out / name), y, 16000, subtype="PCM_16")
            c = cands[sid]
            manifest.append({"file": name, "source_file": sid, "speaker": sid,
                             "pitch_class": "low" if c["f0"] < PITCH_CLASS_HZ else "high", "f0_hz": round(c["f0"], 1),
                             "snr_db": round(c["snr"], 1), "length_s": round(len(y) / 16000, 1),
                             "gender": gender, "gender_source": "dataset metadata",
                             "age_group": S["age"], "age_bucket": S["bucket"], "language": a.lang,
                             "source": "ai4bharat/Svarah (CC BY 4.0)" if a.lang == "en" else "ai4bharat/IndicVoices (CC BY 4.0)",
                             **{k: v for k, v in S["meta"].items() if v}})
            log(f"  {name}: {gender}, age {S['age']} ({S['bucket']}), {c['f0']:.0f} Hz, SNR {c['snr']:.0f} dB, {len(y) / 16000:.1f} s")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    by = {}
    for m in manifest:
        by.setdefault(m["gender"], {}).setdefault(m["age_bucket"], 0)
        by[m["gender"]][m["age_bucket"]] += 1
    log(f"pool {a.lang}: {len(manifest)} voices -> {out}  (by gender and age bucket: {json.dumps(by)})")


if __name__ == "__main__":
    main()
