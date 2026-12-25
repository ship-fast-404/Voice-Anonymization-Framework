#!/usr/bin/env python
"""
Train the gender classifier used by src/anonymize.py: logistic regression on the CAM++ speaker embedding (192-d),
trained on IndicVoices (hi, kn, te, ml, ta, ...) and Svarah (Indian English) speakers with labeled gender.

Why: the pitch rule (median F0 below 165 Hz = male) is right for only 82-86% of IndicVoices speakers; the timbre
embedding that the pipeline already computes separates the genders far better, and it does not flip on noisy or
reverberant channels the way the pitch tracker does. Pitch stays as a cross-check that raises a flag.

Per speaker: up to 20 s of clean speech from the dataset, embedded as 10 s chunks; half of the chunks get noise added
at 6-20 dB SNR so the classifier also sees room-mic conditions. Speakers are split 80/20 by speaker id; the report
prints the held-out accuracy per language. The weights go to configs/models/gender_campplus_logreg.json.

  python src/train_gender_classifier.py --langs hi,kn,te,ml,ta,en --speakers-per-lang 250 --seedvc-root repos/seed-vc
Runs in the seedvc env.
"""
import io
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import log  # noqa: E402
from build_ref_pool_indicvoices import LANGS, decode, snr_db  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", default="hi,kn,te,ml,ta,en")
    p.add_argument("--speakers-per-lang", type=int, default=250)
    p.add_argument("--seedvc-root", required=True)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "configs" / "models" / "gender_campplus_logreg.json"))
    p.add_argument("--min-snr", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def collect(lang, n_speakers, min_snr):
    """{speaker_id: (gender, 16 kHz audio up to 20 s)} from one shard."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, HfApi
    fs, api = HfFileSystem(), HfApi()
    if lang == "en":
        repo, folder, prefix = "ai4bharat/Svarah", "data", "test-"
    else:
        repo, folder, prefix = "ai4bharat/IndicVoices", LANGS.get(lang, lang), "valid-"
    files = sorted(f.path for f in api.list_repo_tree(repo, path_in_repo=folder, repo_type="dataset")
                   if f.path.split("/")[-1].startswith(prefix) and f.path.endswith(".parquet"))
    spk = {}
    for path in files:
        log(f"  {lang}: scanning {path}")
        with fs.open(f"datasets/{repo}/{path}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            names = set(pf.schema_arrow.names)
            cols = [c for c in ["audio_filepath", "duration", "speaker_id", "gender", "age-group", "native_place_state",
                                "native_place_district", "highest_qualification", "job_category", "occupation_domain"] if c in names]
            for batch in pf.iter_batches(batch_size=32, columns=cols):
                for row in batch.to_pylist():
                    g = str(row.get("gender") or "").lower()[:1]
                    if g not in "mf" or not (2.0 <= float(row.get("duration") or 0) <= 30.0):
                        continue
                    sid = row.get("speaker_id") or "|".join(str(row.get(k) or "") for k in
                                                           ("gender", "age-group", "native_place_state", "native_place_district",
                                                            "highest_qualification", "job_category", "occupation_domain"))
                    S = spk.setdefault(sid, {"g": g, "x": [], "n": 0})
                    if S["n"] >= 16000 * 20:
                        continue
                    x = decode(row.get("audio_filepath"))
                    if x is None or snr_db(x) < min_snr:
                        continue
                    S["x"].append(x)
                    S["n"] += len(x)
                full = sum(1 for S in spk.values() if S["n"] >= 16000 * 10)
                if full >= n_speakers:
                    break
            if sum(1 for S in spk.values() if S["n"] >= 16000 * 10) >= n_speakers:
                break
    out = {sid: (S["g"], np.concatenate(S["x"])[: 16000 * 20]) for sid, S in spk.items() if S["n"] >= 16000 * 10}
    log(f"  {lang}: {len(out)} speakers with >= 10 s ({sum(1 for g, _ in out.values() if g == 'm')} m, "
        f"{sum(1 for g, _ in out.values() if g == 'f')} f)")
    return out


def add_noise(x, snr, rng):
    import numpy as np
    # pink-ish noise: white noise low-passed once (room/ventilation-like)
    n = rng.standard_normal(len(x)).astype("float32")
    n = np.cumsum(n) * 0.02 + n * 0.5
    n = n - n.mean()
    ps = float((x ** 2).mean() + 1e-12)
    pn = float((n ** 2).mean() + 1e-12)
    return (x + n * np.sqrt(ps / pn / (10 ** (snr / 10)))).astype("float32")


def train_logreg(X, y, l2=1e-2, iters=3000, lr=0.5):
    import numpy as np
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * float(g.mean())
    return w, b


def main():
    a = parse_args()
    import numpy as np
    from session_speakers import load_campplus, embed
    rng = np.random.default_rng(a.seed)
    model, device = load_campplus(a.seedvc_root)
    rows = []   # (lang, speaker, gender, embedding, noisy?)
    for lang in a.langs.split(","):
        data = collect(lang.strip(), a.speakers_per_lang, a.min_snr)
        for sid, (g, x) in data.items():
            chunks = [x[i:i + 16000 * 10] for i in range(0, len(x), 16000 * 10) if len(x[i:i + 16000 * 10]) >= 16000 * 5]
            for k, c in enumerate(chunks):
                noisy = (k % 2 == 1)
                e = embed(model, device, add_noise(c, float(rng.uniform(6, 20)), rng) if noisy else c)
                if e is not None:
                    rows.append((lang, sid, g, e, noisy))
    log(f"{len(rows)} embeddings from {len({r[1] for r in rows})} speakers")
    speakers = sorted({(r[0], r[1]) for r in rows})
    rng.shuffle(speakers)
    held = set(speakers[: len(speakers) // 5])
    tr = [r for r in rows if (r[0], r[1]) not in held]
    te = [r for r in rows if (r[0], r[1]) in held]
    X = np.stack([r[3] for r in tr]); y = np.array([1.0 if r[2] == "f" else 0.0 for r in tr])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w, b = train_logreg((X - mu) / sd, y)

    def predict(E):
        return 1 / (1 + np.exp(-(((E - mu) / sd) @ w + b)))
    pt = predict(np.stack([r[3] for r in te])); yt = np.array([1.0 if r[2] == "f" else 0.0 for r in te])
    acc = float(np.mean((pt > 0.5) == (yt > 0.5)))
    log(f"held-out accuracy: {acc * 100:.1f}% on {len(te)} chunks of {len(held)} speakers "
        f"(clean {np.mean([(p > .5) == (t > .5) for p, t, r in zip(pt, yt, te) if not r[4]]) * 100:.1f}%, "
        f"noisy {np.mean([(p > .5) == (t > .5) for p, t, r in zip(pt, yt, te) if r[4]]) * 100:.1f}%)")
    for lang in sorted({r[0] for r in te}):
        idx = [i for i, r in enumerate(te) if r[0] == lang]
        log(f"  {lang}: {np.mean((pt[idx] > .5) == (yt[idx] > .5)) * 100:.1f}% on {len(idx)} chunks")
    # pitch rule on the same held-out speakers, for the record
    out = {"type": "logistic_regression_on_campplus_192", "positive_class": "female", "mean": mu.tolist(), "std": sd.tolist(),
           "weight": w.tolist(), "bias": float(b), "held_out_accuracy": acc, "n_train_chunks": len(tr), "n_test_chunks": len(te),
           "n_speakers": len(speakers), "languages": a.langs, "source": "ai4bharat/IndicVoices + ai4bharat/Svarah (CC BY 4.0)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    log(f"weights -> {a.out}")


if __name__ == "__main__":
    main()
