#!/usr/bin/env python
"""
Stage 1 - Speaker diarization with pyannote/speaker-diarization-community-1, timed per file. Runs in the `pyannote` env.

--max-speakers is a ceiling (the pipeline passes DIAR_MAX_SPEAKERS, default 4): the model decides how many speakers it
hears. The count is never forced; forcing it merges similar voices into one cluster. For every wav it writes <id>.rttm and
appends one JSON record (duration, wall time, GPU memory, speech per speaker, optional DER against reference RTTMs) to
<log-dir>/diarization_records.jsonl.

Audio is read with soundfile and handed to the pipeline in memory, so TorchCodec is not needed. The model is looked up
in the Hugging Face cache (HF_HOME/hub by default), so the compute nodes can run offline once it is downloaded.
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (Timer, JsonlWriter, env_info, gpu_peak_mem_mb, gpu_reset_peak,
                    list_wavs, wav_duration_s, log, write_json, now_iso, cuda_sync)

DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav-dir", required=True)
    p.add_argument("--out-rttm-dir", required=True, help="where <id>.rttm hypotheses are written")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face id of a pyannote.audio diarization pipeline")
    p.add_argument("--cache-dir", default=None, help="hub-style cache holding the model (default: HF_HUB_CACHE, HF_HOME/hub)")
    p.add_argument("--max-speakers", type=int, default=None,
                   help="upper bound on the number of speakers (default: the model's own). A ceiling, not a forced count")
    p.add_argument("--min-speakers", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="accepted for the job scripts; the pipeline sets its own")
    p.add_argument("--ref-rttm-dir", default=None, help="reference RTTMs (<id>_SPEAKER.rttm) to compute DER")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", default=None, help="i/N - process every N-th file starting at i (parallel workers)")
    p.add_argument("--files", default=None, help="text file with wav names to process")
    p.add_argument("--no-warmup", action="store_true", help="skip the warm-up pass on the first file")
    p.add_argument("--tag", default="", help="free-text tag stored in every record")
    return p.parse_args()


class Diarizer:
    """(wav path, sess_name) -> pyannote Annotation, with the RTTM written to rttm_out_dir."""

    def __init__(self, args, rttm_out_dir):
        import torch
        from pyannote.audio import Pipeline
        token = os.environ.get("HF_TOKEN") or None
        # The converter exports HF_HUB_CACHE for Seed-VC's own cache, which would redirect the lookup (fatal offline):
        # look where the model actually is.
        repo_dir = "models--" + args.model.replace("/", "--")
        candidates = [args.cache_dir, os.environ.get("HF_HUB_CACHE"),
                      str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"),
                      str(Path.home() / ".cache" / "huggingface" / "hub")]
        cache = next((c for c in candidates if c and (Path(c) / repo_dir).is_dir()), None)
        self.pipe = Pipeline.from_pretrained(args.model, token=token, cache_dir=cache)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe.to(self.device)
        self.kw = {}
        if args.max_speakers:
            self.kw["max_speakers"] = int(args.max_speakers)
        if args.min_speakers:
            self.kw["min_speakers"] = int(args.min_speakers)
        self.rttm_out_dir = Path(rttm_out_dir)

    def __call__(self, wav_path, sess_name=None):
        import torch
        import soundfile as sf
        x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        if sr != 16000:
            from scipy.signal import resample_poly
            x, sr = resample_poly(x, 16000, sr).astype("float32"), 16000
        out = self.pipe({"waveform": torch.from_numpy(x)[None], "sample_rate": sr}, **self.kw)
        ann = out.speaker_diarization if hasattr(out, "speaker_diarization") else out
        ann.uri = sess_name or Path(wav_path).stem
        self.rttm_out_dir.mkdir(parents=True, exist_ok=True)
        with (self.rttm_out_dir / f"{ann.uri}.rttm").open("w") as fo:
            for seg, _, spk in ann.itertracks(yield_label=True):
                fo.write(f"SPEAKER {ann.uri} 1 {seg.start:.3f} {seg.end - seg.start:.3f} <NA> <NA> {spk} <NA> <NA>\n")
        return ann


def annotation_stats(ann):
    spk_secs = {}
    n_seg = 0
    for turn, _, spk in ann.itertracks(yield_label=True):
        spk_secs[spk] = spk_secs.get(spk, 0.0) + (turn.end - turn.start)
        n_seg += 1
    return {"n_speakers": len(spk_secs), "n_segments": n_seg,
            "speech_s_by_speaker": {k: round(v, 2) for k, v in spk_secs.items()},
            "speech_s_total": round(sum(spk_secs.values()), 2),
            "speech_s_union": round(ann.get_timeline().support().duration(), 2)}


def compute_der(ref_rttm, hyp_ann, uri):
    try:
        from pyannote.database.util import load_rttm
        from pyannote.metrics.diarization import DiarizationErrorRate
        refs = load_rttm(str(ref_rttm))
        ref = refs.get(uri) or next(iter(refs.values()))
        out = {}
        for collar, skip in ((0.0, False), (0.25, True)):
            m = DiarizationErrorRate(collar=collar, skip_overlap=skip)
            det = m(ref, hyp_ann, detailed=True)
            key = f"der_collar{collar}_{'skipovl' if skip else 'full'}"
            out[key] = round(float(det["diarization error rate"]), 4)
            out[key + "_detail"] = {k: round(float(v), 3) for k, v in det.items() if k != "diarization error rate"}
        out["ref_n_speakers"] = len(ref.labels())
        return out
    except Exception as e:
        return {"der_error": repr(e)}


def main():
    args = parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_rttm = Path(args.out_rttm_dir)
    out_rttm.mkdir(parents=True, exist_ok=True)
    rec_path = log_dir / "diarization_records.jsonl"
    writer = JsonlWriter(rec_path)

    info = env_info()
    info["stage"] = "diarization"
    info["args"] = vars(args)
    log(f"env: {json.dumps(info)}")

    t_load = {}
    with Timer(t_load, "model_load_s"):
        pipeline = Diarizer(args, str(out_rttm))
    log(f"pipeline loaded in {t_load['model_load_s']:.1f}s on {info.get('gpu_name', 'cpu')}")
    load_mem = gpu_peak_mem_mb()

    wavs = list_wavs(args.wav_dir, args.limit, args.shard, args.files)
    if not wavs:
        sys.exit(f"no wav files found in {args.wav_dir}")
    log(f"{len(wavs)} files to diarize")

    jobs = [(wavs[0], True)] if not args.no_warmup else []
    jobs += [(w, False) for w in wavs]

    stage_start = now_iso()
    total_audio, total_wall = 0.0, 0.0
    n_ok, n_fail = 0, 0
    for idx, (wav, warm) in enumerate(jobs):
        file_id = wav.stem
        dur, sr, ch = wav_duration_s(wav)
        gpu_reset_peak()
        rec = {"stage": "diarization", "tag": args.tag, "file": file_id, "path": str(wav),
               "duration_s": round(dur, 3), "sample_rate": sr, "channels": ch, "warmup": warm,
               "model": args.model, "started": now_iso()}
        try:
            cuda_sync()
            t0 = time.perf_counter()
            ann = pipeline(str(wav), sess_name=file_id)
            cuda_sync()
            wall = time.perf_counter() - t0
            rec.update({"ok": True, "wall_s": round(wall, 3), "rtf": round(wall / dur, 5),
                        "gpu_peak_mem_mb": gpu_peak_mem_mb()})
            rec.update(annotation_stats(ann))
            if args.ref_rttm_dir:
                from common import find_rttm
                ref = find_rttm(args.ref_rttm_dir, file_id)
                if ref is not None:
                    rec.update(compute_der(ref, ann, file_id))
            if not warm:
                total_audio += dur
                total_wall += wall
                n_ok += 1
            log(f"[{idx + 1}/{len(jobs)}] {file_id} dur={dur:.0f}s wall={wall:.1f}s rtf={wall / dur:.3f} "
                f"spk={rec.get('n_speakers')} {'(warm-up)' if warm else ''}"
                + (f" DER={rec.get('der_collar0.0_full')}" if 'der_collar0.0_full' in rec else ""))
        except Exception as e:
            import traceback
            rec.update({"ok": False, "error": repr(e), "traceback": traceback.format_exc()})
            n_fail += 1
            log(f"[{idx + 1}/{len(jobs)}] {file_id} FAILED: {e!r}")
        rec["finished"] = now_iso()
        writer.write(rec)

    summary = {
        "stage": "diarization", "tag": args.tag, "env": info, "model": args.model,
        "model_load_s": round(t_load["model_load_s"], 3), "gpu_mem_after_load_mb": load_mem,
        "started": stage_start, "finished": now_iso(),
        "n_files_ok": n_ok, "n_files_failed": n_fail,
        "audio_hours": round(total_audio / 3600, 4), "wall_hours": round(total_wall / 3600, 4),
        "aggregate_rtf": round(total_wall / total_audio, 5) if total_audio else None,
        "audio_hours_per_wall_hour": round(total_audio / total_wall, 3) if total_wall else None,
        "records": str(rec_path),
    }
    write_json(log_dir / "diarization_summary.json", summary)
    log(f"SUMMARY {json.dumps(summary)}")
    writer.close()


if __name__ == "__main__":
    main()
