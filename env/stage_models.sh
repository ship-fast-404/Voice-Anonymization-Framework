#!/bin/bash
# Download all model weights into the project root so the pipeline can run offline afterwards.
# Run where there is internet, after env/setup_envs.sh:
#   export HF_TOKEN=hf_xxxxx          # pyannote/speaker-diarization-community-1 is gated: accept its terms first
#   BENCH_ROOT=$PWD bash env/stage_models.sh
# Lands under $BENCH_ROOT:
#   hf_cache/hub/                      the pyannote diarization pipeline
#   repos/seed-vc/checkpoints/         Seed-VC models of both pipelines (+ XLS-R, BigVGAN v2, whisper-small, CAM++)
#   models/seedvc_stock/               the stock XLS-R DiT of the combined pipeline
set -euo pipefail
BENCH_ROOT="${BENCH_ROOT:-$HOME/anon-bench}"
cd "$BENCH_ROOT"
export HF_HOME="$BENCH_ROOT/hf_cache"
[ -n "${HF_TOKEN:-}" ] || echo "WARNING: HF_TOKEN not set - the gated pyannote pipeline download will fail unless you ran huggingface-cli login"

echo "== diarization pipeline"
"$BENCH_ROOT/envs/pyannote/bin/python" - <<'PY'
from pyannote.audio import Pipeline
Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
print("   pyannote/speaker-diarization-community-1 cached")
PY

echo "== Seed-VC models of both pipelines"
CUDA_VISIBLE_DEVICES="" "$BENCH_ROOT/envs/seedvc/bin/python" "$BENCH_ROOT/env/stage_models_seedvc.py" \
    --seedvc-root "$BENCH_ROOT/repos/seed-vc" --models-dir "$BENCH_ROOT/models"

echo
echo "== all models staged. Next: put your data in $BENCH_ROOT/dataset/<sub-folder>/ and run jobs/anonymize_dataset.sbatch"
