#!/bin/bash
# One-time setup of everything both versions need, inside this folder (all of it git-ignored):
#   repos/seed-vc, repos/DiariZen        the voice converter; the diarizer of the legacy version v1
#   envs/seedvc, envs/pyannote           conda envs of the current version v2
#   envs/diarizen                        conda env of v1 (skip with --v2-only)
#   hf_cache/, models/, repos/seed-vc/checkpoints/   all model weights (~30 GB)
#   configs/run.local.env, legacy/v1/configs/run.local.env   settings pointing at these paths
#
# Needs: conda on PATH (or in ~/miniconda3), git, an NVIDIA GPU driver, internet, and a Hugging Face token with the terms
# of these gated models accepted (open the pages while logged in, submit the form):
#   https://huggingface.co/pyannote/speaker-diarization-community-1      (v2)
#   https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM       (v1)
#
#   git clone <repo> && cd <repo>
#   export HF_TOKEN=hf_...        # or: huggingface-cli login
#   bash setup.sh                 # bash setup.sh --v2-only  to skip the legacy version
#
# Safe to re-run: existing envs, clones and models are kept.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
V1=1; [ "${1:-}" = "--v2-only" ] && V1=0
PY="${PY_VERSION:-3.10}"

say() { echo; echo "== $*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: $1 not found"; exit 1; }; }
need git

# ---- conda --------------------------------------------------------------------------------------------------------
CONDA="$(command -v conda || true)"
for c in "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/conda/bin/conda; do
  [ -n "$CONDA" ] || { [ -x "$c" ] && CONDA="$c"; }
done
[ -n "$CONDA" ] || { echo "ERROR: conda not found. Install Miniconda (https://docs.conda.io/en/latest/miniconda.html) and re-run."; exit 1; }
echo "conda: $CONDA"

# ---- torch build for this GPU -----------------------------------------------------------------------------------
# CUDA 12.8 builds run on Hopper / Ada / RTX PRO 6000; a GB10 (compute capability 12.1) needs the CUDA 13.0 builds.
CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)"
if [ -z "${TORCH_INDEX:-}" ]; then
  if [ -n "$CC" ] && awk -v c="$CC" 'BEGIN{exit !(c+0 >= 12.1)}'; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu130; TORCH_SPEC_V2="torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1"
    TORCH_SPEC_DIAR="torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0"
  else
    TORCH_INDEX=https://download.pytorch.org/whl/cu128; TORCH_SPEC_V2="torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1"
    TORCH_SPEC_DIAR="$TORCH_SPEC_V2"
  fi
fi
echo "GPU compute capability: ${CC:-unknown}  -> torch from $TORCH_INDEX"

# ---- token --------------------------------------------------------------------------------------------------------
export HF_HOME="$ROOT/hf_cache"
mkdir -p "$HF_HOME" envs repos models runs
if [ -n "${HF_TOKEN:-}" ]; then
  printf "%s" "$HF_TOKEN" > "$HF_HOME/token"; chmod 600 "$HF_HOME/token"
elif [ ! -f "$HF_HOME/token" ] && [ ! -f "$HOME/.cache/huggingface/token" ]; then
  echo "WARNING: no Hugging Face token (export HF_TOKEN=hf_...). The gated models cannot be downloaded without it."
fi

# ---- repos ------------------------------------------------------------------------------------------------------
say "repositories"
[ -d repos/seed-vc ] || git clone https://github.com/Plachtaa/seed-vc.git repos/seed-vc
if [ "$V1" = 1 ]; then
  [ -d repos/DiariZen ] || git clone --recurse-submodules https://github.com/BUTSpeechFIT/DiariZen.git repos/DiariZen
  ( cd repos/DiariZen && git submodule update --init --recursive >/dev/null 2>&1 || true )
fi

mkenv() {  # name
  [ -x "envs/$1/bin/python" ] || "$CONDA" create -y -q -p "$ROOT/envs/$1" "python=$PY"
}

# ---- env: pyannote (v2 diarization) ----------------------------------------------------------------------------
say "env pyannote (v2 diarization)"
mkenv pyannote; P="$ROOT/envs/pyannote/bin/python"
if ! "$P" -c "import pyannote.audio, torch" 2>/dev/null; then
  "$P" -m pip install -q --upgrade pip
  "$P" -m pip install -q $TORCH_SPEC_V2 --index-url "$TORCH_INDEX"
  "$P" -m pip install -q "pyannote.audio==4.0.7" soundfile scipy
  "$P" -m pip install -q $TORCH_SPEC_V2 --index-url "$TORCH_INDEX"
fi
"$P" -c "import torch, pyannote.audio; print('  pyannote env: torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# ---- env: seedvc (conversion, UI; shared by v1 and v2) ----------------------------------------------------------
say "env seedvc (conversion, UI)"
mkenv seedvc; P="$ROOT/envs/seedvc/bin/python"
if ! "$P" -c "import torch, transformers, gradio, librosa, pyarrow" 2>/dev/null; then
  "$P" -m pip install -q --upgrade pip
  "$P" -m pip install -q $TORCH_SPEC_V2 --index-url "$TORCH_INDEX"
  grep -viE '^(torch|torchvision|torchaudio|gradio|FreeSimpleGUI|sounddevice|resemblyzer|jiwer|--)' repos/seed-vc/requirements.txt > runs/seedvc_requirements_filtered.txt
  "$P" -m pip install -q -r runs/seedvc_requirements_filtered.txt
  "$P" -m pip install -q soundfile scipy imageio-ffmpeg "gradio<6" "huggingface-hub<1.0" hydra-core omegaconf pyarrow librosa
  "$P" -m pip install -q $TORCH_SPEC_V2 --index-url "$TORCH_INDEX"
fi
"$P" -c "import torch, transformers; print('  seedvc env: torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

# ---- env: diarizen (v1 diarization) ----------------------------------------------------------------------------
if [ "$V1" = 1 ]; then
  say "env diarizen (v1 diarization)"
  mkenv diarizen; P="$ROOT/envs/diarizen/bin/python"
  if ! "$P" -c "import torch, pyannote.audio, diarizen" 2>/dev/null; then
    "$P" -m pip install -q --upgrade pip
    "$P" -m pip install -q $TORCH_SPEC_DIAR --index-url "$TORCH_INDEX"
    grep -viE '^onnxruntime-gpu' repos/DiariZen/requirements.txt > runs/diarizen_requirements_filtered.txt   # no wheel on arm64; not needed
    "$P" -m pip install -q onnxruntime -r runs/diarizen_requirements_filtered.txt
    ( cd repos/DiariZen && "$P" -m pip install -q -e . )
    if [ -f repos/DiariZen/constraints.txt ]; then
      grep -viE '^(torch|torchaudio|torchvision)([=<>!~ ]|$)' repos/DiariZen/constraints.txt > runs/constraints_notorch.txt || true
      ( cd repos/DiariZen/pyannote-audio && "$P" -m pip install -q -e . -c "$ROOT/runs/constraints_notorch.txt" )
    else
      ( cd repos/DiariZen/pyannote-audio && "$P" -m pip install -q -e . )
    fi
    "$P" -m pip install -q toml soundfile
    "$P" -m pip install -q $TORCH_SPEC_DIAR --index-url "$TORCH_INDEX"
  fi
  "$P" -c "import torch, diarizen; print('  diarizen env: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
fi

# ---- models -----------------------------------------------------------------------------------------------------
say "models (v2): pyannote pipeline, Seed-VC, CAM++, Whisper-small, XLS-R, BigVGAN (~28 GB, cached if present)"
"$ROOT/envs/pyannote/bin/python" - <<'PY'
from pyannote.audio import Pipeline
Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
print("  pyannote/speaker-diarization-community-1 cached")
PY
CUDA_VISIBLE_DEVICES="" "$ROOT/envs/seedvc/bin/python" env/stage_models_seedvc.py --seedvc-root repos/seed-vc --models-dir models 2>&1 | grep -E "^==|->" || true
if [ "$V1" = 1 ]; then
  say "models (v1): DiariZen + wespeaker embedding"
  ( cd repos/DiariZen && "$ROOT/envs/diarizen/bin/python" "$ROOT/legacy/v1/env/stage_models_diarizen.py" --cache-dir "$ROOT/hf_cache/diarizen" 2>&1 | grep -E "^==|OK|FAILED" || true )
fi

# ---- settings ---------------------------------------------------------------------------------------------------
say "settings"
cat > configs/run.local.env <<EOF
# written by setup.sh: this machine's paths (relative paths are under the project folder)
SEEDVC_ROOT=repos/seed-vc
MODELS_DIR=models
HF_HOME=hf_cache
PYANNOTE_PYTHON=envs/pyannote/bin/python
EOF
if [ "$V1" = 1 ]; then
  cat > legacy/v1/configs/run.local.env <<EOF
# written by setup.sh: absolute paths, since the legacy code resolves relative paths under legacy/v1
SEEDVC_ROOT=$ROOT/repos/seed-vc
MODELS_DIR=$ROOT/models
HF_HOME=$ROOT/hf_cache
DIARIZEN_PYTHON=$ROOT/envs/diarizen/bin/python
EOF
fi
echo "  configs/run.local.env$([ "$V1" = 1 ] && echo ' and legacy/v1/configs/run.local.env') written"

echo
echo "== setup complete. Run the current version:   export input_folder=/path/to/recordings; bash run_v2.sh"
[ "$V1" = 1 ] && echo "   the previous version (comparison only):     export input_folder=/path/to/recordings; bash run_v1.sh"
echo "   the UI:                                      envs/seedvc/bin/python app/anon_demo.py   (http://127.0.0.1:7860)"
