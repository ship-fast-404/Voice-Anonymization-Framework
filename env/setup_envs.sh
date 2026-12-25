#!/bin/bash
# ---------------------------------------------------------------------------
# One-time environment setup (run where there is internet; on a cluster, the master node). Creates under $BENCH_ROOT:
#   repos/seed-vc      Seed-VC checkout
#   envs/pyannote      conda env for diarization (pyannote.audio 4)
#   envs/seedvc        conda env for the converter and the UI
#
# Torch: TORCH_INDEX / TORCH_SPEC pick the build. cu128 (default) runs on Hopper and the RTX PRO 6000 (sm_120);
# a GB10 (sm_121) needs the cu130 build: TORCH_INDEX=https://download.pytorch.org/whl/cu130 TORCH_SPEC="torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1"
#
# Usage:  BENCH_ROOT=$PWD bash env/setup_envs.sh      (from the project folder; default BENCH_ROOT=$HOME/anon-bench)
# ---------------------------------------------------------------------------
set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-$HOME/anon-bench}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1}"
PY="${PY_VERSION:-3.10}"

mkdir -p "$BENCH_ROOT"/{envs,repos,hf_cache,models,runs,dataset}
cd "$BENCH_ROOT"
source "$BENCH_ROOT/env/conda_env.sh" || exit 1

echo "== cloning Seed-VC"
[ -d repos/seed-vc ] || git clone https://github.com/Plachtaa/seed-vc.git repos/seed-vc

# ---------------------------------------------------------------------------
echo "== env 1/2: pyannote (diarization)"
[ -d envs/pyannote ] || conda create -y -p "$BENCH_ROOT/envs/pyannote" "python=$PY"
P="$BENCH_ROOT/envs/pyannote/bin/python"
"$P" -m pip install --upgrade pip
"$P" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"
"$P" -m pip install "pyannote.audio==4.0.7" soundfile scipy
"$P" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"      # re-assert in case a dependency moved torch
"$P" - <<'PY'
import torch, pyannote.audio
print("pyannote env OK: torch", torch.__version__, "cuda", torch.version.cuda, "pyannote.audio", pyannote.audio.__version__)
PY

# ---------------------------------------------------------------------------
echo "== env 2/2: seedvc (conversion, UI)"
[ -d envs/seedvc ] || conda create -y -p "$BENCH_ROOT/envs/seedvc" "python=$PY"
P="$BENCH_ROOT/envs/seedvc/bin/python"
"$P" -m pip install --upgrade pip
"$P" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"
# drop torch pins (installed above), GUI / evaluation-only packages
grep -viE '^(torch|torchvision|torchaudio|gradio|FreeSimpleGUI|sounddevice|resemblyzer|jiwer|--)' \
    repos/seed-vc/requirements.txt > "$BENCH_ROOT/seedvc_requirements_filtered.txt"
"$P" -m pip install -r "$BENCH_ROOT/seedvc_requirements_filtered.txt"
"$P" -m pip install soundfile scipy imageio-ffmpeg "gradio<6" "huggingface-hub<1.0" hydra-core omegaconf pyarrow librosa
"$P" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"
"$P" - <<'PY'
import torch, torchaudio, transformers, librosa, munch, einops, yaml, gradio
print("seedvc env OK: torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "gradio", gradio.__version__)
PY

echo
echo "== done. Next: export HF_TOKEN=<your token> (accept the terms of pyannote/speaker-diarization-community-1 first); bash env/stage_models.sh"
