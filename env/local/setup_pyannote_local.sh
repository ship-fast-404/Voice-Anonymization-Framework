#!/bin/bash
# Local (Windows / Git Bash) diarization environment for the demo UI: conda env with pyannote.audio 4.
#   bash env/local/setup_pyannote_local.sh            (~5 min)
# Then download the gated pipeline once (accept the terms of pyannote/speaker-diarization-community-1 first):
#   HF_TOKEN=hf_... "$ROOT/envs/pyannote/python.exe" -c "from pyannote.audio import Pipeline; Pipeline.from_pretrained('pyannote/speaker-diarization-community-1')"
set -uo pipefail
ROOT="${ROOT:-/c/anon-local}"
CONDA="${CONDA:-$USERPROFILE/miniconda3/Scripts/conda.exe}"
ENV="$ROOT/envs/pyannote"
PYW="$(cygpath -w "$ENV")\\python.exe"
TORCH_SPEC="torch==2.7.1 torchaudio==2.7.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

mkdir -p "$ROOT/envs"
[ -d "$ENV" ] || "$CONDA" create -y -p "$(cygpath -w "$ENV")" python=3.10
"$PYW" -m pip install --upgrade pip
"$PYW" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"
"$PYW" -m pip install "pyannote.audio==4.0.7" soundfile scipy
"$PYW" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX"     # re-pin in case a requirement moved torch
"$PYW" - <<'EOP'
import torch, pyannote.audio
print("pyannote env OK: torch", torch.__version__, "cuda", torch.cuda.is_available(), "pyannote.audio", pyannote.audio.__version__)
EOP
echo "== done: $ENV"
