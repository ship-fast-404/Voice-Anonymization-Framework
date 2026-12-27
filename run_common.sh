#!/bin/bash
# Shared by run_v1.sh and run_v2.sh: resolve input_folder / output_folder and stage the input as a dataset.
#
#   input_folder   (required) either ONE session folder whose audio files are at its top level (doctor mic, patient mic,
#                  center mic, phone, any format), or a DATASET folder whose sub-folders are sessions.
#                  A session folder that also holds copies of its files in sub-folders is handled: only the top-level
#                  files are used.
#   output_folder  (optional) default: <input_folder>_anonymized_<version>
#
# Sets: ROOT, INPUT, DATASET_DIR (what the pipeline reads), OUT_DIR, RUN_TAG.
set -euo pipefail
VERSION="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT="${input_folder:-${2:-}}"
[ -n "$INPUT" ] || { echo "usage: export input_folder=/path/to/recordings; bash run_${VERSION}.sh   (or: bash run_${VERSION}.sh /path/to/recordings)"; exit 1; }
INPUT="$(cd "$INPUT" 2>/dev/null && pwd)" || { echo "ERROR: input_folder not found: ${input_folder:-$2}"; exit 1; }
OUT_DIR="${output_folder:-${INPUT%/}_anonymized_${VERSION}}"
NAME="$(basename "$INPUT")"
RUN_TAG="${VERSION}_$(echo "$NAME" | tr -c 'A-Za-z0-9_\n' '_')"

is_audio() { case "${1,,}" in *.wav|*.mp3|*.flac|*.m4a|*.aac|*.ogg|*.opus|*.webm|*.wma|*.amr) return 0;; *) return 1;; esac; }
TOP=()
for f in "$INPUT"/*; do [ -f "$f" ] && is_audio "$f" && TOP+=("$f"); done

if [ "${#TOP[@]}" -gt 0 ]; then
  # one session: its top-level audio files are the channels
  DATASET_DIR="$ROOT/runs/${RUN_TAG}_input"
  rm -rf "$DATASET_DIR"; mkdir -p "$DATASET_DIR/$NAME"
  for f in "${TOP[@]}"; do ln -s "$f" "$DATASET_DIR/$NAME/"; done
  echo "input: one session, ${#TOP[@]} channel(s): $(for f in "${TOP[@]}"; do basename "$f"; done | tr '\n' ' ')"
else
  n=$(find "$INPUT" -mindepth 2 -maxdepth 2 -type f | while read -r f; do is_audio "$f" && echo x; done | wc -l)
  [ "$n" -gt 0 ] || { echo "ERROR: no audio files found at the top level of $INPUT or in its sub-folders"; exit 1; }
  DATASET_DIR="$INPUT"
  echo "input: dataset of $(find "$INPUT" -mindepth 1 -maxdepth 1 -type d | wc -l) session folder(s), $n audio files"
fi
echo "output: $OUT_DIR"
export DATASET_DIR OUT_DIR RUN_TAG
