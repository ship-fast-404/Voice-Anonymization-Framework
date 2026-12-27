#!/bin/bash
# Anonymize recordings with the CURRENT version (v2).
#
#   cd <this folder>
#   export input_folder=/path/to/recordings      # one session folder (audio files at its top level) or a dataset of sessions
#   bash run_v2.sh
#
# Output: <input_folder>_anonymized_v2/ (or $output_folder) with the same files, anonymized, plus anonymization_targets.csv.
# Settings (pipeline, language, speakers at most, ...) come from configs/run.env; variables exported in the shell override
# them for one run, e.g.  NUM_SPEAKERS=1 bash run_v2.sh  for dictation,  LANGUAGE=hi bash run_v2.sh  for a fixed language.
set -euo pipefail
cd "$(dirname "$0")"
source ./run_common.sh v2
[ -x envs/pyannote/bin/python ] && [ -x envs/seedvc/bin/python ] || { echo "ERROR: environments missing; run: bash setup.sh"; exit 1; }
BENCH_ROOT="$PWD" bash jobs/anonymize_dataset.sbatch
echo
echo "== v2 done: $OUT_DIR"
