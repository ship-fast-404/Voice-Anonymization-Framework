#!/bin/bash
# Anonymize recordings with the PREVIOUS version (v1, legacy/v1/): for reproduction and comparison only.
#
#   cd <this folder>
#   export input_folder=/path/to/recordings      # one session folder (audio files at its top level) or a dataset of sessions
#   bash run_v1.sh
#
# Output: <input_folder>_anonymized_v1/ (or $output_folder). v1 forces 2 speakers per recording (its NUM_SPEAKERS default),
# uses DiariZen and its 12 Hindi reference voices; see legacy/v1/README.md for its known problems.
set -euo pipefail
cd "$(dirname "$0")"
source ./run_common.sh v1
[ -x envs/diarizen/bin/python ] && [ -x envs/seedvc/bin/python ] || { echo "ERROR: environments missing; run: bash setup.sh   (not --v2-only)"; exit 1; }
[ -f legacy/v1/configs/run.local.env ] || { echo "ERROR: legacy/v1/configs/run.local.env missing; run: bash setup.sh"; exit 1; }
echo "note: this is the legacy version (v1); the current one is run_v2.sh"
# v1's own 12 Hindi reference voices (legacy/v1/refs), its code (PIPE) and its forced 2 speakers; envs and models shared
PIPE="$PWD/legacy/v1" BENCH_ROOT="$PWD" REF_POOL="$PWD/legacy/v1/refs" NUM_SPEAKERS="${NUM_SPEAKERS:-2}" bash legacy/v1/jobs/anonymize_dataset.sbatch
echo
echo "== v1 done: $OUT_DIR"
