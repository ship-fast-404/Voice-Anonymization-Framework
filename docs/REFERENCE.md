# Voice Anonymization: full reference

(The short overview is in the repository [README](../README.md).)

Anonymizes recorded doctor-patient consultations before they leave the hospital: every speaker's voice is replaced by an
anonymous target voice, while **what** was said, the speaker's **gender** and the **language** are kept. Everything is
zero-shot: every model is used as released, nothing is trained on your data.

Two pipelines share all the code. A pipeline is one settings file in `configs/pipelines/`:

| Pipeline | Voice conversion | Target voice | Settings |
|---|---|---|---|
| **`combined`** (default) | Seed-VC V1, stock XLS-R "tiny" DiT, BigVGAN v2 22 kHz, no pitch branch | same gender, too-similar voices skipped, nearest in pitch, least-used (balanced) | 30 steps, guidance 1.0, 10 s prompt, 2 s context |
| **`L`** | Seed-VC V1, 44.1 kHz DiT with F0 conditioning, Whisper-small content encoder | same gender, nearest pitch | 25 steps, guidance 0.7, 25 s prompt, 2 s context |

## How a session is anonymized

A session is one sub-folder of the dataset: the time-aligned recordings of one consultation (for example a doctor-side
mic, a patient-side mic, a center mic and a phone), or a single recording.

1. **Diarization** (`src/diarize.py`, pyannote/speaker-diarization-community-1, env `envs/pyannote`): who speaks when, in
   every file, with a ceiling of `DIAR_MAX_SPEAKERS` speakers (default 4). The count is never forced: forcing it merges
   similar voices into one cluster.
2. **Session speakers** (`src/session_speakers.py`, env `envs/seedvc`): the per-file results become one speaker list.
   Within a file, a cluster joins the voice it resembles most when that similarity beats the similarity between the
   file's two main voices (a fragment of a speaker resembles them more than two people resemble each other). The file
   with the most distinct voices is the master (ties: the cleanest file); the other files' voices are matched to its
   persons by time overlap (embedding as fallback); a voice that matches no person becomes a new person. Turns the
   master missed are filled in when two channels, or one near mic (SNR >= 20 dB), agree. Every file gets the same
   persons at the same turns; a person absent from a file (no energy in their turns there) is left out of that file.
3. **Speaker analysis** (`src/anonymize.py`): each person's pitch and CAM++ embedding are measured on the channel where
   that person is loudest. Gender comes from the embedding classifier (below), language from Whisper-small (the session's
   majority over its files).
4. **Target voice**: one per person for the whole session, from `refs/<language>/`, by the balanced rule (below).
5. **Voice conversion** (Seed-VC): every turn is re-synthesised in the target voice with the same words. Every stretch of
   audio has one owner: short overlaps between padded turns are split at the middle with a 10 ms crossfade, real
   overlapped speech (>= 0.5 s) goes to the longer turn, so nothing is converted twice and summed. A turn whose level on a
   channel is within `--min-speech-db` (2 dB) of that channel's noise floor is not converted: it is inaudible there and
   stays as attenuated background.
6. **Reassembly** on the original timeline (loudness matched, background between turns kept at -20 dB): a 16 kHz wav.

## Gender decision

`configs/models/gender_campplus_logreg.json` is a logistic regression on the CAM++ embedding, trained by
`src/train_gender_classifier.py` on 1266 IndicVoices + Svarah speakers (97.3% on 253 held-out speakers; the pitch rule
at 165 Hz is right for 82-89%). `anonymize.py` decides: classifier and pitch agree -> that gender; they disagree and the
classifier is confident (p >= 0.9) -> classifier; they disagree and the classifier is unsure -> the pitch if it is clear
(outside 150-180 Hz). Every disagreement is flagged in the targets table. Retrain with more speakers:
`envs/seedvc/bin/python src/train_gender_classifier.py --speakers-per-lang 500 --seedvc-root repos/seed-vc`.

## Reference pools and target selection

`refs/<lang>/` for hi, kn, te, ml, ta (IndicVoices) and en (Svarah, Indian English): 8 male + 8 female voices, two per
age bucket (18-30, 30-45, 45-60, 60+), spread over the pitch range, 20-25 s clips of a speaker's cleanest utterances
(SNR >= 25 dB), gender and age from the datasets' metadata, pitch accepted only when two estimators agree, no voice
whose pitch class contradicts its gender. Both datasets are gated on Hugging Face (accept the terms once) and CC BY 4.0.
Rebuild a pool or add a language:
```bash
envs/seedvc/bin/python src/build_ref_pool_indicvoices.py --lang bn --out-dir refs/bn --shards 1
```
Selection (`REF_STRATEGY=balanced`): same gender as the person (hard). A reference whose CAM++ similarity to the person
is 0.60 or more is skipped: on 245 labeled speakers, two clips of the same person score 0.69 or more and different people
of the same gender almost always below (99th percentile 0.66), so the floor removes anything that could pass for the same
person at the cost of about one reference in thirty. Of the remaining voices, the four nearest the person's pitch are the
candidates (a young man gets a young-sounding man, not the pool's deepest voice), and the one used least so far in the run
is taken, ties broken by a hash of session + speaker (reruns are deterministic). Two people in one session never share a
voice. If every same-gender voice were within the floor, the least similar one is taken and flagged; gender is never traded
away. Pipeline L uses `pitch` (same gender, nearest pitch).

## Layout

```
configs/run.env           THE settings file: pipeline, language, speakers, diarizer ceiling, paths, port (edit this)
configs/pipelines/        combined.env, L.env: model, checkpoint and settings of each pipeline
configs/models/           the Seed-VC model config of the combined pipeline, the gender classifier weights
src/diarize.py            wav -> <id>.rttm (pyannote env)
src/session_speakers.py   per-file RTTMs of a session -> one speaker list, session RTTMs (seedvc env)
src/anonymize.py          wav + RTTM -> anonymized wav (one file, a folder, or --groups --trust-labels: a session)
src/anonymize_dataset.py  dataset/<sub-folder>/<files> <-> the pipeline, and back to dataset_anonymized/
src/build_ref_pool_indicvoices.py   a reference pool for a language from IndicVoices / Svarah
src/train_gender_classifier.py      the gender classifier
app/                      the demo UI (anon_demo.py) and its Windows launcher (run_demo.ps1)
jobs/                     anonymize_dataset.sbatch: a dataset folder, locally or on a Slurm cluster
env/                      setup (setup_envs.sh, stage_models.sh, stage_models_seedvc.py), Windows (local/)
refs/<lang>/              target voices with manifest.json
docs/                     this guide and the cluster guide (docs/cluster/)
```

## Setup

**Ubuntu (NVIDIA GPU, conda installed):** everything lives in the project folder (`envs/`, `repos/`, `hf_cache/`,
`models/` are git-ignored).
```bash
export HF_TOKEN=hf_...        # accept https://huggingface.co/pyannote/speaker-diarization-community-1 first
bash setup.sh                 # envs/pyannote, envs/seedvc (+ envs/diarizen for the legacy version; --v2-only skips it),
                              # repos/seed-vc, all models (~30 GB), configs/run.local.env
```
`setup.sh` picks the torch build for the GPU (CUDA 12.8 wheels; CUDA 13.0 wheels on a GB10, compute capability 12.1) and
is safe to re-run. The pieces it calls can be run separately: `env/setup_envs.sh` (environments), `env/stage_models.sh`
(models). It writes `configs/run.local.env` with the paths (relative paths are under the project folder):
```
SEEDVC_ROOT=repos/seed-vc
MODELS_DIR=models
HF_HOME=hf_cache
PYANNOTE_PYTHON=envs/pyannote/bin/python
```

**Laptop (Windows, NVIDIA GPU; 8 GB is enough):**
```powershell
powershell -ExecutionPolicy Bypass -File env\local\setup_local.ps1      # conda env "seedvc", Seed-VC, models of both pipelines
bash env/local/setup_pyannote_local.sh                                   # diarization env
HF_TOKEN=hf_... C:/anon-local/envs/pyannote/python.exe -c "from pyannote.audio import Pipeline; Pipeline.from_pretrained('pyannote/speaker-diarization-community-1')"
```
**Cluster (Slurm; the master node has internet, the compute nodes do not):** copy the repository to `~/anon-bench`, then on
the master node
```bash
bash env/setup_envs.sh                 # conda envs pyannote + seedvc, Seed-VC checkout
export HF_TOKEN=hf_...                 # accept the terms of pyannote/speaker-diarization-community-1 first
bash env/stage_models.sh               # models -> hf_cache/, repos/seed-vc/checkpoints/, models/
```

## Settings: `configs/run.env`

Every run setting is in `configs/run.env`, with comments: `PIPELINE` (`combined` or `L`), `LANGUAGE` (`auto` or a code
such as `hi`), `NUM_SPEAKERS`, `DIAR_MAX_SPEAKERS`, `PROMPT_CAP`, `DATASET_DIR`, `OUT_DIR`, the model and environment
paths and the UI `PORT`. Edit it and run; an empty value means the default. Settings for one machine only go in
`configs/run.local.env` (not in the repository), which overrides `run.env`. For an 8 GB GPU: `PROMPT_CAP=10` lets pipeline L
fit. Order, last wins: default < `run.env` < `run.local.env` < exported variable < command-line flag.

## Run it: a session or a dataset folder

```bash
export input_folder=/path/to/recordings
bash run_v2.sh                                   # -> /path/to/recordings_anonymized_v2/   (run_v1.sh: the legacy version)
```
`input_folder` is one session folder (its audio files at the top level) or a dataset folder whose sub-folders are
sessions, each holding the time-aligned recordings of one consultation. Any audio format; non-wav files are converted to
16 kHz wav and the output keeps the original name with `.wav`. `run_v2.sh` wraps the job script, which can also be
called directly:
```bash
BENCH_ROOT=$PWD DATASET_DIR=/path/to/dataset bash jobs/anonymize_dataset.sbatch   # Ubuntu, from the project folder
sbatch jobs/anonymize_dataset.sbatch                                              # cluster (settings from configs/run.env)
```
Stages: `stage` (safe file ids) -> `diar` (every file) -> `session` (one speaker list per sub-folder) -> `vc` -> `collect`;
`STAGES="vc collect"` re-converts with the existing session RTTMs. The result is `dataset_anonymized/` with the same
structure plus `anonymization_targets.csv` (file, person, gender, target voice, and a `check` column that flags what is
worth a listen: a channel whose own gender estimate disagrees with the person's, a voice matched by embedding only, turns
the master missed and other channels filled in).

## Run it: the UI (single file or a dataset .zip)

```bash
envs/seedvc/bin/python app/anon_demo.py                                  # Ubuntu: then open http://127.0.0.1:7860; Ctrl+C stops it
```
```powershell
powershell -ExecutionPolicy Bypass -File app\run_demo.ps1                # Windows
```
**Single audio:** upload or record one file, choose *Single speaker* or *Several speakers* and the language, press
**Anonymize**. **Dataset folder:** zip the dataset folder and drop the .zip in the tab; the result is offered as
`<name>_anonymized.zip` with the targets table.

## Run it: one file from the command line

```bash
envs/pyannote/bin/python src/diarize.py --wav-dir in --out-rttm-dir out/rttm --log-dir out/logs --max-speakers 4
envs/seedvc/bin/python src/anonymize.py --profile configs/pipelines/combined.env --seedvc-root repos/seed-vc \
    --models-dir models --wav-dir in --rttm-dir out/rttm --mode diarized --out-dir out/anon --log-dir out/logs \
    --tag combined --ref-dir refs --lang auto --ref-exclude "" --granularity segment --loudness match \
    --non-speech attenuate --attenuate-db 20
```
Use `configs/pipelines/L.env` for pipeline L. For one speaker without diarization: `--mode whole` and no `--rttm-dir`.

## Dataset rules

- **Gender is always kept.** A person's gender is decided once per session (classifier + pitch, above); a target of the
  wrong gender stops that session with an error before anything is converted.
- **Speakers per recording:** `NUM_SPEAKERS` in `configs/run.env` is the maximum (default 4; 1 = dictation, no diarization);
  the diarizer may find up to `DIAR_MAX_SPEAKERS`. Per sub-folder: `dataset/speakers.csv` (`folder,num_speakers`).
- **Check column:** listen to the flagged rows first.

## Another language

Build `refs/<lang>/` with `src/build_ref_pool_indicvoices.py` (any IndicVoices language), or put your own consented clips
there (16 kHz wav, 10-25 s, one speaker each) with a `manifest.json` listing `file`, `gender` and `source_file`. With
`LANGUAGE=auto` Whisper's language ID picks the pool; a language without a pool falls back to all pools together.
