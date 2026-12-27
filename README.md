# Voice Anonymization Framework

> **Two versions live in this repository.** The repository root is the **current version (v2)**: pyannote diarization with
> one speaker list per session, an embedding-based gender decision, six reference-voice pools, balanced target selection,
> and the stitching fix. The **previous version (v1)** is frozen in [`legacy/v1/`](legacy/v1/README.md) (also the
> `v1-legacy` branch, tag `v1`) for reproduction and comparison only; its known problems and what changed are in
> [`docs/CHANGES.md`](docs/CHANGES.md). Everything below describes v2.

Anonymizes recorded doctor-patient consultations before they leave the hospital. Every speaker's voice is replaced by an
anonymous target voice, while **what** is said, the speaker's **gender** and the **language** are kept. Everything is
zero-shot: the models are used as released, nothing is trained on your data.

## How it works

1. **Diarization** (pyannote speaker-diarization-community-1): who speaks when, in every channel, with a ceiling of 4
   speakers; the model decides the count.
2. **Session speakers**: the files of one sub-folder (doctor-side mic, patient-side mic, center mic, phone) are
   time-aligned recordings of one consultation. Same-voice clusters are merged, the file with the most distinct voices
   sets the persons, the other files are matched to them, and every file gets the same persons at the same turns.
3. **Speaker analysis**: a classifier on the CAM++ voice embedding gives the gender (97% on held-out speakers; the
   pitch is a cross-check and decides only when the classifier is unsure), Whisper-small the language.
4. **Target voice**: one anonymous voice per person, always of the person's gender, the same in every channel. Voices
   too similar to the person are skipped (a calibrated floor, so the output cannot pass for them), the four nearest in
   pitch are the candidates (a young speaker gets a young-sounding voice), and the least-used one is taken, so a
   dataset is spread over the whole pool. Pools: Hindi, Kannada, Telugu, Malayalam, Tamil and Indian English, 8 male + 8 female voices each,
   two per age bucket (18-30, 30-45, 45-60, 60+), from AI4Bharat's IndicVoices and Svarah (CC BY 4.0, consenting
   labeled speakers; `src/build_ref_pool_indicvoices.py`).
5. **Voice conversion** (Seed-VC): every turn is re-synthesised in the target voice with the same words.
6. **Reassembly** on the original timeline: a 16 kHz wav with the same name.

Two pipelines, selected in `configs/run.env`: **`combined`** (default, fast, 22 kHz) and **`L`** (44.1 kHz with pitch
conditioning, slower). Both share all the code; each is one settings file in `configs/pipelines/`.

## Setup (once)

Needs conda, git, an NVIDIA GPU and a Hugging Face token with the terms of the gated diarization model accepted
(https://huggingface.co/pyannote/speaker-diarization-community-1; for the legacy version also
https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM).

```bash
git clone https://github.com/ship-fast-404/Voice-Anonymization-Framework.git
cd Voice-Anonymization-Framework
export HF_TOKEN=hf_...
bash setup.sh
```

`setup.sh` clones Seed-VC (and DiariZen for the legacy version), builds the conda environments `envs/pyannote`,
`envs/seedvc` and `envs/diarizen`, picks the torch build for your GPU, downloads all models (~30 GB) and writes the local
settings. It is safe to re-run; `bash setup.sh --v2-only` skips the legacy version.

## Run: current version (v2)

```bash
cd Voice-Anonymization-Framework
export input_folder=/path/to/recordings
bash run_v2.sh
```

Output: `/path/to/recordings_anonymized_v2/`, the same files anonymized, plus `anonymization_targets.csv` (person, gender,
target voice, and a `check` column that flags what is worth a listen).

## Run: previous version (v1, comparison only)

```bash
cd Voice-Anonymization-Framework
export input_folder=/path/to/recordings
bash run_v1.sh
```

Output: `/path/to/recordings_anonymized_v1/`. v1 is the frozen code in `legacy/v1/` with its own 12 Hindi reference
voices and 2 speakers forced per recording; its known problems are listed in [`legacy/v1/README.md`](legacy/v1/README.md).

## What `input_folder` can be

- **One session**: a folder whose audio files are at its top level (doctor mic, patient mic, center mic, phone; any
  format). Copies of the same files inside sub-folders are ignored.
- **A dataset**: a folder whose sub-folders are sessions.

Every session gets one voice per person, the same in all its files. Options as variables in front of the command:
`NUM_SPEAKERS=1` for dictation (default: up to 4), `LANGUAGE=hi` for a fixed language, `PIPELINE=L`,
`output_folder=/elsewhere`.

| Script | What it does |
|---|---|
| `setup.sh` | one-time setup: environments, Seed-VC, models, local settings (re-runnable) |
| `run_v2.sh` | anonymize `$input_folder` with the current version |
| `run_v1.sh` | anonymize `$input_folder` with the previous version, for comparison |
| `app/anon_demo.py` | the UI (single file or dataset .zip): `envs/seedvc/bin/python app/anon_demo.py`, then http://127.0.0.1:7860 |

## Settings

All run settings are in `configs/run.env` (pipeline, language, speakers, diarizer and its speaker ceiling, batch size,
paths, port), with comments.
Machine-specific values go in `configs/run.local.env`, which overrides it. Order, last wins: `run.env` <
`run.local.env` < exported variable < command-line flag.

## Repository layout

```
setup.sh    one-time setup: environments, Seed-VC, models, local settings
run_v2.sh   anonymize $input_folder with the current version;  run_v1.sh: with the previous version (legacy/v1)
app/        demo UI (anon_demo.py) and its Windows launcher
configs/    run.env (settings), pipelines/ (combined.env, L.env), models/ (Seed-VC model config)
docs/       REFERENCE.md (full guide), CHANGES.md (v1 -> v2), the cluster guide
legacy/v1/  the previous version, frozen (own README, code, configs, its 12 Hindi reference voices)
env/        environment setup and model download scripts
jobs/       anonymize_dataset.sbatch: a whole dataset folder, locally or on a Slurm cluster
refs/<lang>/ 16 target voices per language (hi, kn, te, ml, ta, en), gender and age from the source dataset in manifest.json
src/        diarize.py, session_speakers.py, anonymize.py, anonymize_dataset.py, build_ref_pool_indicvoices.py (pools),
            train_gender_classifier.py (the gender classifier)
```

## Built on

[Seed-VC](https://github.com/Plachtaa/seed-vc) (voice conversion), [pyannote.audio](https://github.com/pyannote/pyannote-audio)
speaker-diarization-community-1 (diarization), CAM++ (speaker embedding), Whisper-small (language ID), BigVGAN (vocoder),
AI4Bharat's IndicVoices and Svarah (reference voices).

## License

[MIT](LICENSE). The models and the Seed-VC and pyannote code it builds on keep their own licenses. The reference
voices in `refs/` come from AI4Bharat's IndicVoices and Svarah datasets (CC BY 4.0): credit AI4Bharat when redistributing.
