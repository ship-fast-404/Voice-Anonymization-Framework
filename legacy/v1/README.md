# Legacy version (v1) of the voice anonymization pipeline

This folder is a complete, frozen snapshot of the **previous** version of the pipeline, kept so that its results can be
reproduced and compared. **It is not maintained and it is not the version to use for new recordings**: the current
version lives at the repository root and fixes the problems listed below. The same code with its full history is on the
`v1-legacy` branch (tag `v1`).

## What v1 does

| Step | v1 |
|---|---|
| Diarization | DiariZen (`BUT-FIT/diarizen-wavlm-large-s80-md-v2`), speaker count **forced** to `NUM_SPEAKERS` (2), every file diarized on its own |
| Linking across files | by CAM++ voice similarity after the fact (`link_speakers`) |
| Gender | median pitch, split at 165 Hz |
| Target voice | same pitch class, the reference **least similar** in timbre to the speaker (`timbre_far`) |
| Reference voices | `refs/hi/`: 12 Hindi clips cut from a research corpus (6 male, 6 female), 16-21 dB signal-to-noise |
| Conversion | Seed-VC V1 (combined: XLS-R DiT + BigVGAN v2; L: 44.1 kHz F0), 3 s context, turns padded 0.1 s and summed where they overlap |

## Known problems of v1 (measured on 4-channel consultation recordings)

- Forcing the speaker count merged two similar voices into one cluster: agreement with a near-mic reference 59% on the
  room mic (90% when the count is not forced). One person was rendered in two voices and, on the noisy channels, both
  women in one voice plus a male voice on background noise.
- Per-file diarization gave the same person different labels in different channels of one session.
- The pitch rule misread a 200 Hz woman at 133-145 Hz on noisy channels; it is right for 82-89% of speakers.
- Overlapping padded turns were converted twice and summed: echo / double voice at speaker changes; background
  labelled as speech was converted into voice-like garble.
- The noisy reference clips carried their noise into every output; the least-similar rule gave a young man the pool's
  oldest, deepest voice and the same extreme voice to every similar speaker.

The current version's fixes and the before/after numbers are in [docs/CHANGES.md](../../docs/CHANGES.md).

## Running v1 (reproduction only)

`bash setup.sh` at the repository root (without `--v2-only`) installs what v1 needs on top of v2: the DiariZen
checkout and environment, its models (the gated `pyannote/wespeaker-voxceleb-resnet34-LM` must be accepted on Hugging
Face), and `legacy/v1/configs/run.local.env`. Then, from the repository root:

```bash
export input_folder=/path/to/recordings
bash run_v1.sh                      # -> /path/to/recordings_anonymized_v1/
```

This runs this folder's job script with `PIPE=legacy/v1` (v1's code and settings) and `BENCH_ROOT=<repository root>`
(shared environments, Seed-VC and models), forcing 2 speakers per recording as v1 did. The v1 UI is
`envs/seedvc/bin/python legacy/v1/app/anon_demo.py`. `README_original.md` is v1's own README as it was.
