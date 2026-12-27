# What changed from v1 (legacy) to v2 (current)

v1 is kept in [`legacy/v1/`](../legacy/v1/README.md) and on the `v1-legacy` branch (tag `v1`). v2 is the repository root
(tag `v2`). Both were run on the same 4-channel consultation recordings (doctor-side mic, patient-side mic, center mic,
phone); the numbers below come from those runs, scored against a "who speaks when" reference built from the near mics.

## The problems heard in v1

1. The same person did not keep the same voice across the four recordings of a session; voices switched inside a recording.
2. Echo / double voices in parts of the audio, some stretches hard to understand.
3. Poor speaker separation.
4. Gender not preserved: a woman rendered with a male voice in two channels.

## What was actually wrong

- **The speaker count was forced** ("exactly 2"). On these recordings that merged the two similar voices into one cluster
  and put background noise into the other: agreement with the reference on the center mic 59% forced, 90% when the model
  decides the count. This one setting caused most of problems 1, 3 and 4.
- **Each channel was diarized on its own** and the results matched afterwards by voice similarity, so the same person got
  different labels in different files.
- **Gender came from pitch** (split at 165 Hz): on noisy channels a 200 Hz woman read at 133-145 Hz; the rule is right for
  only 82-89% of real speakers.
- **Padded turns were summed**: at every speaker change two converted versions overlapped by 0.2 s and were added;
  overlapped speech was converted twice; background labelled as speech was converted into voice-like garble.
- **The 12 Hindi reference clips were noisy** (16-21 dB signal-to-noise) and the noise was copied into every output.
- **The target voice was the one least similar to the speaker**: the oldest, deepest voice for a young man, and the same
  extreme voice for every similar speaker.

Noise and interruptions were tested as causes and ruled out: adding room noise to a clean channel changed nothing,
denoising the center mic changed nothing, and errors were spread through the turns rather than clustered at interruptions.

## Side by side

| Aspect | v1 (legacy) | v2 (current) | Why |
|---|---|---|---|
| Diarization model | DiariZen | pyannote speaker-diarization-community-1 | one current model; DiariZen removed from the main pipeline |
| Speaker count | forced to exactly 2 | ceiling of 4, the model decides | forcing 2 merged similar voices (59% vs 90% agreement on the room mic) |
| Channels of a session | each file diarized alone, labels matched afterwards by voice | all channels diarized, one speaker list per session, same turns and persons in every channel | per-file errors gave one person different labels in different files |
| Turns the master channel missed | not handled | filled in when two channels or one near mic agree | the doctor-side mic under-hears the patient (10-20 s per session) |
| Gender decision | median pitch, 165 Hz split | voice-embedding classifier (97% on held-out speakers); pitch decides only when the classifier is unsure; disagreements flagged | pitch rule right for 82-89% and misread on noisy channels |
| Where a voice is measured | on each channel separately | on the channel where the person is loudest | on the other person's mic the turns are mostly bleed-through |
| Speaker changes | padded turns overlapped by 0.2 s, both conversions summed | one owner per stretch of audio, 10 ms crossfade | the summed overlaps were the echo |
| Overlapped speech | converted once per speaker and summed | converted once, in the longer turn's voice | two converted voices on top of each other |
| Background labelled as speech | converted (garble) | left as attenuated background | converting noise produced the garbled stretches |
| Context around a turn | 3 s | 2 s | less neighbouring speech at the edges |
| Reference voices | 12 Hindi clips, 16-21 dB, gender guessed from pitch | 96 voices: 6 languages x 16 (8 m + 8 f, two per age bucket) from IndicVoices and Svarah, 26-69 dB, gender and age from labels | old clips were noisy and only Hindi was covered |
| Target voice choice | same pitch class, least similar timbre | same gender; voices too similar to the speaker skipped (calibrated floor); 4 nearest in pitch; least-used voice of the run | plausible voice class, anonymity floor, dataset spread over the pool |
| One voice per person across channels | intended, broken by per-file errors | guaranteed by the shared session speaker list | problem 1 |
| Default speakers per recording | 2 | 4 | a relative or third person is common |
| Result, session 615580108388 | 25% / 19% of turns in the wrong voice on the near mics; both women merged into one voice plus a male voice on noise on the center mic and phone | 7% / 4% / 5% / 5% (doctor mic / patient mic / center / phone); both women kept as women, one voice each everywhere | |

## Reproducing either version

- v2: follow the [README](../README.md).
- v1: see [legacy/v1/README.md](../legacy/v1/README.md); it needs the DiariZen environment that v2 no longer installs.
