# LinguaSense

Reference-based, tone-aware pronunciation analysis for Waale. The initial implementation is intentionally small and auditable: it standardizes audio, proposes repetition boundaries, validates segments, and writes traceable metadata and plots. No recordings are bundled in this repository.

## Quick start (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_dataset.py --input data/raw
```

Put original recordings under `data/raw/` before running the preparation script. Files are never modified in place. Standardized copies go to `data/standardized/`; extracted segments go to `data/segmented/`; reports and plots go to `results/segmentation/`.

The filename parser recognizes identifiers such as `W01_S01_fast.wav`. If metadata cannot be inferred, the file is still processed with an explicit warning and an `unknown` field rather than invented labels.

## Current scope

Implemented first: audio verification/standardization, conservative hybrid segmentation, quality checks, metadata, and diagnostic plots. Feature extraction, DTW, model evaluation, MQTT, and the dashboard should be added only after segmentation is manually reviewed on the real recordings.

The dataset is not present in the starting workspace, so no sample counts or experimental results are claimed.

## Wachee acoustic repetition detection

After preparing the WAV recordings, run the conservative detector:

```bash
MPLCONFIGDIR=work/matplotlib python scripts/detect_wachee_repetitions.py
```

It uses only boundaries listed in `config/manual_boundaries.csv` as verified templates, applies noise-aware preprocessing and constrained DTW, and writes review candidates to `results/acoustic_matching/`. Candidate `manual_verification` values remain `pending` until a human checks the waveform and audio.

## Preprocess validated segments

The validated WAV segments can be cleaned without changing the originals:

```bash
python scripts/preprocess_verified_segments.py
```

This writes 16 kHz mono PCM-16 copies to `segmented_recordings/preprocessed_16k_mono/` and records the original format, high-pass filtering, robust normalization gain, adaptive noise floor, speech-activity threshold, and detected activity intervals in `preprocessing_manifest.csv`.

## Extract acoustic features

After preprocessing, extract frame-level features with:

```bash
python scripts/extract_features.py
```

This writes compressed `.npz` sequences containing MFCCs, MFCC deltas, log-spectral features, and pitch/voicing features to `segmented_recordings/features/`. The accompanying `feature_manifest.csv` records labels, dimensions, duration, median F0, voiced-frame fraction, and pitch range for each validated segment.

## Target-conditioned pronunciation coaching

The classifier results remain a separate vocabulary-recognition experiment. For coaching, the learner selects a target word and is compared only against fluent references for that target. The assessor uses the selected optimized configuration (13 MFCCs, 25 ms frames, 10 ms hop, delta features, CMVN, constrained path-normalized DTW, top-3 references, and equal segmental/tonal weights). F0 is represented as an utterance-relative semitone contour; absolute speaker pitch is not treated as pronunciation correctness.

Run a local assessment with a WAV file:

```bash
python scripts/run_assessment.py \
  --audio path/to/learner.wav \
  --target wachee \
  --manifest "/path/to/segmented_recordings/features/feature_manifest.csv" \
  --reference-root "/path/to/segmented_recordings/preprocessed_16k_mono"
```

Scores are 0–100 similarity evidence, not probabilities. The current provisional bands are **below threshold** (<31), **preliminary match** (31–59), and **strong match** (60–100). These are match bands, not linguistic correctness labels, and should be recalibrated with independently annotated learner recordings. The assessor returns explicit statuses for insufficient speech, noisy audio, unavailable tonal assessment, and missing references. The existing fluent reference data is never changed and learner files are not added to it.

## Local learning dashboard

The hardware-independent dashboard supports target selection, reference playback, live microphone visualization, and recording:

```bash
python scripts/run_dashboard.py \
  --manifest "/path/to/segmented_recordings/features/feature_manifest.csv" \
  --reference-root "/path/to/segmented_recordings/preprocessed_16k_mono"
```

Open `http://127.0.0.1:8000`. Select a target word, listen to the served reference recording, press **Start recording**, speak while watching the live waveform and level meter, press **Stop recording**, and then assess the attempt. The result includes measured evidence, a provisional match band, warnings, and actionable improvement tips for acoustic match, speech continuity, microphone noise, and tonal tracking. Use **Redo attempt** to clear the current recording and result while keeping the same target word. The dashboard keeps the five most recent scores per target in browser-local storage so learners can monitor improvement; these attempts are not added to the validation set. Start/stop/cancel events are sent to the local `/api/command` endpoint and are marked as simulated unless `--mqtt-host` is supplied. Browser microphone access and the laptop's microphone are used; this does not claim that an ESP32, GPIO, or MQTT broker has been physically tested.

To publish the same start/stop commands to a broker, install `paho-mqtt` and launch with `--mqtt-host <broker-host> --mqtt-port 1883`.

When MQTT is enabled, the device LED is solid red during recording and after
an assessment at or above the provisional threshold. It blinks only when the
overall score is below that threshold; invalid or unavailable scores leave it
off.

## Validation collection

Create a blank metadata template for approximately 30 new learner recordings:

```bash
python scripts/create_validation_template.py --output results/validation/metadata.csv --rows 30
```

Annotators should use 1–5 acoustic and tonal ratings and one of: `acceptable`, `tonal_error`, `segmental_error`, `combined_error`, `wrong_word`, or `uncertain`. Keep these recordings outside the fluent reference manifest. Validation results must be reported separately from vocabulary-classification accuracy.

## TCP, MQTT, and single red LED

`src/iot_protocol.py` defines bounded framed TCP audio messages, attempt identifiers, MQTT-compatible JSON payloads, and a non-blocking single-red-LED state model. `src/tcp_receiver.py` accepts mono PCM-16 frames and saves debug WAV files. `src/mqtt_bridge.py` uses `paho-mqtt` only when live broker support is enabled; the payload helpers work without a broker. Install `paho-mqtt` separately when needed. The microphone interface, GPIO, LED polarity/resistor, Wi-Fi credentials, and broker address remain hardware configuration tasks because the exact ESP32-S3 board and microphone model were not supplied.

## Known limitations

- Only two fluent speakers are available, so speaker-independent estimates are preliminary.
- Similarity thresholds are provisional and require independently annotated learner recordings.
- No phoneme-specific or linguistically validated correction is produced.
- F0 can be unavailable for noisy, silent, or unvoiced recordings; the system does not invent a tonal score.
- Live ESP32, TCP, MQTT, and physical LED integration remains unverified until hardware details and a test setup are provided.
