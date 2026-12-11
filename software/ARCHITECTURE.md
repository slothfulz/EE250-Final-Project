# LinguaSense architecture

## Current state

The supplied workspace contains no audio recordings or code. The system therefore starts with an auditable dataset-preparation layer and cannot yet verify the expected 36 raw files / 120 segments.

## Recommended design

1. **Preparation:** discover common audio formats, verify WAV properties, and create standardized PCM-16 mono 16 kHz copies only when needed.
2. **Segmentation:** use adaptive RMS activity to form speech candidates, merge short internal pauses, then choose boundaries using duration priors and repetition-count evidence. Retain confidence and warnings. When an item has verified templates, add MFCC or mel-spectrogram DTW as a second evidence source.
3. **Features:** preserve frame sequences. MFCC represents spectral-envelope/segmental structure; F0 represents pitch trajectory but has voiced gaps and speaker dependence. Retain raw and speaker-relative F0.
4. **Scoring:** compare each learner segment against fluent references with path-normalized constrained DTW. Calibrate MFCC and F0 scores separately before weighted combination; a raw weighted sum is not meaningful because units differ.
5. **Evaluation:** split by source recording, not repetition. With two fluent speakers, leave-one-speaker-out is more informative than a random split, but remains preliminary evidence.
6. **Interfaces:** keep laptop DSP/inference separate from MQTT transport. The ESP32-S3 receives only compact feedback state and scores; raw voice is not sent over MQTT.

## Important trade-offs

- **Silence-only segmentation** is simple but breaks on internal pauses and short inter-repetition gaps. The MVP uses energy activity plus duration and count priors; acoustic repetition matching is a documented extension once templates can be manually verified.
- **Forced equal slicing** guarantees counts but can cut speech and create false confidence, so it is deliberately not used.
- **Neural models** are unjustified for six words and 120 expected segments. Reference KNN/DTW is interpretable and appropriate for the stated research question.
- **Pitch normalization** must not independently flatten each utterance. The later implementation should estimate speaker-relative statistics on development data and preserve contour shape and level as separate representations.

## Acceptance criteria for Phase 1

- Raw files remain byte-for-byte untouched.
- Standardization is idempotent and skips already-compliant WAV files.
- Every proposed segment has source traceability, timestamps, duration, warnings, and confidence.
- Expected counts are reported beside actual counts; mismatches are never hidden.
- Diagnostic waveform/RMS plots are generated for manual review.
- Unit tests cover parsing, standardization decisions, activity merging, and safe empty-dataset behavior.
