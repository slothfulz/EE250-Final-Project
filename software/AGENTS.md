# Contributor guidance

- Preserve every file under `data/raw/`; never overwrite or delete source recordings.
- Use relative paths and configuration rather than machine-specific absolute paths.
- Keep segmentation proposals auditable: retain source file, timestamps, method, confidence, warnings, and verification status.
- Do not force the expected repetition count when the signal does not support it. Expected counts are priors, not ground truth.
- Do not report accuracy, linguistic correctness, or phoneme-level diagnoses without reliable labels and linguistic validation.
- Group dataset splits by original recording (and use leave-one-speaker-out experiments) to prevent repetition leakage.
- Run `pytest -q` before committing changes.
