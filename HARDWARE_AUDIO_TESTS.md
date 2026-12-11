# LinguaSense hardware audio tests

These tests are diagnostic only. They do not establish pronunciation accuracy.

The LED behavior is separate from microphone quality: it stays solid while a
recording is active, remains solid when the overall score is at least the
configured threshold, and blinks only for a score below that threshold.

## Build and flash

From the ESP-IDF project root:

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/cu.usbmodemXXXX flash monitor
```

Replace `/dev/cu.usbmodemXXXX` with the port shown by `ls /dev/cu.*`.

## Run the computer-only test first

This checks the statistics and diagnostic heuristic without requiring an ESP32
or microphone:

```bash
cc -std=c11 -Wall -Wextra -pedantic \
  -I main tests/test_audio_diagnostics.c main/audio_diagnostics.c \
  -lm -o /tmp/linguasense_audio_tests
/tmp/linguasense_audio_tests
```

Expected output ends with:

```text
audio diagnostics tests: PASS
```

The diagnostic firmware is enabled by `AUDIO_DIAGNOSTIC_MODE 1` in
`main/main.c`. It performs two captures per cycle:

1. Remain silent for four seconds.
2. Speak normally for four seconds.

The serial monitor prints RMS, DC offset, minimum/maximum, clipping,
near-full-scale samples, and a speech-to-silence RMS ratio.

## Pass criteria

Treat the test as a pass only when all of these are true:

- Speech RMS is clearly larger than silence RMS.
- `clipped=0` for speech.
- `near_full_scale` is near zero, not a large fraction of the recording.
- Repeated silence/speech pairs behave consistently.
- The captured samples are later reconstructed as a WAV and sound like speech.

`PASS` is only a signal-integrity heuristic. `INCONCLUSIVE` means inspect the
wiring, I2S slot, sample alignment, or audio export; it is not a pronunciation
result.

## Left/right slot check

The INMP441 is one microphone, not two. With `L/R` connected to GND, the
microphone should occupy the left I2S slot. The current firmware is configured
for mono-left capture in `main/microphone.c`.

For a controlled slot check, change only:

```c
std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
```

to `I2S_STD_SLOT_RIGHT`, rebuild, and repeat the silence/speech test. Compare
the results. Restore `I2S_STD_SLOT_LEFT` afterward. Do not change GPIOs during
this comparison.

## Sample-conversion check

If both slots behave strangely, compare the conversion in
`main/microphone.c` one change at a time:

```c
(int16_t)(raw_samples[i] >> 16)
```

and

```c
(int16_t)(raw_samples[i] >> 8)
```

Only accept a conversion after exporting a WAV and listening to it. Numeric
variation alone is not proof of intelligible audio.
