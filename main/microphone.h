#ifndef MICROPHONE_H
#define MICROPHONE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "esp_err.h"

#define SAMPLE_RATE 16000
#define RECORD_SECONDS 4
#define TOTAL_SAMPLES (SAMPLE_RATE * RECORD_SECONDS)

#define SILENCE_THRESHOLD 300
#define SILENCE_DURATION_MS 1000
#define FRAME_DURATION_MS 20

#define FRAME_SAMPLES \
    (SAMPLE_RATE * FRAME_DURATION_MS / 1000)

#define SILENCE_FRAMES \
    (SILENCE_DURATION_MS / FRAME_DURATION_MS)

void microphone_init(void);

esp_err_t microphone_record(
    int16_t *buffer,
    size_t total_samples
);

esp_err_t microphone_discard(size_t total_samples);

esp_err_t microphone_record_until_silence(
    int16_t *buffer,
    size_t *recorded_samples,
    bool *speech_detected
);

#endif