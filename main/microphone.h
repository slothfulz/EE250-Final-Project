#ifndef MICROPHONE_H
#define MICROPHONE_H

#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"

#define SAMPLE_RATE 16000
#define RECORD_SECONDS 4
#define TOTAL_SAMPLES (SAMPLE_RATE * RECORD_SECONDS)

void microphone_init(void);

esp_err_t microphone_record(
    int16_t *buffer,
    size_t total_samples
);

#endif
