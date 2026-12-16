#ifndef AUDIO_TRANSFER_H
#define AUDIO_TRANSFER_H

#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"

esp_err_t audio_transfer_send(
    const int16_t *buffer,
    size_t sample_count
);

#endif