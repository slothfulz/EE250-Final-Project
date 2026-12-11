#ifndef AUDIO_DIAGNOSTICS_H
#define AUDIO_DIAGNOSTICS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t sample_count;
    int16_t minimum;
    int16_t maximum;
    int64_t sum;
    uint64_t sum_absolute;
    uint64_t sum_square;
    size_t clipped_samples;
    size_t near_full_scale_samples;
    size_t zero_crossings;
    float mean;
    float mean_absolute;
    float rms;
} audio_stats_t;

audio_stats_t audio_compute_stats(const int16_t *samples, size_t count);
void audio_print_stats(const char *label, const audio_stats_t *stats);

/* Diagnostic heuristic only; this is not a pronunciation decision. */
bool audio_speech_contrast_passes(const audio_stats_t *silence,
                                  const audio_stats_t *speech);

#endif
