#include "audio_diagnostics.h"

#include <math.h>
#include <stdio.h>

#define NEAR_FULL_SCALE 32000
#define MIN_SPEECH_TO_SILENCE_RMS_RATIO 1.5f

audio_stats_t audio_compute_stats(const int16_t *samples, size_t count)
{
    audio_stats_t stats = {
        .sample_count = count,
        .minimum = 0,
        .maximum = 0,
    };

    if (count == 0 || samples == NULL)
        return stats;

    stats.minimum = samples[0];
    stats.maximum = samples[0];

    for (size_t i = 0; i < count; i++)
    {
        int32_t value = samples[i];
        int32_t magnitude = value < 0 ? -value : value;

        if (samples[i] < stats.minimum)
            stats.minimum = samples[i];
        if (samples[i] > stats.maximum)
            stats.maximum = samples[i];

        stats.sum += value;
        stats.sum_absolute += (uint32_t)magnitude;
        stats.sum_square += (uint64_t)magnitude * (uint64_t)magnitude;

        if (magnitude >= 32767)
            stats.clipped_samples++;
        if (magnitude >= NEAR_FULL_SCALE)
            stats.near_full_scale_samples++;
        if (i > 0 && ((samples[i - 1] < 0 && samples[i] >= 0) ||
                      (samples[i - 1] >= 0 && samples[i] < 0)))
            stats.zero_crossings++;
    }

    float sample_count = (float)count;
    stats.mean = (float)stats.sum / sample_count;
    stats.mean_absolute = (float)stats.sum_absolute / sample_count;
    stats.rms = sqrtf((float)stats.sum_square / sample_count);
    return stats;
}

void audio_print_stats(const char *label, const audio_stats_t *stats)
{
    if (stats == NULL)
        return;

    printf("[%s] samples=%u min=%d max=%d mean=%.2f mean_abs=%.2f rms=%.2f "
           "clipped=%u near_full_scale=%u zero_crossings=%u\n",
           label ? label : "audio",
           (unsigned)stats->sample_count,
           (int)stats->minimum,
           (int)stats->maximum,
           (double)stats->mean,
           (double)stats->mean_absolute,
           (double)stats->rms,
           (unsigned)stats->clipped_samples,
           (unsigned)stats->near_full_scale_samples,
           (unsigned)stats->zero_crossings);
}

bool audio_speech_contrast_passes(const audio_stats_t *silence,
                                  const audio_stats_t *speech)
{
    if (silence == NULL || speech == NULL || silence->sample_count == 0 ||
        speech->sample_count == 0 || speech->rms <= 0.0f)
        return false;

    float ratio = speech->rms / (silence->rms > 1.0f ? silence->rms : 1.0f);
    bool speech_is_louder = ratio >= MIN_SPEECH_TO_SILENCE_RMS_RATIO;
    bool speech_is_not_clipped = speech->clipped_samples == 0;
    bool speech_is_not_saturated =
        speech->near_full_scale_samples * 100 < speech->sample_count;

    printf("[contrast] speech_to_silence_rms_ratio=%.2f required>=%.2f\n",
           (double)ratio,
           (double)MIN_SPEECH_TO_SILENCE_RMS_RATIO);

    return speech_is_louder && speech_is_not_clipped && speech_is_not_saturated;
}
