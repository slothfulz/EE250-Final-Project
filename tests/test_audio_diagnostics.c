#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "audio_diagnostics.h"

static void test_stats_for_silence(void)
{
    const int16_t samples[] = {0, 0, 0, 0};
    audio_stats_t stats = audio_compute_stats(samples, 4);

    assert(stats.sample_count == 4);
    assert(stats.minimum == 0);
    assert(stats.maximum == 0);
    assert(stats.mean == 0.0f);
    assert(stats.mean_absolute == 0.0f);
    assert(stats.rms == 0.0f);
    assert(stats.clipped_samples == 0);
    assert(stats.near_full_scale_samples == 0);
    assert(stats.zero_crossings == 0);
}

static void test_stats_for_balanced_signal(void)
{
    const int16_t samples[] = {-2000, 2000, -2000, 2000};
    audio_stats_t stats = audio_compute_stats(samples, 4);

    assert(stats.minimum == -2000);
    assert(stats.maximum == 2000);
    assert(fabsf(stats.mean) < 0.001f);
    assert(fabsf(stats.mean_absolute - 2000.0f) < 0.001f);
    assert(fabsf(stats.rms - 2000.0f) < 0.001f);
    assert(stats.clipped_samples == 0);
    assert(stats.near_full_scale_samples == 0);
    assert(stats.zero_crossings == 3);
}

static void test_contrast_requires_clean_speech(void)
{
    const int16_t silence_samples[] = {0, 0, 0, 0};
    const int16_t speech_samples[] = {-2000, 2000, -2000, 2000};
    const int16_t clipped_samples[] = {-32768, 32767, -32768, 32767};
    audio_stats_t silence = audio_compute_stats(silence_samples, 4);
    audio_stats_t speech = audio_compute_stats(speech_samples, 4);
    audio_stats_t clipped = audio_compute_stats(clipped_samples, 4);

    assert(audio_speech_contrast_passes(&silence, &speech));
    assert(!audio_speech_contrast_passes(&silence, &clipped));
}

int main(void)
{
    test_stats_for_silence();
    test_stats_for_balanced_signal();
    test_contrast_requires_clean_speech();
    puts("audio diagnostics tests: PASS");
    return 0;
}
