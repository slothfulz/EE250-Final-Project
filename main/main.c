
#include <stdio.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_err.h"

#include "led.h"
#include "microphone.h"
#include "audio_diagnostics.h"

/* Set to 0 to restore the original repeating single-recording loop. */
#define AUDIO_DIAGNOSTIC_MODE 1

static int16_t audio_buffer[TOTAL_SAMPLES];

static esp_err_t capture_and_report(const char *label,
                                    audio_stats_t *stats)
{
    printf("\n%s\n", label);
    led_on();
    esp_err_t result = microphone_record(audio_buffer, TOTAL_SAMPLES);
    led_off();

    if (result != ESP_OK)
    {
        printf("Recording failed: %s\n", esp_err_to_name(result));
        return result;
    }

    *stats = audio_compute_stats(audio_buffer, TOTAL_SAMPLES);
    audio_print_stats(label, stats);
    return ESP_OK;
}

static void run_audio_diagnostic(void)
{
    audio_stats_t silence_stats;
    audio_stats_t speech_stats;

    printf("\n=== LinguaSense microphone diagnostic ===\n");
    printf("This compares a quiet capture with a spoken capture.\n");

    while (1)
    {
        printf("\nRemain silent. Recording silence in 3 seconds...\n");
        vTaskDelay(pdMS_TO_TICKS(3000));
        if (capture_and_report("silence", &silence_stats) != ESP_OK)
        {
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        printf("\nSpeak normally for the next 4 seconds...\n");
        vTaskDelay(pdMS_TO_TICKS(3000));
        if (capture_and_report("speech", &speech_stats) != ESP_OK)
        {
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        printf("[diagnostic] %s\n",
               audio_speech_contrast_passes(&silence_stats, &speech_stats)
                   ? "PASS: speech is distinguishable without saturation"
                   : "INCONCLUSIVE: inspect wiring, slot selection, alignment, and WAV audio");
        printf("Repeat the pair after changing only one hardware or conversion variable.\n");
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}

static void run_original_loop(void)
{
    while (1)
    {
        printf("\nGet ready to speak...\n");
        vTaskDelay(pdMS_TO_TICKS(3000));
        printf("Recording started!\n");

        audio_stats_t stats;
        if (capture_and_report("recording", &stats) != ESP_OK)
        {
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        printf("Recording complete!\n");
        printf("Samples recorded: %d\n", TOTAL_SAMPLES);
        printf("Audio size: %u bytes\n", (unsigned)sizeof(audio_buffer));
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}

void app_main(void)
{
    led_init();
    microphone_init();

    printf("LinguaSense initialized!\n");

#if AUDIO_DIAGNOSTIC_MODE
    run_audio_diagnostic();
#else
    run_original_loop();
#endif
}
