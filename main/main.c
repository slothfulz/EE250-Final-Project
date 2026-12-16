
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "wifi.h"
#include "mqtt_feedback.h"

#include "led.h"
#include "microphone.h"
#include "audio_diagnostics.h"
#include "audio_transfer.h"

static int16_t audio_buffer[TOTAL_SAMPLES];

void app_main(void)
{
    led_init();

    if (wifi_connect() != ESP_OK)
    {
        printf("Unable to connect to Wi-Fi.\n");
        return;
    }

    printf("Wi-Fi test successful!\n");


    printf("Initializing microphone...\n");

    microphone_init();

    ESP_ERROR_CHECK(mqtt_start());

    printf("LinguaSense initialized!\n");

    while (1)
    {
        printf("\nWaiting for recording command...\n");

        while (!mqtt_take_record_command())
        {
            ESP_ERROR_CHECK(
            microphone_discard(FRAME_SAMPLES));
        }
        

        size_t recorded_samples = 0;
        bool speech_detected = false;

        printf("Recording started!\n");

        led_on();

        esp_err_t result =
            microphone_record_until_silence(
                audio_buffer,
                &recorded_samples,
                &speech_detected
            );

        led_off();

        if (result != ESP_OK)
        {
            printf("Recording failed: %s\n",
                   esp_err_to_name(result));
        }
        else
        {
            printf("Recording complete!\n");

            printf("Samples: %zu\n",
                   recorded_samples);

            printf("Audio size: %zu bytes\n",
                   recorded_samples * sizeof(int16_t));

            printf("Duration: %.2f seconds\n",
                   (double)recorded_samples / SAMPLE_RATE);

            printf("Speech detected: %s\n",
                   speech_detected ? "YES" : "NO");

            if (recorded_samples == TOTAL_SAMPLES)
            {
                printf("Stopped: maximum duration\n");
            }
            else
            {
                printf("Stopped: silence detected\n");
            }

            if (recorded_samples > 0)
            {
                audio_stats_t stats =
                    audio_compute_stats(
                        audio_buffer,
                        recorded_samples);

                audio_print_stats("recording", &stats);
            }

            if (speech_detected)
            {
                printf("Sending audio to Mac...\n");

                esp_err_t transfer_result =
                    audio_transfer_send(
                        audio_buffer,
                        recorded_samples
                    );

                if (transfer_result == ESP_OK)
                {
                    printf("TCP audio transfer successful!\n");
                }
                else
                {
                    printf("Audio transfer failed!\n");
                }
            }
        }

    }
    }

