
#include <stdio.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_err.h"

#include "led.h"
#include "microphone.h"

static int16_t audio_buffer[TOTAL_SAMPLES];

void app_main(void)
{
    led_init();
    microphone_init();

    printf("LinguaSense initialized!\n");

    while (1)
    {
        printf("\nGet ready to speak...\n");

        vTaskDelay(pdMS_TO_TICKS(3000));

        printf("Recording started!\n");
        led_on();

        esp_err_t result = microphone_record(
            audio_buffer,
            TOTAL_SAMPLES
        );

        led_off();

        if (result != ESP_OK)
        {
            printf("Recording failed: %s\n",
                   esp_err_to_name(result));

            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        printf("Recording complete!\n");

        printf("Samples recorded: %d\n",
               TOTAL_SAMPLES);

        printf("Audio size: %u bytes\n",
               (unsigned)sizeof(audio_buffer));

        int64_t total = 0;
        int32_t peak = 0;
        int clipped = 0;

        for (int i = 0; i < TOTAL_SAMPLES; i++)
        {
            int32_t value = audio_buffer[i];

            if (value < 0)
                value = -value;

            total += value;

            if (value > peak)
                peak = value;

            if (value >= 32767)
                clipped++;
        }

        printf("Average audio level: %ld\n",
               (long)(total / TOTAL_SAMPLES));

        printf("Peak audio level: %ld\n",
               (long)peak);

        printf("Full-scale samples: %d\n", clipped);

        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
