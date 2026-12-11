#include "led.h"
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include <math.h>
#include <stdbool.h>

#define LED_PIN GPIO_NUM_3
#define BLINK_HALF_PERIOD_MS 125

static volatile led_mode_t current_mode = LED_MODE_OFF;

static void led_worker(void *context)
{
    (void)context;

    while (true)
    {
        led_mode_t mode = current_mode;

        if (mode == LED_MODE_BLINK)
        {
            gpio_set_level(LED_PIN, 1);
            vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));
            gpio_set_level(LED_PIN, 0);
            vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));
        }
        else
        {
            gpio_set_level(LED_PIN, mode == LED_MODE_SOLID ? 1 : 0);
            vTaskDelay(pdMS_TO_TICKS(25));
        }
    }
}

void led_init(void)
{
    gpio_reset_pin(LED_PIN);
    gpio_set_direction(LED_PIN, GPIO_MODE_OUTPUT);
    current_mode = LED_MODE_OFF;
    xTaskCreate(led_worker, "led_worker", 2048, NULL, 5, NULL);
}

void led_on(void)
{
    led_set_mode(LED_MODE_SOLID);
}

void led_off(void)
{
    led_set_mode(LED_MODE_OFF);
}

void led_set_mode(led_mode_t mode)
{
    current_mode = mode;
}

void led_set_score(float overall_similarity, float threshold)
{
    if (!isfinite(overall_similarity))
    {
        led_off();
        return;
    }

    led_set_mode(overall_similarity < threshold ? LED_MODE_BLINK : LED_MODE_SOLID);
}
