
#include "microphone.h"
#include "driver/i2s_std.h"
#include "esp_err.h"

#define MIC_SCK GPIO_NUM_47
#define MIC_WS  GPIO_NUM_10
#define MIC_SD  GPIO_NUM_21

#define BUFFER_SIZE 512

static i2s_chan_handle_t rx_handle;

void microphone_init(void)
{
    i2s_chan_config_t chan_cfg =
        I2S_CHANNEL_DEFAULT_CONFIG(
            I2S_NUM_0, I2S_ROLE_MASTER);

    ESP_ERROR_CHECK(i2s_new_channel(
        &chan_cfg, NULL, &rx_handle));

    i2s_std_config_t std_cfg = {
        .clk_cfg =
            I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),

        .slot_cfg =
            I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
                I2S_DATA_BIT_WIDTH_32BIT,
                I2S_SLOT_MODE_MONO),

        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = MIC_SCK,
            .ws   = MIC_WS,
            .dout = I2S_GPIO_UNUSED,
            .din  = MIC_SD,
        },
    };

    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(
        rx_handle, &std_cfg));
}

esp_err_t microphone_record(
    int16_t *buffer,
    size_t total_samples)
{
    int32_t raw_samples[BUFFER_SIZE];
    size_t recorded = 0;
    size_t bytes_read = 0;

    esp_err_t err = i2s_channel_enable(rx_handle);

    if (err != ESP_OK)
        return err;

    while (recorded < total_samples)
    {
        size_t remaining = total_samples - recorded;

        size_t chunk = remaining < BUFFER_SIZE
                     ? remaining : BUFFER_SIZE;

        err = i2s_channel_read(
            rx_handle,
            raw_samples,
            chunk * sizeof(int32_t),
            &bytes_read,
            1000
        );

        if (err != ESP_OK)
            break;

        size_t count = bytes_read / sizeof(int32_t);

        if (count == 0)
        {
            err = ESP_ERR_TIMEOUT;
            break;
        }

        for (size_t i = 0; i < count; i++)
        {
            buffer[recorded++] =
                (int16_t)(raw_samples[i] >> 16);
        }
    }

    esp_err_t stop_err = i2s_channel_disable(rx_handle);

    return err == ESP_OK ? stop_err : err;
}
