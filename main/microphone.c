
#include "microphone.h"
#include "driver/i2s_std.h"

#define MIC_SCK GPIO_NUM_47
#define MIC_WS  GPIO_NUM_10
#define MIC_SD  GPIO_NUM_21

static i2s_chan_handle_t rx_handle;
static int32_t raw_samples[FRAME_SAMPLES * 2];

void microphone_init(void)
{
    i2s_chan_config_t chan_cfg =
        I2S_CHANNEL_DEFAULT_CONFIG(
            I2S_NUM_0, I2S_ROLE_MASTER);

    ESP_ERROR_CHECK(i2s_new_channel(
        &chan_cfg, NULL, &rx_handle));

    i2s_std_config_t config = {
        .clk_cfg =
            I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),

        .slot_cfg =
            I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
                I2S_DATA_BIT_WIDTH_32BIT,
                I2S_SLOT_MODE_STEREO),

        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = MIC_SCK,
            .ws = MIC_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = MIC_SD,
        },
    };

    config.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(
        rx_handle, &config));

    ESP_ERROR_CHECK(i2s_channel_enable(rx_handle));

    // Allow microphone to stabilize
    ESP_ERROR_CHECK(
        microphone_discard(SAMPLE_RATE * 5));
}

esp_err_t microphone_record(
    int16_t *buffer,
    size_t total_samples)
{
    size_t recorded = 0;

    while (recorded < total_samples)
    {
        size_t remaining = total_samples - recorded;

        size_t chunk = remaining < FRAME_SAMPLES
                     ? remaining : FRAME_SAMPLES;

        size_t bytes_read = 0;

        esp_err_t err = i2s_channel_read(
            rx_handle,
            raw_samples,
            chunk * 2 * sizeof(int32_t),
            &bytes_read,
            200
        );

        if (err != ESP_OK)
            return err;

        if (bytes_read % (2 * sizeof(int32_t)) != 0)
            return ESP_ERR_INVALID_SIZE;

        size_t frames =
            bytes_read / (2 * sizeof(int32_t));

        if (frames == 0)
            return ESP_ERR_TIMEOUT;

        for (size_t i = 0; i < frames; i++)
        {
            if (buffer != NULL)
            {
                buffer[recorded + i] =
                    (int16_t)(raw_samples[2 * i] >> 16);
            }
        }

        recorded += frames;
    }

    return ESP_OK;
}

esp_err_t microphone_discard(size_t total_samples)
{
    return microphone_record(NULL, total_samples);
}

esp_err_t microphone_record_until_silence(
    int16_t *buffer,
    size_t *recorded_samples,
    bool *speech_detected)
{
    *recorded_samples = 0;
    *speech_detected = false;

    int silent_frames = 0;
    int speech_frames = 0;

    while (*recorded_samples < TOTAL_SAMPLES)
    {
        size_t offset = *recorded_samples;

        esp_err_t err = microphone_record(
            &buffer[offset],
            FRAME_SAMPLES
        );

        if (err != ESP_OK)
            return err;

        int64_t total = 0;

        for (int i = 0; i < FRAME_SAMPLES; i++)
        {
            int32_t value = buffer[offset + i];

            if (value < 0)
                value = -value;

            total += value;
        }

        int32_t level = total / FRAME_SAMPLES;

        *recorded_samples += FRAME_SAMPLES;

        if (level >= SILENCE_THRESHOLD)
        {
            speech_frames++;
            silent_frames = 0;

            // Require 60 ms of detected sound
            if (speech_frames >= 3)
                *speech_detected = true;
        }
        else
        {
            speech_frames = 0;

            if (*speech_detected)
                silent_frames++;
        }

        // Stop after one second of silence
        if (*speech_detected &&
            silent_frames >= SILENCE_FRAMES)
        {
            break;
        }
    }

    return ESP_OK;
}
