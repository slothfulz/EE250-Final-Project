idf_component_register(
    SRCS
        "main.c"
        "led.c"
        "microphone.c"
        "audio_diagnostics.c"

    INCLUDE_DIRS "."

    REQUIRES
        esp_driver_gpio
        esp_driver_i2s
)
