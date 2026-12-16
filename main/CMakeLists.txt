idf_component_register(
    SRCS
        "main.c"
        "led.c"
        "microphone.c"
        "audio_diagnostics.c"
        "wifi.c"
        "audio_transfer.c"
        "mqtt_feedback.c"

    INCLUDE_DIRS "."

    REQUIRES
        esp_driver_gpio
        esp_driver_i2s
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        lwip
)