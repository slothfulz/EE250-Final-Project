
#include <stdio.h>
#include <string.h>

#include "mqtt_feedback.h"
#include "wifi_credentials.h"

#include "mqtt_client.h"
#include "cJSON.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#define MQTT_BROKER_URI "mqtt://172.20.10.14:1883"
#define COMMAND_TOPIC "linguasense/command"

static esp_mqtt_client_handle_t mqtt_client;
static SemaphoreHandle_t record_signal;

static void mqtt_event_handler(
    void *handler_args,
    esp_event_base_t base,
    int32_t event_id,
    void *event_data)
{
    esp_mqtt_event_handle_t event = event_data;

    switch (event_id)
    {
        case MQTT_EVENT_CONNECTED:

            printf("MQTT connected!\n");

            esp_mqtt_client_subscribe(
                event->client,
                COMMAND_TOPIC,
                1
            );

            break;

        case MQTT_EVENT_SUBSCRIBED:

            printf("Subscribed to recording commands\n");
            break;

        case MQTT_EVENT_DATA:
        {
            // Ignore retained and fragmented commands
            if (event->retain ||
                event->current_data_offset != 0 ||
                event->data_len != event->total_data_len)
            {
                break;
            }

            // Verify the received topic
            if (event->topic_len != strlen(COMMAND_TOPIC) ||
                memcmp(event->topic,
                       COMMAND_TOPIC,
                       event->topic_len) != 0)
            {
                break;
            }

            char message[512];

            if (event->data_len <= 0 ||
                event->data_len >= sizeof(message))
            {
                break;
            }

            memcpy(message,
                   event->data,
                   event->data_len);

            message[event->data_len] = '\0';

            cJSON *json = cJSON_Parse(message);

            if (json == NULL)
                break;

            cJSON *action =
                cJSON_GetObjectItemCaseSensitive(
                    json, "action");

            if (cJSON_IsString(action) &&
                strcmp(action->valuestring, "start") == 0)
            {
                printf("Recording command received!\n");

                xSemaphoreGive(record_signal);
            }

            cJSON_Delete(json);

            break;
        }

        case MQTT_EVENT_DISCONNECTED:

            printf("MQTT disconnected\n");
            break;

        case MQTT_EVENT_ERROR:

            printf("MQTT connection error\n");
            break;

        default:
            break;
    }
}

esp_err_t mqtt_start(void)
{
    record_signal = xSemaphoreCreateBinary();

    if (record_signal == NULL)
        return ESP_ERR_NO_MEM;

    esp_mqtt_client_config_t config = {
        .broker.address.uri = MQTT_BROKER_URI,
        .credentials.username = MQTT_USERNAME,
        .credentials.authentication.password =
            MQTT_PASSWORD,
    };

    mqtt_client = esp_mqtt_client_init(&config);

    if (mqtt_client == NULL)
        return ESP_FAIL;

    ESP_ERROR_CHECK(
        esp_mqtt_client_register_event(
            mqtt_client,
            ESP_EVENT_ANY_ID,
            mqtt_event_handler,
            NULL
        )
    );

    return esp_mqtt_client_start(mqtt_client);
}

bool mqtt_take_record_command(void)
{
    return xSemaphoreTake(record_signal, 0) == pdTRUE;
}
