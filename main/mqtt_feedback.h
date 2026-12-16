#ifndef MQTT_FEEDBACK_H
#define MQTT_FEEDBACK_H

#include <stdbool.h>
#include "esp_err.h"

esp_err_t mqtt_start(void);

bool mqtt_take_record_command(void);

#endif