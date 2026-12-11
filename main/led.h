#ifndef LED_H
#define LED_H

typedef enum {
    LED_MODE_OFF = 0,
    LED_MODE_SOLID,
    LED_MODE_BLINK,
} led_mode_t;

void led_init(void);
/* Solid red during recording; only a score below the threshold blinks. */
void led_on(void);
void led_off(void);
void led_set_mode(led_mode_t mode);
void led_set_score(float overall_similarity, float threshold);

#endif
