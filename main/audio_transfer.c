
#include "audio_transfer.h"
#include "microphone.h"

#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <sys/time.h>

#include "lwip/sockets.h"
#include "lwip/inet.h"

#define SERVER_IP "172.20.10.14"
#define SERVER_PORT 5000

static esp_err_t send_all(
    int sock,
    const void *data,
    size_t length)
{
    const uint8_t *ptr = data;
    size_t sent = 0;

    while (sent < length)
    {
        int result = send(
            sock,
            ptr + sent,
            length - sent,
            0
        );

        if (result < 0 && errno == EINTR)
            continue;

        if (result <= 0)
        {
            printf("TCP send failed: %d\n", errno);
            return ESP_FAIL;
        }

        sent += result;
    }

    return ESP_OK;
}

esp_err_t audio_transfer_send(
    const int16_t *buffer,
    size_t sample_count)
{
    if (buffer == NULL ||
        sample_count == 0 ||
        sample_count > TOTAL_SAMPLES)
    {
        return ESP_ERR_INVALID_ARG;
    }

    size_t audio_bytes =
        sample_count * sizeof(int16_t);

    // Create a TCP socket
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);

    if (sock < 0)
    {
        printf("Socket creation failed\n");
        return ESP_FAIL;
    }

    struct timeval timeout = {
        .tv_sec = 5,
        .tv_usec = 0
    };

    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO,
               &timeout, sizeof(timeout));

    // Configure receiver address
    struct sockaddr_in server_addr = {0};

    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(SERVER_PORT);

    if (inet_pton(AF_INET, SERVER_IP,
                  &server_addr.sin_addr) != 1)
    {
        close(sock);
        return ESP_ERR_INVALID_ARG;
    }

    printf("Connecting to audio receiver...\n");

    if (connect(sock,
                (struct sockaddr *)&server_addr,
                sizeof(server_addr)) != 0)
    {
        printf("TCP connection failed: %d\n", errno);
        close(sock);
        return ESP_FAIL;
    }

    printf("TCP connected!\n");

    // Build metadata required by Python receiver
    char header[256];

    int header_length = snprintf(
        header,
        sizeof(header),
        "{\"attempt_id\":\"tcp_test_001\","
        "\"target_word\":\"water\","
        "\"sample_rate\":%d,"
        "\"bits\":16,\"channels\":1,"
        "\"payload_length\":%zu}",
        SAMPLE_RATE,
        audio_bytes
    );

    if (header_length <= 0 ||
        header_length >= sizeof(header))
    {
        close(sock);
        return ESP_FAIL;
    }

    // Convert header length to network byte order
    uint32_t network_length =
        htonl((uint32_t)header_length);

    esp_err_t result = send_all(
        sock,
        &network_length,
        sizeof(network_length)
    );

    // Send JSON header
    if (result == ESP_OK)
    {
        result = send_all(
            sock,
            header,
            header_length
        );
    }

    // Send raw PCM audio
    if (result == ESP_OK)
    {
        result = send_all(
            sock,
            buffer,
            audio_bytes
        );
    }

    close(sock);

    if (result == ESP_OK)
    {
        printf("Audio transmitted: %zu bytes\n",
               audio_bytes);
    }

    return result;
}
