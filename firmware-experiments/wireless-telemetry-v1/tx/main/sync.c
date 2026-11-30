/* Health beacons + sync-probe replies per docs/PHANTOM_WIRELESS_FIRMWARE.md
 * section 1.3.
 *
 * - Every 5 s emit PHANTOM_NODE_HEALTH through emit_line(), which reaches
 *   BOTH the UART console and the telemetry queue (when active).
 * - UDP listener on the telemetry port answers "PHS1,<t0_host_ns>" probes
 *   with "PHS1,<t0_host_ns>,<device_us>" for round-trip offset estimation
 *   (target <= 5 ms per PHANTOM_CSI_INTEGRITY.md section 5). This is the
 *   only inbound traffic the node accepts in v1.
 */
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <errno.h>
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "sync.h"
#include "telemetry.h"
#include "wifi_link.h"

#define HEALTH_PERIOD_MS 5000
#define SYNC_PROBE_MAGIC "PHS1,"

/* Drop/fault counters live in the tree-specific sources; weak defaults keep
 * this shared file identical between the tx tree (no CSI path) and rx. */
__attribute__((weak)) uint32_t csi_serial_dropped(void)
{
    return 0;
}

__attribute__((weak)) uint32_t radar_uart_fault_count(void)
{
    return 0;
}

static void emit_health(void)
{
    static uint32_t seq;
    const int64_t now_us = esp_timer_get_time();
    char rssi_field[8];
    /* AP mode hosts the network: there is no association RSSI to report,
     * so keep the field NA (schema stable, no fabricated value). */
    if (wifi_link_associated() && !wifi_link_ap_mode()) {
        snprintf(rssi_field, sizeof(rssi_field), "%d", wifi_link_rssi());
    } else {
        snprintf(rssi_field, sizeof(rssi_field), "NA");
    }
    char line[192];
    int n = snprintf(line, sizeof(line),
                     "PHANTOM_NODE_HEALTH,%" PRIu32 ",%" PRId64 ",%" PRIu32
                     ",%" PRIu32 ",%" PRIu32 ",%s,%" PRIu32 ",%" PRIu32
                     ",%" PRIu32 ",%" PRIu32 "\n",
                     seq++, now_us, (uint32_t)(now_us / 1000000LL),
                     (uint32_t)esp_get_free_heap_size(),
                     (uint32_t)esp_get_minimum_free_heap_size(),
                     rssi_field, wifi_link_assoc_uptime_s(),
                     telemetry_drop_count(), csi_serial_dropped(),
                     radar_uart_fault_count());
    if (n > 0) {
        emit_line(line, (size_t)(n < (int)sizeof(line) ? n : (int)sizeof(line) - 1));
    }
}

static void sync_task(void *unused)
{
    (void)unused;
    int sock = -1;
    TickType_t last_health = 0;
    for (;;) {
        const TickType_t now = xTaskGetTickCount();
        if (now - last_health >= pdMS_TO_TICKS(HEALTH_PERIOD_MS)) {
            last_health = now;
            emit_health();
        }
        if (sock < 0) {
            sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
            if (sock < 0) {
                vTaskDelay(pdMS_TO_TICKS(1000));
                continue;
            }
            int one = 1;
            setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in addr = {
                .sin_family = AF_INET,
                .sin_port = htons(telemetry_port()),
                .sin_addr.s_addr = htonl(INADDR_ANY),
            };
            if (bind(sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
                close(sock);
                sock = -1;
                vTaskDelay(pdMS_TO_TICKS(1000));
                continue;
            }
        }
        char buf[96];
        struct sockaddr_in src;
        socklen_t src_len = sizeof(src);
        /* Short receive timeout keeps the 5 s health cadence exact. */
        struct timeval tv = {.tv_sec = 0, .tv_usec = 250000};
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        int n = recvfrom(sock, buf, sizeof(buf) - 1, 0,
                         (struct sockaddr *)&src, &src_len);
        if (n < 0) {
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                close(sock);
                sock = -1;
            }
            continue;
        }
        buf[n] = 0;
        if (strncmp(buf, SYNC_PROBE_MAGIC, strlen(SYNC_PROBE_MAGIC)) != 0) {
            continue;
        }
        const char *t0 = buf + strlen(SYNC_PROBE_MAGIC);
        const size_t t0_len = strcspn(t0, ",\r\n");
        if (t0_len == 0 || t0_len > 24) {
            continue;
        }
        char reply[64];
        int rn = snprintf(reply, sizeof(reply), "PHS1,%.*s,%" PRId64 "\n",
                          (int)t0_len, t0, esp_timer_get_time());
        if (rn > 0) {
            sendto(sock, reply, (size_t)(rn < (int)sizeof(reply) ? rn : (int)sizeof(reply) - 1),
                   0, (struct sockaddr *)&src, src_len);
        }
    }
}

void sync_start(void)
{
    if (xTaskCreatePinnedToCore(sync_task, "phantom_sync", 4096, NULL, 1,
                                NULL, 1) != pdPASS) {
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
}
