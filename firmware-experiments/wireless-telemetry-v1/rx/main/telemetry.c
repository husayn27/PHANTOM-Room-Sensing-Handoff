/* UDP telemetry plane per docs/PHANTOM_WIRELESS_FIRMWARE.md section 1.2.
 *
 * - Bounded queue: depth 16 of 2048-byte slots; overflow increments a drop
 *   counter surfaced in PHANTOM_NODE_HEALTH (drops visible, never silent).
 * - Telemetry task runs BELOW the CSI writer task (priority 1 vs 2) so UDP
 *   work can never delay CSI handling; nothing here runs in the Wi-Fi
 *   callback.
 * - Batches queued lines up to ~1200 payload bytes into one PHW1 datagram,
 *   HMAC-SHA256 truncated to 12 bytes via the mbedTLS md.h API, keyed by the
 *   PSK from NVS "phantom/psk". UDP only; no retransmitting transport.
 * - No association, PSK, or collector address -> lines stay UART-only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <inttypes.h>
#include "nvs.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_timer.h"
#include "esp_netif.h"
#include "mbedtls/md.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "telemetry.h"
#include "wifi_link.h"

#define TELEMETRY_QUEUE_DEPTH   16
#define TELEMETRY_SLOT_BYTES    2048
#define TELEMETRY_BATCH_BYTES   1200
#define TELEMETRY_FLUSH_MS      100
#define PHW1_HEADER_BYTES       24 /* "<4sB6sIqB" */
#define PHW1_TAG_BYTES          12
#define PHW1_MAX_DATAGRAM       2048
#define PHANTOM_NVS_NAMESPACE   "phantom"
#define DEFAULT_COLLECTOR_PORT  8790
#define MIN_PSK_BYTES           16 /* matches phantom_wireless.validate_key */

typedef struct {
    size_t len;
    char bytes[TELEMETRY_SLOT_BYTES];
} telemetry_slot_t;

static const char *TAG = "telemetry";
static QueueHandle_t s_queue;
static _Atomic uint32_t s_dropped;
static uint8_t s_psk[64];
static size_t s_psk_len;
static uint32_t s_collector_ip; /* network byte order; 0 when unset */
static uint16_t s_collector_port = DEFAULT_COLLECTOR_PORT;
static uint8_t s_factory_mac[6];

bool telemetry_active(void)
{
    return wifi_link_associated() && s_psk_len >= MIN_PSK_BYTES && s_collector_ip != 0;
}

uint32_t telemetry_drop_count(void)
{
    return atomic_load(&s_dropped);
}

uint16_t telemetry_port(void)
{
    return s_collector_port;
}

void telemetry_enqueue(const char *line, size_t len)
{
    if (!s_queue || !line || len == 0 || len > TELEMETRY_SLOT_BYTES) {
        atomic_fetch_add(&s_dropped, 1);
        return;
    }
    /* The slot comes from the HEAP, not the caller's stack: emitters such as
     * csi_writer already hold a 2052-byte message buffer on a 4096-byte task
     * stack, and a stack-resident slot here overflowed csi_serial the moment
     * telemetry first activated (bench: stack overflow on first GOT_IP). */
    telemetry_slot_t *slot = (telemetry_slot_t *)malloc(sizeof(telemetry_slot_t));
    if (!slot) {
        atomic_fetch_add(&s_dropped, 1);
        return;
    }
    slot->len = len;
    memcpy(slot->bytes, line, len);
    if (xQueueSend(s_queue, slot, 0) != pdTRUE) {
        atomic_fetch_add(&s_dropped, 1);
    }
    free(slot);
}

void emit_line(const char *line, size_t len)
{
    if (!line || len == 0) {
        return;
    }
    /* UART path byte-identical to the deployed firmware (fallback + debug). */
    fwrite(line, 1, len, stdout);
    fflush(stdout);
    if (telemetry_active()) {
        telemetry_enqueue(line, len);
    }
}

static void hmac_sha256_12(const uint8_t *body, size_t body_len, uint8_t out[PHW1_TAG_BYTES])
{
    uint8_t full[32];
    const mbedtls_md_info_t *info = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (info && mbedtls_md_hmac(info, s_psk, s_psk_len, body, body_len, full) == 0) {
        memcpy(out, full, PHW1_TAG_BYTES);
    } else {
        memset(out, 0, PHW1_TAG_BYTES);
    }
    memset(full, 0, sizeof(full));
}

/* PSK from NVS: hex string (even length, all hex) decodes to bytes, else the
 * raw string bytes are the key; both mirror phantom_wireless.key_from_env. */
static size_t load_psk(void)
{
    nvs_handle_t nvs;
    char raw[129];
    size_t len = sizeof(raw);
    if (nvs_open(PHANTOM_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        return 0;
    }
    esp_err_t err = nvs_get_str(nvs, "psk", raw, &len);
    nvs_close(nvs);
    if (err != ESP_OK || len < 2) {
        return 0;
    }
    len -= 1; /* exclude NUL */
    bool hex = (len % 2 == 0) && len / 2 <= sizeof(s_psk);
    for (size_t i = 0; hex && i < len; ++i) {
        char c = raw[i];
        hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    size_t out = 0;
    if (hex) {
        for (size_t i = 0; i < len; i += 2) {
            unsigned v;
            sscanf(raw + i, "%2x", &v);
            s_psk[out++] = (uint8_t)v;
        }
    } else if (len <= sizeof(s_psk)) {
        memcpy(s_psk, raw, len);
        out = len;
    }
    memset(raw, 0, sizeof(raw));
    return out;
}

static void load_collector(void)
{
    nvs_handle_t nvs;
    if (nvs_open(PHANTOM_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        return;
    }
    char ip_s[40] = {0};
    size_t len = sizeof(ip_s);
    if (nvs_get_str(nvs, "collector_ip", ip_s, &len) == ESP_OK) {
        esp_ip4_addr_t a;
        if (esp_netif_str_to_ip4(ip_s, &a) == ESP_OK) {
            s_collector_ip = a.addr;
        }
    }
    uint16_t port = 0;
    if (nvs_get_u16(nvs, "collector_port", &port) == ESP_OK && port != 0) {
        s_collector_port = port;
    }
    nvs_close(nvs);
}

static void telemetry_task(void *unused)
{
    (void)unused;
    /* Static: this task is a single instance, and these 5+ KB of working
     * buffers must not sit on its 4096-byte stack. */
    static uint8_t datagram[PHW1_MAX_DATAGRAM];
    static uint8_t payload[TELEMETRY_BATCH_BYTES];
    static telemetry_slot_t slot;
    static telemetry_slot_t stale;
    uint32_t payload_seq = 0;
    int sock = -1;

    for (;;) {
        if (!telemetry_active()) {
            if (sock >= 0) {
                close(sock);
                sock = -1;
            }
            /* Drain queued lines while inactive so the queue stays bounded;
             * each drained record is a visible drop. */
            bool drained = false;
            while (xQueueReceive(s_queue, &stale, 0) == pdTRUE) {
                atomic_fetch_add(&s_dropped, 1);
                drained = true;
            }
            if (!drained) {
                vTaskDelay(pdMS_TO_TICKS(500));
            }
            continue;
        }
        if (sock < 0) {
            sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
            if (sock < 0) {
                vTaskDelay(pdMS_TO_TICKS(500));
                continue;
            }
        }

        /* Batch: wait up to FLUSH_MS for the first line, then keep adding
         * while the joined payload stays under TELEMETRY_BATCH_BYTES. */
        size_t used = 0;
        uint8_t records = 0;
        TickType_t wait = pdMS_TO_TICKS(TELEMETRY_FLUSH_MS);
        for (;;) {
            if (xQueueReceive(s_queue, &slot, wait) != pdTRUE) {
                break; /* flush timeout */
            }
            wait = 0;
            size_t len = slot.len;
            while (len > 0 && slot.bytes[len - 1] == '\n') {
                len--; /* payload is newline-joined, no trailing newline */
            }
            size_t extra = len + (records > 0 ? 1 : 0);
            if (records == 255 || used + extra > sizeof(payload)) {
                /* Requeue attempt would reorder; drop visibly instead. */
                atomic_fetch_add(&s_dropped, 1);
                continue;
            }
            if (records > 0) {
                payload[used++] = '\n';
            }
            memcpy(payload + used, slot.bytes, len);
            used += len;
            records++;
            if (used >= sizeof(payload) - TELEMETRY_SLOT_BYTES) {
                break; /* next line cannot fit */
            }
        }
        if (records == 0) {
            continue;
        }

        /* Header "<4sB6sIqB", little-endian (esp32 is little-endian). */
        uint8_t *p = datagram;
        memcpy(p, "PHW1", 4);
        p += 4;
        *p++ = 1; /* version */
        memcpy(p, s_factory_mac, 6);
        p += 6;
        uint32_t seq_le = payload_seq;
        memcpy(p, &seq_le, 4);
        p += 4;
        int64_t us_le = esp_timer_get_time();
        memcpy(p, &us_le, 8);
        p += 8;
        *p++ = (uint8_t)records;
        memcpy(p, payload, used);
        const size_t body_len = (size_t)(p - datagram) + used;
        hmac_sha256_12(datagram, body_len, datagram + body_len);
        const size_t total = body_len + PHW1_TAG_BYTES;

        struct sockaddr_in dest = {
            .sin_family = AF_INET,
            .sin_port = htons(s_collector_port),
            .sin_addr.s_addr = s_collector_ip,
        };
        if (sendto(sock, datagram, total, 0, (struct sockaddr *)&dest,
                   sizeof(dest)) < 0) {
            /* UDP loss stays measurable; never retransmit (integrity doc 3). */
            ESP_LOGD(TAG, "sendto failed: errno %d", errno);
        }
        payload_seq++;
    }
}

void telemetry_start(void)
{
    esp_efuse_mac_get_default(s_factory_mac);
    s_psk_len = load_psk();
    load_collector();
    s_queue = xQueueCreate(TELEMETRY_QUEUE_DEPTH, sizeof(telemetry_slot_t));
    /* Priority 1: strictly below the CSI writer task (priority 2). */
    if (!s_queue ||
        xTaskCreatePinnedToCore(telemetry_task, "telemetry", 4096, NULL, 1,
                                NULL, 1) != pdPASS) {
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
    ESP_LOGI(TAG, "telemetry %s (psk %s, collector %s)",
             telemetry_active() ? "armed" : "standby",
             s_psk_len >= MIN_PSK_BYTES ? "present" : "absent",
             s_collector_ip ? "set" : "unset");
}
