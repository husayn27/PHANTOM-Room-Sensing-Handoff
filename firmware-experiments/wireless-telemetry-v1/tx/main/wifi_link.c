/* Link layer per docs/PHANTOM_WIRELESS_FIRMWARE.md section 1.1, plus Path B
 * SoftAP hosting per docs/PHANTOM_NETWORK_DECISION.md section 2.
 *
 * STA mode (NVS ap_mode absent or 0):
 * - Credentials from NVS "phantom" keys ssid/pass; absent -> emit
 *   PHANTOM_LINK_FAULT,nvs_missing and run association-less (deployed
 *   behavior, fail-open).
 * - Static IPv4 from NVS keys ip/gw/netmask when all present, else DHCP.
 * - Channel forced to the sensing channel (11) after connect so association
 *   never moves the single radio off the ESP-NOW sensing link.
 * - WIFI_PS_NONE (also set by app_main wifi_init), WPA2-PSK, PMF off.
 * - Watchdog task retries with backoff 1/2/5/10/30 s (capped) and emits
 *   PHANTOM_LINK_FAULT,<state> records; never reboots, never erases NVS.
 *
 * AP mode (NVS ap_mode = 1):
 * - Node HOSTS the WPA2 SoftAP (NVS ap_ssid/ap_pass) pinned to the sensing
 *   channel, so the ESP-NOW sensing link keeps its home channel. The AP
 *   interface MAC stays factory, distinct from the sensing source MAC, so
 *   the receiver's CSI filter is unaffected (channel-unity + MAC-filter
 *   invariants from PHANTOM_CSI_INTEGRITY.md both hold).
 * - Default AP netif: 192.168.4.1/24 with DHCP server; stations are the
 *   laptop collector and the peer sensing node.
 * - No watchdog: the AP has nothing to associate to. Stations reconnect
 *   themselves; node reboot re-hosts the AP from boot.
 */
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "nvs.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_mac.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "wifi_link.h"
#include "telemetry.h"

#define PHANTOM_NVS_NAMESPACE "phantom"
#define PHANTOM_CHANNEL       11

static bool read_str(nvs_handle_t nvs, const char *key, char *out, size_t out_size);

/* Watchdog events posted from the Wi-Fi event handler. */
#define EV_DISCONNECTED 1
#define EV_GOT_IP       2

static const char *TAG = "wifi_link";
static esp_netif_t *s_netif;
static QueueHandle_t s_events;
static volatile bool s_associated;
static volatile int s_rssi;
static int64_t s_assoc_since_us;
static int s_last_reason;
static bool s_ap_configured;

bool wifi_link_ap_mode(void)
{
    /* Read before every decision (app_main calls this pre-wifi-start, before
     * any other state exists). NVS access only; no caching, no side effects. */
    nvs_handle_t nvs;
    if (nvs_open(PHANTOM_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        return false;
    }
    uint8_t ap_mode = 0;
    esp_err_t err = nvs_get_u8(nvs, "ap_mode", &ap_mode);
    nvs_close(nvs);
    return err == ESP_OK && ap_mode != 0;
}

esp_err_t wifi_link_ap_configure(void)
{
    /* Path B SoftAP: PHANTOM-LOCAL on the sensing channel. Called from
     * app_main between esp_wifi_set_mode(WIFI_MODE_APSTA) and
     * esp_wifi_start() so the AP comes up with its config at start. */
    nvs_handle_t nvs;
    if (nvs_open(PHANTOM_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        ESP_LOGW(TAG, "ap_mode set but no NVS namespace; AP not configured");
        return ESP_ERR_NVS_NOT_FOUND;
    }
    char ssid[33] = {0};
    char pass[65] = {0};
    const bool have_cred = read_str(nvs, "ap_ssid", ssid, sizeof(ssid)) &&
                           read_str(nvs, "ap_pass", pass, sizeof(pass));
    nvs_close(nvs);
    if (!have_cred) {
        ESP_LOGW(TAG, "ap_mode set but ap_ssid/ap_pass missing; AP not configured");
        return ESP_ERR_NVS_NOT_FOUND;
    }
    wifi_config_t cfg = {0};
    strncpy((char *)cfg.ap.ssid, ssid, sizeof(cfg.ap.ssid) - 1);
    cfg.ap.ssid_len = (uint8_t)strnlen(ssid, sizeof(cfg.ap.ssid) - 1);
    strncpy((char *)cfg.ap.password, pass, sizeof(cfg.ap.password) - 1);
    cfg.ap.channel = PHANTOM_CHANNEL;   /* channel unity with the ESP-NOW link */
    cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
    cfg.ap.max_connection = 4;
    cfg.ap.beacon_interval = 100;
    cfg.ap.pmf_cfg.capable = false;
    cfg.ap.pmf_cfg.required = false;
    esp_err_t err = esp_wifi_set_config(WIFI_IF_AP, &cfg);
    memset(&cfg, 0, sizeof(cfg));       /* do not retain the passphrase */
    memset(pass, 0, sizeof(pass));
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_wifi_set_config(AP): %s", esp_err_to_name(err));
        return err;
    }
    s_ap_configured = true;
    return ESP_OK;
}

bool wifi_link_associated(void)
{
    return s_associated;
}

int wifi_link_rssi(void)
{
    return s_rssi;
}

uint32_t wifi_link_assoc_uptime_s(void)
{
    if (!s_associated) {
        return 0;
    }
    return (uint32_t)((esp_timer_get_time() - s_assoc_since_us) / 1000000LL);
}

static void link_fault(const char *state)
{
    char line[96];
    int n = snprintf(line, sizeof(line), "PHANTOM_LINK_FAULT,%s,%d\n", state, s_last_reason);
    if (n > 0) {
        emit_line(line, (size_t)(n < (int)sizeof(line) ? n : (int)sizeof(line) - 1));
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) {
        /* Channel unity: sta.channel=11 is only a scan HINT (scan starts at 11
         * but continues), so the AP we landed on may use another channel.
         * NEVER re-channel a live link (that desyncs the STA from its AP and
         * kills the ESP-NOW sensing link, whose peer is pinned to channel
         * PHANTOM_CHANNEL). If the AP is not on the sensing channel, leave it
         * and let the watchdog retry; the strongest AP on ch 11 wins. */
        const wifi_event_sta_connected_t *c = (const wifi_event_sta_connected_t *)data;
        if (c && c->channel != PHANTOM_CHANNEL) {
            s_last_reason = -2; /* wrong_channel (internal code) */
            esp_wifi_disconnect();
            return;
        }
        esp_wifi_set_ps(WIFI_PS_NONE);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        const wifi_event_sta_disconnected_t *d = (const wifi_event_sta_disconnected_t *)data;
        s_last_reason = d ? d->reason : -1;
        s_associated = false;
        uint8_t ev = EV_DISCONNECTED;
        xQueueSend(s_events, &ev, 0);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED) {
        const wifi_event_ap_staconnected_t *c = (const wifi_event_ap_staconnected_t *)data;
        if (c) {
            ESP_LOGI(TAG, "AP station joined " MACSTR, MAC2STR(c->mac));
        }
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) {
        ESP_LOGI(TAG, "AP station left");
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STOP) {
        s_associated = false;
        s_last_reason = -3; /* ap_stop (internal code) */
        link_fault("ap_stop");
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const ip_event_got_ip_t *ip = (const ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "GOT_IP " IPSTR, IP2STR(&ip->ip_info.ip));
        wifi_ap_record_t ap;
        if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
            s_rssi = ap.rssi;
        }
        s_associated = true;
        s_assoc_since_us = esp_timer_get_time();
        uint8_t ev = EV_GOT_IP;
        xQueueSend(s_events, &ev, 0);
    }
}

static void wifi_link_watchdog(void *unused)
{
    (void)unused;
    static const int backoff_ms[] = {1000, 2000, 5000, 10000, 30000};
    size_t attempt = 0;
    esp_err_t err = esp_wifi_connect();
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_wifi_connect: %s", esp_err_to_name(err));
    }
    for (;;) {
        uint8_t ev;
        if (xQueueReceive(s_events, &ev, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (ev == EV_GOT_IP) {
            attempt = 0;
            continue;
        }
        /* EV_DISCONNECTED */
        link_fault("disconnected");
        size_t idx = attempt < sizeof(backoff_ms) / sizeof(backoff_ms[0])
                         ? attempt
                         : sizeof(backoff_ms) / sizeof(backoff_ms[0]) - 1;
        vTaskDelay(pdMS_TO_TICKS(backoff_ms[idx]));
        if (attempt < SIZE_MAX - 1) {
            attempt++;
        }
        err = esp_wifi_connect();
        if (err != ESP_OK) {
            link_fault("connect_call");
        }
    }
}

static bool read_str(nvs_handle_t nvs, const char *key, char *out, size_t out_size)
{
    size_t len = out_size;
    if (nvs_get_str(nvs, key, out, &len) != ESP_OK || len == 0 || len > out_size) {
        return false;
    }
    return true;
}

void wifi_link_start(void)
{
    if (wifi_link_ap_mode()) {
        /* Path B: this node hosts PHANTOM-LOCAL. The AP interface was
         * configured pre-start by wifi_link_ap_configure() (called from
         * app_main); here we bring up the default AP netif (192.168.4.1/24,
         * DHCP server). Same missed-event fix as the STA path: the netif is
         * created after esp_wifi_start(), so AP_START already fired. */
        if (!s_ap_configured) {
            link_fault("ap_config");
            ESP_LOGW(TAG, "ap_mode set but AP not configured; sensing-only");
            return;
        }
        s_netif = esp_netif_create_default_wifi_ap();
        if (!s_netif) {
            link_fault("netif_alloc");
            return;
        }
        /* The netif is created after esp_wifi_start(), so the real AP_START
         * event fired while s_wifi_netifs[WIFI_IF_AP] was still NULL and the
         * default handler skipped it. Re-post the event: the default handler
         * (attached during create) then runs the COMPLETE wifi_start path:
         * rxcb registration (AP is ready-when-started), netstack buffer
         * callbacks, netif start, and DHCP server start. Calling only
         * esp_netif_action_start() skips the rxcb, which leaves the DHCP
         * server deaf (observed on bench: stations associate, no leases). */
        ESP_ERROR_CHECK(esp_event_post(WIFI_EVENT, WIFI_EVENT_AP_START,
                                       NULL, 0, portMAX_DELAY));
        ESP_LOGI(TAG, "AP_START re-posted (netif created after wifi start)");
        ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                                   wifi_event_handler, NULL));
        /* The AP is already up (AP_START fired during esp_wifi_start); the
         * telemetry gate opens now. Sends to a not-yet-joined collector fail
         * silently in lwIP, exactly like a brief STA outage. */
        s_associated = true;
        s_assoc_since_us = esp_timer_get_time();
        return;
    }

    nvs_handle_t nvs;
    if (nvs_open(PHANTOM_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        link_fault("nvs_missing");
        ESP_LOGW(TAG, "no NVS namespace '%s'; running association-less", PHANTOM_NVS_NAMESPACE);
        return;
    }
    char ssid[33] = {0};
    char pass[65] = {0};
    const bool have_cred = read_str(nvs, "ssid", ssid, sizeof(ssid)) &&
                           read_str(nvs, "pass", pass, sizeof(pass));
    char ip_s[16] = {0}, gw_s[16] = {0}, nm_s[16] = {0};
    const bool have_static = read_str(nvs, "ip", ip_s, sizeof(ip_s)) &&
                             read_str(nvs, "gw", gw_s, sizeof(gw_s)) &&
                             read_str(nvs, "netmask", nm_s, sizeof(nm_s));
    nvs_close(nvs);
    if (!have_cred) {
        link_fault("nvs_missing");
        ESP_LOGW(TAG, "no phantom/ssid+pass in NVS; running association-less");
        return;
    }

    s_netif = esp_netif_create_default_wifi_sta();
    if (!s_netif) {
        link_fault("netif_alloc");
        return;
    }
    /* This netif is created after esp_wifi_start(), so it missed the
     * WIFI_EVENT_STA_START event that normally triggers its lwIP bring-up.
     * The STA rxcb registers on CONNECT, and delivering a frame to a netif
     * whose lwIP input was never initialized crashes the CPU (observed on
     * bench: InstrFetchProhibited in esp_netif_receive). Re-post the event
     * so the default handler runs the complete wifi_start path (netstack
     * buffer callbacks + action_start), exactly as on a real STA_START. */
    ESP_ERROR_CHECK(esp_event_post(WIFI_EVENT, WIFI_EVENT_STA_START,
                                   NULL, 0, portMAX_DELAY));
    ESP_LOGI(TAG, "STA_START re-posted (netif created after wifi start)");
    if (have_static) {
        esp_netif_ip_info_t info = {0};
        if (esp_netif_str_to_ip4(ip_s, &info.ip) == ESP_OK &&
            esp_netif_str_to_ip4(gw_s, &info.gw) == ESP_OK &&
            esp_netif_str_to_ip4(nm_s, &info.netmask) == ESP_OK) {
            esp_netif_dhcpc_stop(s_netif);
            if (esp_netif_set_ip_info(s_netif, &info) != ESP_OK) {
                link_fault("static_ip");
            }
        } else {
            link_fault("static_ip_parse");
        }
    }

    wifi_config_t cfg = {0};
    strncpy((char *)cfg.sta.ssid, ssid, sizeof(cfg.sta.ssid) - 1);
    strncpy((char *)cfg.sta.password, pass, sizeof(cfg.sta.password) - 1);
    cfg.sta.channel = PHANTOM_CHANNEL; /* restrict scan to the sensing channel */
    cfg.sta.scan_method = WIFI_FAST_SCAN;
    cfg.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
    cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    cfg.sta.pmf_cfg.capable = false;
    cfg.sta.pmf_cfg.required = false;
    if (esp_wifi_set_config(WIFI_IF_STA, &cfg) != ESP_OK) {
        link_fault("config");
        return;
    }
    memset(&cfg, 0, sizeof(cfg)); /* do not retain the passphrase */
    memset(pass, 0, sizeof(pass));

    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                               wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                               wifi_event_handler, NULL));
    esp_wifi_set_ps(WIFI_PS_NONE);

    s_events = xQueueCreate(8, sizeof(uint8_t));
    if (!s_events ||
        xTaskCreatePinnedToCore(wifi_link_watchdog, "wifi_link", 3072, NULL, 2,
                                NULL, 1) != pdPASS) {
        link_fault("task_alloc");
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
}
