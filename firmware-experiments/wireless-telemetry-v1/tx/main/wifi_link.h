#pragma once
/* Infrastructure STA association for PHANTOM wireless telemetry.
 * Credentials and addresses come from NVS namespace "phantom" only; nothing
 * is compiled in and credentials are never logged. NVS is never erased.
 * If credentials are absent the node runs association-less, byte-identical
 * to the deployed firmware (fail-open). */
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

void wifi_link_start(void);
bool wifi_link_associated(void);
int wifi_link_rssi(void);               /* dBm; valid only when associated */
uint32_t wifi_link_assoc_uptime_s(void); /* 0 when not associated */

/* Path B (docs/PHANTOM_NETWORK_DECISION.md section 2): when NVS "phantom"
 * key ap_mode (u8) is 1, this node HOSTS the PHANTOM-LOCAL WPA2 SoftAP on
 * the sensing channel instead of associating to infrastructure. wifi_init
 * reads this before esp_wifi_set_mode(); wifi_link_ap_configure() must run
 * between set_mode and esp_wifi_start() so the AP starts with its config. */
bool wifi_link_ap_mode(void);
esp_err_t wifi_link_ap_configure(void);
