#pragma once
/* Infrastructure STA association for PHANTOM wireless telemetry.
 * Credentials and addresses come from NVS namespace "phantom" only; nothing
 * is compiled in and credentials are never logged. NVS is never erased.
 * If credentials are absent the node runs association-less, byte-identical
 * to the deployed firmware (fail-open). */
#include <stdbool.h>
#include <stdint.h>

void wifi_link_start(void);
bool wifi_link_associated(void);
int wifi_link_rssi(void);               /* dBm; valid only when associated */
uint32_t wifi_link_assoc_uptime_s(void); /* 0 when not associated */
