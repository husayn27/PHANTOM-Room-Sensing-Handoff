#pragma once
/* UDP data plane (PHW1 datagrams) per docs/PHANTOM_WIRELESS_FIRMWARE.md
 * section 1.2, plus the shared emit_line() output helper.
 * Datagram layout matches phantom_wireless.py: header "<4sB6sIqB"
 * (magic PHW1, version 1, factory MAC, uint32 payload_seq, int64 device_us,
 * uint8 record_count), newline-joined payload, 12-byte truncated
 * HMAC-SHA256 over header+payload keyed by the PSK from NVS. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

void telemetry_start(void);
bool telemetry_active(void);       /* associated && PSK && collector address */
uint32_t telemetry_drop_count(void);
uint16_t telemetry_port(void); /* collector port (NVS or default 8790) */
void telemetry_enqueue(const char *line, size_t len);
/* Write one complete line record to UART (deployed behavior, always) and,
 * when telemetry is active, additionally queue it for UDP batching. */
void emit_line(const char *line, size_t len);
