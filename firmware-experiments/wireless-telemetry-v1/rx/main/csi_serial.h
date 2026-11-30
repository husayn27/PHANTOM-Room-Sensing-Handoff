#pragma once
#include <stdint.h>
void csi_serial_start(void);
uint32_t csi_serial_dropped(void);
void csi_serial_begin(void);
void csi_serial_printf(const char *format, ...) __attribute__((format(printf, 1, 2)));
void csi_serial_end(void);
