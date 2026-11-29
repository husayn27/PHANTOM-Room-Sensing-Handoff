#pragma once
void csi_serial_start(void);
void csi_serial_begin(void);
void csi_serial_printf(const char *format, ...) __attribute__((format(printf, 1, 2)));
void csi_serial_end(void);
