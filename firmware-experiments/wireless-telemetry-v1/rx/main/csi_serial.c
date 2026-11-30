/* Format the existing CSV unchanged; never block the Wi-Fi callback on USB.
 * One stdio fwrite per complete message shares the FILE lock with radar output.
 */
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdbool.h>
#include <inttypes.h>
#include <stdatomic.h>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "telemetry.h"

typedef struct {
    size_t size;
    char bytes[2048];
} csi_message_t;
static QueueHandle_t queue;
static csi_message_t pending; /* Wi-Fi invokes its CSI callback serially. */
static bool overflow;
static _Atomic uint32_t dropped;

uint32_t csi_serial_dropped(void)
{
    return atomic_load(&dropped);
}

void csi_serial_begin(void)
{
    pending.size = 0;
    overflow = false;
}

void csi_serial_printf(const char *format, ...)
{
    if (overflow) {
        return;
    }
    va_list args;
    va_start(args, format);
    int n = vsnprintf(pending.bytes + pending.size, sizeof(pending.bytes) - pending.size, format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= sizeof(pending.bytes) - pending.size) {
        overflow = true;
    } else {
        pending.size += n;
    }
}

void csi_serial_end(void)
{
    if (overflow || xQueueSend(queue, &pending, 0) != pdTRUE) {
        atomic_fetch_add(&dropped, 1);
    }
}

static void csi_writer(void *unused)
{
    (void)unused;
    csi_message_t message;
    uint32_t reported = 0;
    for (;;) {
        if (xQueueReceive(queue, &message, pdMS_TO_TICKS(200)) == pdTRUE) {
            /* emit_line() runs here, in the writer task, never in the Wi-Fi
             * callback; telemetry stays below CSI priority. */
            emit_line(message.bytes, message.size);
        }
        uint32_t count = atomic_load(&dropped);
        if (count != reported) {
            char drop_line[48];
            int dn = snprintf(drop_line, sizeof(drop_line), "PHANTOM_CSI_DROP,%" PRIu32 "\n", count);
            if (dn > 0) {
                emit_line(drop_line, (size_t)(dn < (int)sizeof(drop_line) ? dn : (int)sizeof(drop_line) - 1));
            }
            reported = count;
        }
    }
}

void csi_serial_start(void)
{
    queue = xQueueCreate(8, sizeof(csi_message_t));
    if (!queue || xTaskCreatePinnedToCore(csi_writer, "csi_serial", 4096, NULL, 2, NULL, 1) != pdPASS) {
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
}
