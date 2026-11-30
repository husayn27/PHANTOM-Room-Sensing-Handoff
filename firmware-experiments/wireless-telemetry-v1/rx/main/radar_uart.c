/* Passive UART evidence only. No radar configuration/transmit operation. */
#include <stdio.h>
#include <stdatomic.h>
#include <inttypes.h>
#include "driver/uart.h"
#include "esp_err.h"
#include "esp_mac.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "telemetry.h"

static QueueHandle_t events;
static _Atomic uint32_t fault_count;

uint32_t radar_uart_fault_count(void)
{
    return atomic_load(&fault_count);
}

static void radar_reader(void *unused)
{
    (void)unused;
    uint8_t bytes[128];
    uint32_t sequence = 0;
    for (;;) {
        uart_event_t event;
        while (xQueueReceive(events, &event, 0) == pdTRUE) {
            if (event.type == UART_FIFO_OVF || event.type == UART_BUFFER_FULL ||
                event.type == UART_PARITY_ERR || event.type == UART_FRAME_ERR) {
                atomic_fetch_add(&fault_count, 1);
                char fault[64];
                int fn = snprintf(fault, sizeof(fault), "PHANTOM_UART_FAULT,%" PRId64 ",%d\n",
                                  esp_timer_get_time(), event.type);
                if (fn > 0) {
                    emit_line(fault, (size_t)(fn < (int)sizeof(fault) ? fn : (int)sizeof(fault) - 1));
                }
            }
        }
        int n = uart_read_bytes(UART_NUM_2, bytes, sizeof(bytes), pdMS_TO_TICKS(20));
        if (n <= 0) {
            continue;
        }
        int64_t received_us = esp_timer_get_time();
        char line[384];
        int offset = snprintf(line, sizeof(line), "PHANTOM_UART_V1,%" PRIu32 ",%" PRId64 ",",
                              sequence++, received_us);
        for (int i = 0; i < n; ++i) {
            offset += snprintf(line + offset, sizeof(line) - offset, "%02x", bytes[i]);
        }
        line[offset++] = '\n';
        /* One write per record via the shared emit path (UART + telemetry). */
        emit_line(line, (size_t)offset);
    }
}

void radar_uart_start(void)
{
    uart_config_t config = {
        .baud_rate = 256000,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_param_config(UART_NUM_2, &config));
    ESP_ERROR_CHECK(uart_set_pin(UART_NUM_2, UART_PIN_NO_CHANGE, 16,
                                UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_2, 4096, 0, 32, &events, 0));
    uint8_t mac[6];
    ESP_ERROR_CHECK(esp_efuse_mac_get_default(mac));
    char banner[128];
    int bn = snprintf(banner, sizeof(banner),
                      "PHANTOM_BRIDGE_V1," MACSTR ",rx_gpio=16,radar_baud=256000,console_baud=%d,read_only=1\n",
                      MAC2STR(mac), CONFIG_ESP_CONSOLE_UART_BAUDRATE);
    if (bn > 0) {
        emit_line(banner, (size_t)(bn < (int)sizeof(banner) ? bn : (int)sizeof(banner) - 1));
    }
    if (xTaskCreatePinnedToCore(radar_reader, "radar_read", 4096, NULL, 2, NULL, 1) != pdPASS) {
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
    }
}
