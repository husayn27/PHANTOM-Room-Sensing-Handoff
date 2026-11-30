/* Independent, bounded acquisition. No radar writes or radio changes.
 * ADXL345: 0x53, full resolution +/-2g, 25Hz ODR, read at nominal 10Hz.
 * TEMT6000: 3.3V supply, ADC1 CH6/GPIO34, raw 12-bit samples, no lux claim.
 * An ADC sample cannot establish that the analog sensor is connected.
 */
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include "driver/i2c_master.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "peripherals.h"
#include "telemetry.h"

static i2c_master_bus_handle_t bus;
static i2c_master_dev_handle_t accel;

static esp_err_t read_reg(uint8_t reg, uint8_t *data, size_t size)
{
    return i2c_master_transmit_receive(accel, &reg, 1, data, size, 20);
}

static esp_err_t configure_accel(void)
{
    esp_err_t err = i2c_master_probe(bus, 0x53, 20);
    if (err != ESP_OK) return err;
    uint8_t id = 0;
    err = read_reg(0x00, &id, 1);
    if (err != ESP_OK) return err;
    if (id != 0xe5) return ESP_ERR_INVALID_RESPONSE;
    const uint8_t setup[][2] = {
        {0x2d, 0x00}, /* standby */
        {0x31, 0x08}, /* full resolution, right justified, +/-2g */
        {0x2c, 0x08}, /* normal power, 25Hz */
        {0x2d, 0x08}, /* measurement */
    };
    for (size_t i = 0; i < sizeof(setup)/sizeof(setup[0]); ++i) {
        err = i2c_master_transmit(accel, setup[i], 2, 20);
        if (err != ESP_OK) return err;
        uint8_t actual = 0;
        err = read_reg(setup[i][0], &actual, 1);
        if (err != ESP_OK) return err;
        if (actual != setup[i][1]) return ESP_ERR_INVALID_RESPONSE;
    }
    vTaskDelay(pdMS_TO_TICKS(80));
    return ESP_OK;
}

static void peripheral_task(void *unused)
{
    (void)unused;
    i2c_master_bus_config_t bc = {
        .i2c_port = I2C_NUM_0, .sda_io_num = GPIO_NUM_21,
        .scl_io_num = GPIO_NUM_22, .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7, .flags.enable_internal_pullup = true,
    };
    esp_err_t bus_err = i2c_new_master_bus(&bc, &bus);
    if (bus_err == ESP_OK) {
        i2c_device_config_t dc = {
            .dev_addr_length = I2C_ADDR_BIT_LEN_7,
            .device_address = 0x53, .scl_speed_hz = 100000,
        };
        bus_err = i2c_master_bus_add_device(bus, &dc, &accel);
    }
    adc_oneshot_unit_handle_t adc = NULL;
    adc_oneshot_unit_init_cfg_t ac = {.unit_id = ADC_UNIT_1};
    esp_err_t adc_init_err = adc_oneshot_new_unit(&ac, &adc);
    if (adc_init_err == ESP_OK) {
        adc_oneshot_chan_cfg_t cc = {
            .atten = ADC_ATTEN_DB_12, .bitwidth = ADC_BITWIDTH_12,
        };
        adc_init_err = adc_oneshot_config_channel(adc, ADC_CHANNEL_6, &cc);
    }
    esp_err_t accel_err = bus_err == ESP_OK ? ESP_ERR_NOT_FOUND : bus_err;
    int64_t retry_at = 0;
    uint64_t seq = 0;
    for (;;) {
        int64_t now = esp_timer_get_time();
        if (bus_err == ESP_OK && accel_err != ESP_OK && now >= retry_at) {
            accel_err = configure_accel();
            retry_at = esp_timer_get_time() + 1000000;
        }
        int16_t axes[3] = {0};
        uint8_t bytes[6];
        /* Timestamp acquisition start, not an interrupt/data-ready timestamp. */
        int64_t sampled_us = esp_timer_get_time();
        if (accel_err == ESP_OK) {
            accel_err = read_reg(0x32, bytes, sizeof(bytes));
            if (accel_err == ESP_OK) {
                for (int i = 0; i < 3; ++i) {
                    axes[i] = (int16_t)((uint16_t)bytes[2*i] |
                                       ((uint16_t)bytes[2*i+1] << 8));
                }
            }
        }
        int raw = 0;
        esp_err_t adc_err = adc_init_err;
        if (adc_err == ESP_OK) adc_err = adc_oneshot_read(adc, ADC_CHANNEL_6, &raw);
        char line[192];
        int n = snprintf(line, sizeof(line),
                         "PHANTOM_AUX_V1,%" PRIu64 ",%" PRIi64 ",%d,%d,%d,%d,%d,%d\n",
                         seq++, sampled_us, (int)accel_err,
                         axes[0], axes[1], axes[2], (int)adc_err, raw);
        if (n > 0 && (size_t)n < sizeof(line)) {
            emit_line(line, (size_t)n);
        }
        int64_t elapsed = esp_timer_get_time() - now;
        int64_t remaining_ms = (100000 - elapsed) / 1000;
        vTaskDelay(remaining_ms > 0 ? pdMS_TO_TICKS(remaining_ms) + 1 : 1);
    }
}

void peripherals_start(void)
{
    if (xTaskCreatePinnedToCore(peripheral_task, "peripherals", 4096,
                              NULL, 1, NULL, 1) != pdPASS) {
        const char fault[] = "PHANTOM_AUX_FAULT,task_allocation\n";
        emit_line(fault, sizeof(fault) - 1);
    }
}
