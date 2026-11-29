# Second-board peripheral wiring

Board: CSI receiver, factory MAC `e0:8c:fe:e6:79:d0`. Do not modify the first board.
Wait for application-flash verification before unplugging. Disconnect the second
board's USB before wiring. No external power supply.

## Shared breadboard power

- ESP32 `3V3` to one breadboard power rail.
- ESP32 `GND` to a separate ground rail.
- Use the same uninterrupted section of each rail; some rails split midway.
- Never connect these rails to VIN/5V, or join 3V3 to GND.
- Preserve the radar's existing VIN/5V, GND and GPIO16 connections.

| Module pin | Connection |
| --- | --- |
| ADXL345 VIN | 3V3 rail |
| ADXL345 GND | GND rail |
| ADXL345 SDA | ESP32 GPIO21 / D21 |
| ADXL345 SCL | ESP32 GPIO22 / D22 |
| TEMT6000 VCC (V) | 3V3 rail |
| TEMT6000 GND (G) | GND rail |
| TEMT6000 OUT (S) | ESP32 GPIO34 / D34 |

ADXL345 `3Vo` is an output, not the VIN pin. Leave it and the interrupt,
SDO and CS pins unused. Each module header pin must occupy a separate
electrical breadboard row, not a single connected strip.

## Identification and source basis

- `peripheral-identification/IMG_7978.jpg`: Adafruit-logo ADXL345 breakout,
  VIN/3Vo/GND/SCL/SDA/INT labels and STEMMA QT connectors.
- `IMG_7982.jpg`: reverse explicitly labels ADXL345 and I2C address 0x53.
- `IMG_7981.jpg`: CJMCU TEMT6000 reverse, OUT/GND/VCC labels.
- `IMG_7980.jpg`: light-sensor component side, S/G/V labels.
- Adafruit wiring documentation: VIN sets I2C logic level, use 3.3V with a
  3.3V controller: https://learn.adafruit.com/adxl345-digital-accelerometer/assembly-and-wiring
- ADXL345 register/nominal scale reference:
  https://www.analog.com/media/en/technical-documentation/data-sheets/adxl345.pdf
- Espressif GPIO documentation identifies ADC2/Wi-Fi sharing and input-only
  GPIO34: https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/peripherals/gpio.html

Photographs identify the boards, not electrical continuity or functioning.
Accelerometer firmware checks device ID 0xE5 and reads back its configuration.
An ADC cannot identify the TEMT6000 or prove it is connected; cover/uncover
response and operator-confirmed wiring are required.

## Telemetry and limitations

`PHANTOM_AUX_V1,sequence,acquisition_start_us,accel_error,x,y,z,adc_error,adc_raw`

At nominal 10 Hz, each line carries independent accelerometer and ADC errors.
ADXL345 uses full-resolution +/-2g mode, 25 Hz output rate, and nominal
0.0039 g/count conversion. Acceleration includes gravity; no physical calibration
or vibration-analysis suitability is claimed. TEMT6000 output is raw ADC1,
12 bits, attenuation setting 12 dB; no calibrated voltage or lux conversion.
GPIO34 can float if unplugged. ADC success alone is not a sensor health proof.

Enable host parsing only after wiring confirmation with `--peripherals-wired`.
This commissioning profile remains separate from the fixed six-stream training
schema. Occupancy prediction remains UNKNOWN.
