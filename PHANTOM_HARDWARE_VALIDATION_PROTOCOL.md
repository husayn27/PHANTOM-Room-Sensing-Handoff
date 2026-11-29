# PHANTOM Hardware Validation & Re-Connection Protocol

**Document Version:** 1.0  
**Target Hardware:** 2× Hi-Link LD2410C 24 GHz mmWave Radars, ESP32-S3 Wi-Fi CSI Nodes, Analog Devices ADXL345 Triaxial Accelerometer, Vishay TEMT6000 Ambient Light Sensor  
**Host Platforms:** Raspberry Pi 5 / Linux Edge Gateway / macOS Development Host  
**Objective:** Complete hardware verification, pinout checklist, udev port binding, and commissioning protocol for transitioning from simulated replay to live physical sensor streams.

---

## 1. Physical Hardware & Pinout Verification

Before connecting USB cables to the host, verify all jumper wire pinouts against the following reference schematics.

### 1.1 Radar 1 (TX Board - Primary Room Diagonal)
The TX board houses a dedicated Hi-Link LD2410C radar operating in high-speed UART mode.
- **VCC (Pin 1):** Connect to regulated $+5\text{V}$ power rail (minimum 250 mA current capability).
- **GND (Pin 2):** Connect to common ground plane.
- **TX (Pin 3):** Connect to USB-UART Bridge RXD pin (FTDI / CH340).
- **RX (Pin 4):** Connect to USB-UART Bridge TXD pin.
- **Baud Rate:** 256,000 baud, 8-N-1 (configured in firmware).

### 1.2 Radar 2 + CSI + Auxiliaries (RX Board - Offset Wall Mount)
The RX board integrates the secondary LD2410C radar, the ESP32-S3 CSI receiver node, and the auxiliary environmental sensors (ADXL345 and TEMT6000).

```
                      +-----------------------------+
                      |   ESP32-S3 DevKitC-1 Node   |
                      |                             |
                      | 3V3  GND  IO4  IO5  IO6  IO7|
                      +--+----+----+----+----+----+--+
                         |    |    |    |    |    |
       +-----------------+    |    |    |    |    |
       |                      |    |    |    |    |
+------+--------+             |    |    |    |    |
| ADXL345       |             |    |    |    |    |
| VDD --------->+ (3.3V)      |    |    |    |    |
| GND --------->+ (GND)       |    |    |    |    |
| SDA --------->+-------------+----+ (IO4 - I2C SDA)
| SCL --------->+-------------+----+-----+ (IO5 - I2C SCL)
+---------------+             |    |     |
                              |    |     |
+---------------+             |    |     |
| TEMT6000      |             |    |     |
| VCC --------->+ (3.3V)      |    |     |
| GND --------->+ (GND)       |    |     |
| OUT --------->+-------------+----+-----+--+ (IO6 - ADC1 CH5)
+---------------+             |    |     |  |
                              |    |     |  |
+---------------+             |    |     |  |
| LD2410C (RX)  |             |    |     |  |
| VCC --------->+ (+5V)       |    |     |  |
| GND --------->+ (GND)       |    |     |  |
| TXD --------->+-------------+----+-----+--+----+ (IO7 - UART1 RX)
+---------------+
```

- **ADXL345 I2C Address:** Verify `0x53` (ALT ADDRESS pin tied to GND).
- **TEMT6000 Output:** Connect collector to ADC pin with 10 kΩ pulldown resistor.

---

## 2. Host Port Identification & Udev Binding

To ensure that the TX board and RX board never swap device paths across reboots, assign persistent udev symlinks based on unique USB serial silicon IDs.

### Step 2.1: Discover Connected Serial Ports
On the host (Raspberry Pi 5):
```bash
.venv/bin/python phantom_pi.py ports
```
Expected output:
```text
Available serial devices:
  /dev/ttyUSB0: FTDI FT232R (Serial: A10LXYZ1) -> TX Board
  /dev/ttyUSB1: Silicon Labs CP2102 (Serial: 0001) -> RX Board
```

### Step 2.2: Generate Persistent Udev Rules
Create `/etc/udev/rules.d/99-phantom-serial.rules`:
```udev
# Transmitter Board (Radar 1)
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", ATTRS{serial}=="A10LXYZ1", SYMLINK+="phantom-tx", MODE="0660", GROUP="dialout"

# Receiver Board (Radar 2, CSI, ADXL345, TEMT6000)
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", ATTRS{serial}=="0001", SYMLINK+="phantom-rx", MODE="0660", GROUP="dialout"
```

Reload and apply:
```bash
sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=tty
ls -l /dev/phantom-tx /dev/phantom-rx
```

---

## 3. Physical Commissioning Verification Protocol

Execute the automated commissioning test to verify packet rates, frame framing, and electrical signal integrity before starting the production services.

### Step 3.1: Run Commissioning Suite
```bash
python3 phantom_commission.py --tx-port /dev/phantom-tx --rx-port /dev/phantom-rx --duration 30
```

### Step 3.2: Formal Acceptance Criteria Gate

| Telemetry Stream | Nominal Sampling Rate | Minimum Acceptable Rate | Packet Framing Integrity | Noise / Baseline Threshold |
| :--- | :---: | :---: | :---: | :--- |
| **Radar 1 (TX)** | 10.0 Hz | $\ge 9.5\text{ Hz}$ | Zero framing drops (0 CRC errors) | Idle energy $\le 5$ in empty room |
| **Radar 2 (RX)** | 10.0 Hz | $\ge 9.5\text{ Hz}$ | Zero framing drops (0 CRC errors) | Idle energy $\le 5$ in empty room |
| **Wi-Fi CSI** | 5.0 Hz | $\ge 4.5\text{ Hz}$ | Zero truncated packet headers | Mean amplitude std $\le 0.8$ |
| **ADXL345 IMU** | 10.0 Hz | $\ge 9.5\text{ Hz}$ | Valid I2C checksums | Vibration std $\le 0.08\text{ m/s}^2$ |
| **TEMT6000 Light** | 10.0 Hz | $\ge 9.5\text{ Hz}$ | ADC in range $[10, 4000]$ counts | Stable within $\pm 5$ counts |

If any stream fails to meet the rate threshold, inspect USB hub power delivery (radar chirps draw peak current spikes up to 350 mA).

---

## 4. Single-Reader Service Transition

Once the commissioning gate passes, activate the production services:

```bash
# 1. Confirm operator wiring flag in environment
sudo sed -i 's/^PHANTOM_PERIPHERALS_WIRED=.*/PHANTOM_PERIPHERALS_WIRED=1/' /etc/phantom/phantom.env

# 2. Start collector daemon (exclusive serial manager)
sudo systemctl restart phantom-collector

# 3. Verify collector status and active journal generation
systemctl status phantom-collector
curl -s http://127.0.0.1:8772/ | jq .status

# 4. Start Unified PHANTOM Studio
sudo systemctl restart phantom-studio
```

The studio will automatically detect the active hardware journals at `/var/lib/phantom/current`, transition from `REPLAY` to **`LIVE (HARDWARE)`**, and render live physical sensor waveforms.
