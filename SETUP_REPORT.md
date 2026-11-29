# Actual hardware setup result

Both original ESP32 boards were identified, backed up and flashed following explicit user approval. ESP-IDF builds and flash verification succeeded. Recovery images are private in `backups/`; transmitter backup used 16 individually checksum-verified sections after a full read failed its digest check. Receiver backup passed its full-read digest check. See SETUP.json and backups/SHA256SUMS.

- TX: `/dev/cu.usbserial-0001`, factory MAC ending 40:f8.
- RX1: `/dev/cu.usbserial-4`, factory MAC ending 79:d0.
- Direct ESP-NOW sensing traffic, channel 11 / HT20; no building Wi-Fi association/password.
- Initial quality pilot: 68 valid CSI packets, 0 malformed rows, observed host rate 4.701 packets/sec.
- Device interval median 0.201000 seconds; maximum 0.402321 seconds. Four upstream counter increments missing; not a lossless stream.
- All payload lengths 256 bytes; all packets flag first four bytes invalid. Do not interpret those bytes or guards/DC as usable carriers. Source filters the intended TX address.
- Recording label is unknown; no activity classification, model accuracy, radar sensing or room-calibration performance was measured.

Next: label physical boards and fix placement, validate original ESP32 training-field/subcarrier layout and build a separate format adapter. Improve packet cadence/logging reliability before collecting separately labeled empty calibration and independent empty/stationary/walking evaluation recordings. Do not apply the old S3/Intel models blindly.

Reproduction and firmware details: README.md. Both original project repositories remain unchanged.
