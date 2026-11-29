# PHANTOM: hardware integration and first-day protocol

Prepared 2026-11-19. This is a prospective operating procedure, not evidence that
hardware was connected or that physical classification works.

## What to connect, without changing firmware

Use the existing four ESP32s as **one CSI transmitter and three CSI receivers**.
Use **three separate USB-to-UART adapters** for the three HLK-LD2450 sensors.
This gives six receive streams on one host without adding radar code to the ESP32
firmware. Three suitable UART adapters, adequate power, and a suitable USB hub are
integration requirements; their availability has not been established.

| Device | Host data connection | Settings / identity |
|---|---|---|
| ESP32 TX | No acquisition port opened by this software | Existing TX, channel 11, nominal 5 CSI packets/s |
| ESP32 RX1 | Its verified USB serial port | 115200, 8N1; yellow sticker `e0:8c:fe:e6:79:d0` |
| ESP32 RX2, RX3 | Their separately verified USB serial ports | 115200, 8N1; actual RX MACs still need commissioning |
| LD2450 #1, #2, #3 | One independent USB-UART each | Documented default 256000, 8N1; explicit physical port map |

Known TX factory MAC: `30:76:f5:94:40:f8`.
CSI source MAC `1a:00:00:00:00:00` is **not** any receiver identity.
Never assume the old `/dev/cu.usbserial-0001` still identifies RX1.

For each LD2450, verify board silkscreen and its actual module/carrier manual:

- Module supply is **5 V**, with manufacturer-specified supply capability greater
  than 200 mA per module. Account for all modules and adapters; do not guess the
  capacity of an ESP32 board's regulator or USB hub.
- Module UART output level is **3.3 V**. Use a compatible 3.3 V logic UART receiver.
  A supply-voltage selector is not necessarily a UART logic-voltage selector.
  Do not connect a 5 V logic transmitter to a module input without verified compatibility.
- LD2450 **TX → USB-UART RX**, common ground; provide the approved 5 V supply.
  Leave host TX / LD2450 RX and adapter DTR/RTS unconnected for this passive setup.
  Connect by verified signal names, not an assumed connector pin orientation.
- Do not route LD2450 signals through ESP32 pins without a separately approved
  firmware and electrical integration change.

Host software sends **no radar commands**, changes no baud/mode/regions/Bluetooth
setting, and does not query or update firmware. The four ESP32 firmware images
also remain unchanged. If a module has a nondefault baud or protocol revision,
startup can fail; there is no auto-probe/configuration fallback.

## Protocol basis and supported report

Sources consulted through indexed documentation:

1. Hi-Link **HLK-LD2450 Instruction Manual**, serial reporting section and worked
   example, available at
   <https://www.manualslib.com/manual/3439736/Hi-Link-Hlk-Ld2450.html>.
2. Hi-Link **HLK-LD2450 Serial Communication Protocol**, reporting section,
   indexed as the manufacturer document mirrored by make.net.za.
3. ESPHome LD2450 integration:
   <https://esphome.io/components/sensor/ld2450/> and decoder source documentation
   <https://esphome.io/api/ld2450_8cpp_source>.

The indexed manufacturer example explicitly converts X to −782 mm, Y to +1713 mm,
speed to −16 cm/s, and resolution to 320 mm. Tests use that **document example**,
not a fabricated claim of a captured hardware frame.

Supported periodic report:

| Bytes | Meaning |
|---|---|
| 0–3 | `AA FF 03 00` |
| 4–11 | Target slot 1 |
| 12–19 | Target slot 2 |
| 20–27 | Target slot 3 |
| 28–29 | `55 CC` |

Each 8-byte target block contains four little-endian 16-bit fields: X in mm, Y in
mm, speed in cm/s, distance resolution in mm. For X/Y/speed, bit 15 set denotes a
positive lower-15-bit magnitude; bit 15 clear denotes a negative magnitude.
This is **not two's complement**. Resolution is unsigned. All-zero blocks denote
absent targets. Slot numbers are not persistent human identities.

The report is 30 bytes and nominally 10 reports/s. This periodic format has no
CRC/checksum field, sequence number, unique module identity, or device timestamp.
The parser validates framing, buffers fragments, resynchronizes, counts discarded
bytes/bad tails, and retains raw data. It cannot detect every payload bit error.

The canonical summaries are:

- `presence`: at least one reported target, **not verified human presence**;
- `motion`: maximum absolute reported target speed, converted to **m/s**;
- `distance_m`: nearest reported target's Euclidean X/Y distance;
- all three reported target slots, their original fields, and raw frame bytes
  remain available for subsequent research.

The LD2450 is a target-tracking radar. Stationary people can be missed. Targets can
include nonhuman motion. Three radar modules can report the same person, so **do
not add their target counts**. No physical occupancy count is inferred here.
ESPHome documents a firmware requirement for its integration; that is not proof
of the firmware on these modules or authorization to update them.

## Passive acquisition behavior

`phantom_hardware.py` creates six exclusive pyserial readers only after the CLI
has validated configuration and received `--allow-hardware-open`.
Ports are created closed, DTR/RTS are set inactive before opening, flow control is
disabled, reads are bounded, and there are no writes or automatic reconnections.
This avoids intentional reset pulses; electrical behavior of an actual USB bridge
still needs verification during commissioning.

CSI identity can use either:

1. `boot-banner`, the default: require the configured RX's own `wifi:mode : sta`
   identity before admitting CSI; or
2. `operator-port-map`: explicit previously verified MAC-to-port evidence supplied
   by the operator. This is operator attestation, not a sensor-reported identity.

The exact CSV header is frozen in the configuration template from the existing
collector format. A received header mismatch aborts. If the running firmware does
not repeat its boot banner, default boot-gated startup times out; it does not reset
the board. Use the operator map only with actual independent evidence, never the
TX MAC. Counter resets abort the run; documented 32-bit timestamp wraps unwrap.

LD2450 identity always comes from the physical port map, since periodic frames
have no identity field. A valid radar header alone cannot distinguish three units.

Every run uses a declared common monotonic host clock domain. Record a unique
host/boot/run identifier in configuration. Receipt time is not sensor measurement
time. Device/host clock slope and residual can be monitored for CSI; **LD2450
device-clock drift and exact dropped-frame counts are unobservable** with this format.
Radar arrival coverage is a host estimate, clearly labeled as such.

Current acquisition checks use a 5-second coverage window, ≥75% expected arrivals,
≤1-second freshness, and CSI clock slope/residual warnings that become invalid
above 5000 ppm / 150 ms. These are conservative software cutoffs, **not measured
hardware tolerances or physical synchronization certification**. Transport aborts
after 10 seconds without initial accepted identity/data or 2 seconds of subsequent
staleness. Guided capture checks can abort earlier.

Initial template timing uncertainty is conservatively 1 second and unverified.
That permits raw commissioning but fails the fusion aligner's tighter tolerance.
Measure latency/jitter and document uncertainty before making a **new** configuration
for fusion-ready labeled collection. Never rewrite an old recording's configuration
to make it pass quality checks.

## Exact commands

These commands do not need hardware until the explicitly marked LIVE command.
Use the ML Python environment already installed for the application.
Every output path must be new.

### 1. Offline rehearsal

```sh
cd /Users/shivam/esp/phantom-hardware
python3 phantom_capture.py protocol \
  /Users/shivam/esp/phantom-hardware/rehearsal-plan.json \
  --session SIM-D1-S01 --room ROOM01 --participants P01 P02 \
  --cohort SOFTWARE-FIXTURE-NOT-HARDWARE

python3 phantom_capture.py serve \
  /Users/shivam/esp/phantom-hardware/rehearsal-six-stream \
  --simulate \
  --protocol /Users/shivam/esp/phantom-hardware/rehearsal-plan.json \
  --port 8772
```

Open `http://127.0.0.1:8772`. After all six **simulated** health cards are READY,
use **Schedule next protocol trial**. Observe PREPARING → RECORDING → COMPLETE.
Explicitly approve each completed EMPTY reference under a **new profile name**,
then schedule the next trial. There is no unattended label transition.
Cancel preserves an incomplete attempt; retry uses an `-A02`-style new directory.
Ctrl-C stops and seals the run-level raw-file inventory, not any incomplete trial.

### 2. Prepare real configuration and first-day plan

```sh
python3 phantom_capture.py template \
  /Users/shivam/esp/phantom-hardware/six-stream-config.json

python3 phantom_capture.py protocol \
  /Users/shivam/esp/phantom-hardware/day1-plan.json \
  --session D1-S01 --room ROOM01 --participants P01 P02 \
  --operator OP01 --cohort fixed-scale-shift0 --duration 34 --prep 15
```

Fill the configuration with verified port paths, RX MACs, unique radar labels,
actual mapping evidence, and a unique clock domain. `mapping_approved` must reflect
real operator verification. `REPLACE` placeholders deliberately block startup.
For future port enumeration without opening devices:

```sh
python3 -m serial.tools.list_ports -v
python3 phantom_capture.py preflight \
  /Users/shivam/esp/phantom-hardware/six-stream-config.json
```

Preflight opens **zero** ports. It checks the configuration, not the actual hardware
or electrical mapping. A passing preflight is not permission to connect or start.

### 3. LIVE, only after physical reconnection/startup approval

```sh
python3 phantom_capture.py serve \
  /Users/shivam/esp/phantom-hardware/day1-six-stream-run01 \
  --config /Users/shivam/esp/phantom-hardware/six-stream-config.json \
  --protocol /Users/shivam/esp/phantom-hardware/day1-plan.json \
  --allow-hardware-open --port 8772
```

Open `http://127.0.0.1:8772`; wait for all six acquisition health cards, inspect
warnings, then follow the schedule. No model is deployed, and LIVE predictions
remain UNKNOWN until a separately approved real-model integration exists.

The TX is not opened. Port 8766 remains reserved for the older single-RX collector;
do not run two collectors against the same RX. Port 8770 was previously occupied
by macOS `sharingd`, so the new guided application defaults to 8772.

## First-day sequence

### Before labeled trials

1. Obtain physical reconnection/startup approval. Inventory board/module revisions,
   firmware evidence, safe supplies, UART logic levels, cables and actual port mapping.
2. Preserve approved fixed-scale CSI firmware (`manu_scale=true`, `shift=0`), channel
   11 and nominal 5 Hz transmitter. Do not flash, factory-reset or change radar modes.
   RX1 rollback evidence remains in
   `firmware-experiments/rx-fixed-scale-v1/manifest.json`.
3. Measure and photograph/sketch room geometry: TX/RX/radar locations and heights,
   orientations, participants, walking area, furniture, doors/HVAC, cable/hub layout.
   Use anonymized stable participant IDs, not interchangeable aliases.
4. Perform a new raw commissioning run with no accuracy claim. Verify each physical
   stream one at a time against the map. Confirm LD2450 frames/units/default baud
   against the module's actual revision and a documented simple motion check.
5. Collect at least 60 seconds of all-stream telemetry and inspect rates, clock
   slope/residual, staleness, malformed reports, raw bytes, and sensor identities.
   A hardware loopback/synchronization experiment and long-run load test are still
   required to establish timing uncertainty; the software fixture does not do that.
6. A controlled unplug test requires approval. Confirm immediate invalid health,
   UNKNOWN, preserved incomplete recording, and no automatic restart. Restart into
   a new run/config clock domain with fresh calibration.
7. If timing/identity/firmware cannot be established, stop before fusion-ready
   training data. Preserve the diagnostic raw run; do not loosen limits silently.

### The generated 18-trial development schedule

Three blocks, each with:

1. **34-second EMPTY reference**, 15-second preparation. Everyone leaves the
   monitored area. Approve it explicitly with a new profile version.
2. Four seeded-randomized 34-second captures, each preceded by 15 seconds of prep:
   EMPTY control, one-person STANDING, one-person WALKING, and TWO_PEOPLE.
3. One 34-second MOVING_FURNITURE capture, human mover explicitly labeled.
   Furniture is last because it may change geometry. It invalidates the active
   reference on completion or cancellation. Restore the documented layout if safe,
   then collect/approve a fresh reference for the next block.

Each non-reference trial has two-second boundary guards, leaving a nominal
30-second labeled interior. The GUI records explicit nanosecond capture bounds in
the hash-chained journal; delayed polling cannot silently extend the label.
Preparation and rejected/out-of-bound data do not become labeled training samples.

Standing scenarios: toward RX, side-on, then off-link. Walking: cross-link, along-link,
then off-link. Two-person scenarios: BOTH_STANDING, ONE_WALKING, BOTH_WALKING.
Use known safe paths and separately documented geometry, not assumed directions.
Swap participants/roles in future independent sessions; do not invent new sessions
by renaming adjacent windows or recordings.

Furniture scenarios use only approved lightweight objects (chair/box). A person
pushing furniture is **count=1**, not EMPTY. A true nonhuman motion control would
require a separately safe setup, count=0, no participant in the monitored area,
and its own explicit scenario; the generated protocol does not pretend to supply it.

The 18 timed trials occupy nominally 14.7 minutes, excluding approvals, transitions,
setup, reference review and retries. Allow substantially more time. This is a
commissioning/development pilot with only three trials per activity, not a performance
validation dataset. The original fixed-scale S01/R001 and S04/S05/S06 remain untouched.

### End of day

1. Stop with Ctrl-C. Verify run/capture manifests; keep every incomplete attempt.
2. Inspect each completed recording with `phantom_recording.py inspect`.
3. Review ground truth while observations are fresh. Do not relabel based solely
   on a model's disagreement, remove anomalous EMPTY captures, or call prep “EMPTY”.
4. Archive raw `.bin` files, canonical journals with raw-frame hex, protocol,
   metadata, reference profiles, run events and manifests together.
5. Record unresolved identity, power, timing, interference and stationary-target
   behavior. No hardware cause or accuracy conclusion follows from health alone.

## Subsequent ML commands

Completed guided captures bind the explicitly approved profile hash used for that
trial. The index builder prefers that binding; a JSON room-profile mapping is a
fallback for older unbound recordings. A later reference cannot be substituted for
an earlier capture.

Example `room-profiles.json`:

```json
{"ROOM01": "/absolute/run/ROOM01-ref-v1-profile.json"}
```

For fully bound guided captures, use `{}` as the mapping. Keep acquisition roots
separate from unrelated old datasets. The builder refuses incomplete recordings
by default. After review, `--exclude-incomplete` records their paths and hashes in
the index's exclusion audit without moving/deleting/repairing them. A corrupt
supposedly complete recording still fails.

```sh
python3 phantom_research.py index /absolute/approved-acquisition-root \
  /absolute/room-profiles.json /absolute/new-index.json
python3 phantom_research.py plan /absolute/new-index.json /absolute/new-split.json
python3 phantom_research.py freeze /absolute/new-index.json /absolute/new-split.json \
  /absolute/new-freeze.json --trees 100 --epochs 20
python3 phantom_research.py run /absolute/new-index.json /absolute/new-split.json \
  /absolute/new-freeze.json /absolute/new-research-output \
  --trees 100 --epochs 20 --allow-test-exposure
```

Default grouping is joint session/participant/room separation, including every
participant in multi-person recordings. It needs at least four disconnected
grouping components and at least two fit sessions; one-room first-day data will
correctly fail. Separate fit, validation, calibration and test sets are mandatory.

An explicitly scoped **within-room/person session pilot** is possible after enough
independent sessions:

```sh
python3 phantom_research.py plan /absolute/new-index.json /absolute/session-pilot-split.json \
  --group-by session
```

Use `--group-by session participant` or `--group-by session room` for the corresponding
single-axis generalization study. Session separation is never optional. Reports
declare which overlap is permitted; a session-only result is not cross-room/person
evidence. Protocol/config/data/label/source hashes and budget freeze before exposure;
reusing the same freeze's exposure marker is refused.

All five prespecified families (early-fusion RF, 1D CNN, CSI-only RF, radar-only RF,
and six-model late-fusion RF) are reported. No model is selected or promoted on test
scores. UNKNOWN, per-class recall, confusion, recording aggregation, and scoped CPU
latency are retained. No frame/target count is equated to human count.

For **simulation-only** dashboard integration with a trusted new research checkpoint:

```sh
python3 phantom_capture.py serve /absolute/new-simulation-with-research-model \
  --simulate --research-checkpoint /absolute/new-research-output/late_rf --port 8772
```

Collect/approve a new simulated reference with matching cohort/config before scores
appear. Standalone per-sensor late-fusion scores are shown as uncalibrated component
predictions, **not causal explanations**. CSI-only/early-fusion/CNN models do not
invent per-sensor contribution percentages. Loading a research checkpoint into LIVE
acquisition is deliberately refused. Real-model promotion/deployment requires
separate explicit approval and physical validation.
