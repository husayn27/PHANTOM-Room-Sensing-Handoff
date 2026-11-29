# PHANTOM System Architecture Specification

**Document Version:** 1.0  
**System Target:** PHANTOM Multi-Sensor Indoor Environmental Intelligence  
**Author:** Factory Droid Architecture Engineering  
**Scope:** End-to-end specification spanning physical sensor intake, ring buffering, multi-expert late decision fusion, edge web presentation, and industrial automation.

---

## 1. Architectural Philosophy & Principles

PHANTOM is designed according to five foundational engineering principles:

1. **Sampling Provenance Over Ingestion Timing:** Sensors generate physical measurements on independent local hardware timers. The system preserves original device timestamps (`device_us`, `host_frame_sequence`) and maps receipt times to monotonic host time (`host_ns`). A poll is never timestamped as a measurement.
2. **Strict Single-Reader Serial Isolation:** Hardware serial ports (`/dev/tty*`) are fragile resources subject to baud-rate collisions and UART FIFO corruption if opened concurrently. Only the collector daemon (`phantom_pair.py`) ever opens serial file descriptors. All downstream consumers (dashboards, analyzers, studio) tail immutable, append-only JSONL event journals.
3. **Torch-Free Deterministic Edge Compute:** The edge runtime operates 100% torch-free, leveraging scikit-learn Random Forest tree ensembles serialized with `joblib`. Decision latency is bounded below 5.0 milliseconds on ARM Cortex-A76 cores.
4. **Late Decision Fusion with Asymmetric Union:** Naive early feature concatenation suffers catastrophic failure when individual modalities drop out. PHANTOM isolates independent probability estimators per sensor modality and applies late decision synthesis: an any-radar occupancy union combined with multi-sensor consensus voting.
5. **Zero External Web Dependencies:** The web user interface (`phantom_app.html`) contains zero external CDN links, web fonts, or third-party JavaScript libraries. All charts, spatial maps, heatmaps, and telemetry graphs are rendered natively using pure HTML5, CSS Grid, and Canvas 2D.

---

## 2. Six-Layer Component Architecture

```
+-----------------------------------------------------------------------------------+
| LAYER 6: APPLICATION & USER INTERFACE (HTML5 / Vanilla JS / Canvas 2D / CSP)      |
|  - 1. Command Center      2. Spatial 2D Map       3. Sensor Telemetry             |
|  - 4. AI Explainability   5. History Logs         6. Environment & Calibration    |
|  - 7. Automation Machine  8. Research Benchmarks  Global Transport (0.5x-8x)      |
+-----------------------------------------------------------------------------------+
                                         ^ HTTP /api/state, /api/action, /api/explain
+-----------------------------------------------------------------------------------+
| LAYER 5: EXPLAINABILITY & TRANSPARENCY ENGINE                                     |
|  - 5-Step Fusion Audit Trace     - Random Forest Feature Importance Rankings     |
|  - Dual-Radar CNN Heatmaps (Opt) - Expected Calibration Error & Selective Policy  |
+-----------------------------------------------------------------------------------+
                                         ^ Structured Evidence Matrix
+-----------------------------------------------------------------------------------+
| LAYER 4: MULTI-EXPERT ADAPTIVE FUSION ENGINE (phantom_adaptive.py)                |
|  - Radar 1 RF Expert (p_R1)      - Radar 2 RF Expert (p_R2)                      |
|  - CSI Dynamic RF Expert (p_CSI) - Environmental Context Gating (IMU / Light)     |
|  - Late Fusion Synthesis: Any-Radar Union + Cross-Sensor Disagreement + Fallback   |
+-----------------------------------------------------------------------------------+
                                         ^ 4-Second Temporal Windows (200 ms Steps)
+-----------------------------------------------------------------------------------+
| LAYER 3: FEATURE EXTRACTION & QUALITY GATING                                      |
|  - Radar Waveforms: Mean, Std, Range, Absolute First Difference                   |
|  - Wi-Fi CSI: 8-Band Subcarrier Amplitudes, Correlation Motion Index (CMI)        |
|  - Freshness Gate: Min 15 Radar Frames, Min 8 CSI Packets                         |
+-----------------------------------------------------------------------------------+
                                         ^ Deque Ring Buffers (host_ns Indexed)
+-----------------------------------------------------------------------------------+
| LAYER 2: INTAKE & STREAM ADAPTERS (JournalTail / SimulatedLiveFeed)               |
|  - Single-Reader JSONL Tailing   - Monotonic Timestamp Alignment                  |
|  - Disconnection & Link Monitor  - Simulated-Live Intake Re-Streaming             |
+-----------------------------------------------------------------------------------+
                                         ^ UART /dev/phantom-tx & /dev/phantom-rx
+-----------------------------------------------------------------------------------+
| LAYER 1: PHYSICAL HARDWARE & TRANSDUCERS                                          |
|  - Hi-Link LD2410C TX (24 GHz)   - Hi-Link LD2410C RX (24 GHz)                    |
|  - ESP32-S3 Wi-Fi CSI Node       - ADXL345 Triaxial IMU & TEMT6000 Optical        |
+-----------------------------------------------------------------------------------+
```

---

## 3. Data Pipeline & Timing Model

### 3.1 Sampling Frequencies & Lookback
- **Radar 1 & 2:** Sampled at 10.0 Hz (100 ms period).
- **Wi-Fi CSI:** Sampled at 5.0 Hz (200 ms period).
- **Auxiliary IMU & Light:** Sampled at 10.0 Hz (100 ms period).
- **Inference Window:** $W = 4.0\text{ seconds}$ ($40$ radar frames, $20$ CSI packets).
- **Step Interval:** $S = 200\text{ ms}$ ($20$ steps per window).
- **Decision Tick:** Evaluated once per second ($1.0\text{ s}$) under nominal operation.

### 3.2 Data Freshness Gating
Before extracting feature matrices, the engine enforces strict data availability gates:
$$\text{Radar Valid} \iff N_{\text{frames}} \ge 15 \quad (\text{over } 4.0\text{ s})$$
$$\text{CSI Valid} \iff N_{\text{packets}} \ge 8 \quad (\text{over } 4.0\text{ s})$$
If a sensor stream fails its freshness gate, its corresponding expert model outputs `UNAVAILABLE` and is omitted from the voting pool.

---

## 4. Late Decision Fusion Mathematical Formulation

Let the independent expert models output probability distributions over the activity classes $\mathcal{C} = \{\text{EMPTY}, \text{STATIONARY}, \text{WALKING}\}$:
$$\mathbf{p}_{\text{R1}} = [p_{\text{R1}}^0, p_{\text{R1}}^1, p_{\text{R1}}^2], \quad \mathbf{p}_{\text{R2}} = [p_{\text{R2}}^0, p_{\text{R2}}^1, p_{\text{R2}}^2], \quad \mathbf{p}_{\text{CSI}} = [p_{\text{CSI}}^0, p_{\text{CSI}}^1, p_{\text{CSI}}^2]$$
where index $0 = \text{EMPTY}$, $1 = \text{STATIONARY}$, and $2 = \text{WALKING}$.

### 4.1 Any-Radar Occupancy Union
Because mmWave radars have bounded directional field-of-view cones ($120^\circ$ azimuth), an occupant located in one radar's blindspot must not be classified as vacant. The fused occupancy probability $\hat{P}_{\text{occ}}$ is defined as:
$$\hat{P}_{\text{occ}} = \max\left(1 - p_{\text{R1}}^0,\; 1 - p_{\text{R2}}^0\right)$$
If neither radar is available, the system falls back to the Wi-Fi CSI expert:
$$\hat{P}_{\text{occ}} = 1 - p_{\text{CSI}}^0$$

### 4.2 Multi-Sensor Activity Consensus
When occupancy is established ($\hat{P}_{\text{occ}} \ge 0.50$), activity classification (STATIONARY vs WALKING) is determined by weighting radar and CSI evidence:
$$V_{\text{walk}} = \sum_{s \in \{\text{R1}, \text{R2}\}} \mathbb{I}(s \text{ available}) \cdot p_s^2 + w_{\text{csi}} \cdot p_{\text{CSI}}^2$$
$$V_{\text{stat}} = \sum_{s \in \{\text{R1}, \text{R2}\}} \mathbb{I}(s \text{ available}) \cdot p_s^1 + w_{\text{csi}} \cdot p_{\text{CSI}}^1$$
where $w_{\text{csi}} = 0.50$ when radars are active, and dynamically scales to $1.00$ when both radars are missing.

### 4.3 Structural UNKNOWN Rule
$$\text{Decision} = \text{UNKNOWN} \iff \text{R1 is Unavailable} \land \text{R2 is Unavailable} \land \text{CSI is Unavailable}$$

---

## 5. Industrial Building Automation State Machine

The automation controller implements commercial-grade hysteresis to prevent rapid cycling of HVAC compressors and lighting contactors:

```
                  P_occ >= 0.50
    +----------------------------------------+
    |                                        |
    v                                        |
[OCCUPIED] ---- P_occ < 0.50 ----> [STANDBY COUNTDOWN] ---- Timer Expiry ----> [UNOCCUPIED SETBACK]
  - HVAC: Comfort Mode (72 F)       - Retains Comfort Mode                       - HVAC: Eco Mode (78 F / 62 F)
  - Lighting: Active (100%)         - Counts down 15 min setback                 - Lighting: Off (0%)
  - Power: Full Baseload            - Prevents false shutoffs                    - Energy Savings: Peak
```

- **Transient Protection:** A momentary false vacate (e.g., occupant temporarily blocked by furniture) merely triggers the standby countdown without deactivating HVAC or lighting.
- **Immediate Re-Engagement:** Any confirmed occupancy detection ($P_{\text{occ}} \ge 0.50$) instantly resets the standby timer and returns the room to `OCCUPIED`.

---

## 6. Security & Sandboxing Architecture

1. **Content Security Policy (CSP):**
   - Served with strict CSP headers containing unique per-session cryptographic nonces:
     `Content-Security-Policy: default-src 'self'; script-src 'self' 'nonce-...'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'`
2. **API Authentication:**
   - State-modifying endpoints (`/api/action`, `/api/failure_experiment`, `/api/uncertainty_report`) require the `X-Studio-Token` header.
3. **Systemd Isolation on Edge Device:**
   - `ProtectSystem=strict`
   - `PrivateDevices=yes`
   - `NoNewPrivileges=yes`
   - Zero root privilege execution.
