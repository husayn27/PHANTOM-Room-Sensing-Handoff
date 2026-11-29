# PHANTOM Studio · Unified Environmental Intelligence Application

**Application Status: COMPLETE & OPERATIONAL**  
**Local Port: http://127.0.0.1:8776**  
**Architecture: Additive Single-Page Studio Application built on Phase 8, 9, and 10 Pipelines**

---

## Executive Summary

PHANTOM Studio provides an offline-capable, production-grade interface that unifies multi-sensor environmental intelligence across dual LD2410C mmWave radars and ESP32-S3 Wi-Fi Channel State Information (CSI). 

Operating with **zero physical hardware required**, the application executes a high-fidelity recorded data replay engine through the complete Phase 8 adaptive fusion, Phase 9 supervisor / state-machine tracker, and Phase 10 spatial stabilization pipelines. All 13 verified trials from the Phase 7 acquisition set (`P7-S01`) are selectable across all 5 experimental categories (`EMPTY`, `STATIONARY`, `WALKING`, `ENTRY_EXIT`, and `ENVIRONMENT`).

The dashboard is organized into **8 dedicated production views**, accompanied by deep model explainability (actual Random Forest feature importances and PyTorch 1D CNN activations), an interactive cross-sensor fault and tamper simulation console, and modular interfaces for future hardware expansion (thermal arrays, 3-target mmWave tracking, and Time-of-Flight depth arrays).

---

## Architecture & Implementation Overview

### 1. Unified Server & Replay Transport (`phantom_app.py`)
- **Pipeline Integration**: Inherits the complete `phantom_live9.Live9` tracker, anomaly supervisor, calibration engine, and Phase 10 spatial stabilization without altering underlying baseline models or checkpoint files.
- **Dedicated Replay Transport**: Exposes full playback control via `/api/seek`, `/api/restart`, `/api/speed`, and `/api/category_trials`. Supports non-blocking scrubbing, paused inspection, timeline seeking, and speed multipliers (0.5×, 1.0×, 2.0×, 4.0×, 8.0×).
- **State Normalization & Actions**: Handles room boundary updates, calibration workflows, simulation clearing, analytics resets, and multi-sensor failure injection under unified endpoints.
- **Port Root-Cause Resolution**: Diagnosed and resolved the previous `localhost:8775` "Not found" error (caused by strict path comparison `self.path == "/"`) by implementing prefix and query-string normalization (`urlparse(self.path).path`).

### 2. Deep Explainability Backend (`/api/explain`)
- **Random Forest Feature Importances**: Loads actual Phase 8 trained estimators (`radar1_rf`, `radar2_rf`, `csi_rf`) and extracts relative feature importances mapped to human-readable physical features (e.g., `radar2_moving_energy`, `radar1_stationary_energy`, `csi_subcarrier_mean_power`, `csi_variance`).
- **Dual-Radar 1D CNN Inference**: Runs the Phase 7 PyTorch 1D CNN baseline (`CsiRadar1DCNN`) on the active sensor window, extracting:
  - First-layer 1D convolution filter L2 norms ($16 \times 3$ kernel weights).
  - Global max-pooled latent activation representation (16 dimensions).
  - Softmax class probabilities (`VACANT`, `STATIONARY`, `WALKING`, `ENTERING`, `EXITING`).
- **Step-by-Step Fusion Trace**: Generates a 5-step explainable audit trail detailing:
  1. *Data Sufficiency*: Sample rate and packet integrity checks.
  2. *Environmental Context*: Darkness, doorway activity, and tamper alerts.
  3. *Independent Expert Predictions*: Confidence scores per sensor modality.
  4. *Cross-Sensor Disagreement Analysis*: Inter-expert divergence metrics.
  5. *Fusion Synthesis*: Weighted Bayesian and rule-governed state output.

### 3. Modular Sensor Adapters (`phantom_modular_adapters.py`)
Provides concrete hardware abstraction layers and realistic simulated generators for cross-environment expansion:
- **`ThermalSensorAdapter` & `SimulatedThermalAdapter`**: Low-resolution 8×8 thermopile array (AMG8833/MLX90640) modeling human heat flux signatures ($28^\circ\text{C}-38^\circ\text{C}$ Gaussian blobs) and ambient temperature drift compensation.
- **`MultiTargetRadarAdapter` & `SimulatedMultiTargetRadarAdapter`**: HLK-LD2450 format tracking up to 3 simultaneous occupants with Cartesian room coordinate translation, Doppler velocity vectors, and target clustering.
- **`DepthSensorAdapter` & `SimulatedDepthSensorAdapter`**: 8×8 zone Time-of-Flight (ToF) array computing distance deltas relative to calibrated floor baseline, extracting occupant height profiles ($1.2\text{m}-1.8\text{m}$).
- **`CrossEnvironmentManager`**: Adapts multi-sensor bounds to dynamic room geometries ($W \times D \times H$) and coordinates synchronized telemetry delivery via `/api/adapters`.

---

## The 8 Dedicated Views & Visual Verification

Screenshots captured from Google Chrome (viewport $1600 \times 1050$) are stored in `docs/screenshots/`:

| View | Screenshot File | Primary Metrics & Visualization |
|---|---|---|
| **1. Command Center** | `01_command_center.png` | Phase 9 tracker state, supervisor diagnosis, Phase 8 5-stream fusion, active simulated automation, 150 s transition timeline, live event journal. |
| **2. Spatial Intelligence** | `02_spatial_intelligence.png` | Side-by-side room maps (Phase 9 raw instant vs Phase 10 stabilized with 80% credible region and zone dwell), 30 s raw vs filtered radar range curves. |
| **3. Sensor Monitoring** | `03_sensor_monitoring.png` | Live moving/stationary radar energy plots, Wi-Fi CSI RSSI variance, RX board tilt/vibration degrees, modular adapter status cards. |
| **4. AI Explainability** | `04_ai_explainability.png` | 5-step fusion decision trace, Random Forest feature importance bars (Radar 1, Radar 2, CSI), Conv1D filter norms, pooled latent canvas. |
| **5. Historical Analytics** | `05_historical_analytics.png` | Total sessions, occupancy rate, median/longest session durations, state dwell bars, session audit table, hourly utilization table. |
| **6. Environment Management** | `06_environment_management.png` | Room dimensions ($4.0\text{m} \times 3.2\text{m}$), sensor positions and azimuth headings, doorway coordinates, guided calibration workflow. |
| **7. Automation** | `07_automation.png` | Simulated HVAC (comfort/setback), lighting (on/dim/off), security (armed/disarmed), power loads, energy savings (kWh and CO₂), command log. |
| **8. Research & Benchmarking** | `08_research_benchmarking.png` | Phase 10 spatial stabilization metrics (0.0 still changes/min vs 43.8 raw), Phase 7 model family cross-validation table, Phase 8 stress test matrix. |
| **Fault Simulation State** | `09_sensor_failure_simulation.png` | Injected 50% CSI packet drops and Radar 1 blind condition displaying supervisor degradation and fallback handling. |

---

## Test Verification & Quality Assurance

Both the Python backend and browser-level Document Object Model (DOM) interactions are validated through automated suites:

1. **Backend Regression Test Suite** (`pytest`):
   - `test_phantom_app.py`: 6 tests covering unified server state, explainability, adapters, transport, and benchmarks.
   - `test_phantom_modular_adapters.py`: 5 tests validating thermal, multi-target radar, depth ToF, and cross-environment adaptation.
   - `test_phantom_live9.py`: 22 tests verifying Phase 9 tracker, state machine, supervisor, and replay.
   - `test_phantom_spatial10.py`: 16 tests verifying Phase 10 range tracking, credible regions, and zone dwell filter.
   - `test_phantom_adaptive.py`: 10 tests verifying Phase 8 fusion under degraded sensor conditions.
   - `test_phantom_live8.py`: 11 tests verifying Phase 8 streaming logic.
   - **Result**: **70 passed in 33.39 seconds** with zero errors or warnings.

2. **Automated Browser DOM & Interaction Suite** (`test_phantom_app_dom.js`):
   - Validates live navigation across all 8 tab views.
   - Asserts non-null DOM elements, tab active states, and correct dataset references.
   - Verifies transport controls and category selector counts (all 5 categories present).
   - Asserts AI explainability traces, feature importance bars, and Conv1D canvas elements.
   - Confirms historical session audit rows ($n \ge 8$) and hourly breakdown rows ($n = 7$).
   - Verifies real-time modular telemetry cards reporting active status.
   - **Result**: **All DOM assertions passed successfully**.

---

## How to Run the Unified Studio

### 1. Launch the Studio Server
```bash
# From repository root:
python3 phantom_app.py --http-port 8776
```
The server will bind to `http://127.0.0.1:8776` and serve all API endpoints and the unified single-page application.

### 2. Access the Application
Open Google Chrome or any modern web browser to:
```
http://127.0.0.1:8776/
```
Direct hash navigation to specific views is supported:
- Command Center: `http://127.0.0.1:8776/#command`
- Spatial Intelligence: `http://127.0.0.1:8776/#spatial`
- Sensor Monitoring: `http://127.0.0.1:8776/#sensors`
- AI Explainability: `http://127.0.0.1:8776/#explain`
- Historical Analytics: `http://127.0.0.1:8776/#history`
- Environment Management: `http://127.0.0.1:8776/#environment`
- Automation: `http://127.0.0.1:8776/#automation`
- Research & Benchmarking: `http://127.0.0.1:8776/#research`

### 3. Run Automated DOM & Regression Tests
```bash
# Run Python backend regression tests
pytest test_phantom_app.py test_phantom_modular_adapters.py test_phantom_live9.py test_phantom_spatial10.py test_phantom_adaptive.py test_phantom_live8.py

# Run Playwright DOM verification
node test_phantom_app_dom.js

# Capture new screenshots across all views
node capture_screenshots.js
```
