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

## Studio Elevation (2026-11-29 Update)

The Studio has been elevated into a presentation-ready environmental intelligence
platform. All additions are strictly additive; no firmware, recordings, models, or
checkpoint files were modified.

### 1. Deep AI Explainability, Completed
- **Real CNN activation heatmaps**: the AI Explainability view now renders the actual
  $16 \times 20$ post-ReLU feature maps from both 1D convolution layers of the Phase 7
  dual-radar CNN, recomputed for the active replay timestamp, with gradient legends and
  filter/time-step axes. The pooled 16-dimensional latent vector and layer-1 filter
  norms remain alongside.
- **Structured fusion decision tree**: the 5-step fusion trace now renders expert
  prediction chips (per-sensor label, P(occupied), confidence), cross-sensor
  disagreement chips, context flags, and the final synthesis block with per-class
  probabilities, occupancy, and reliability.
- Bug fix: the CNN explanation no longer throws `'NoneType' object is not
  subscriptable` early in a trial; grid completeness is checked before tensor
  construction and degrades to a labeled "insufficient steps" reason.

### 2. Repeatable Sensor Failure Experimentation
- New `phantom_benchmarks.run_failure_experiment`: replays all 13 recorded trials
  window-by-window through the adaptive fusion engine, nominal vs fault-injected, with
  deterministic injection (CRC32-keyed packet drop, same-block empty-room blind
  substitution). 179 ground-truth windows per run; repeated runs reproduce identical
  numbers.
- Seven fault types: `radar1_missing`, `radar2_missing`, `radars_missing`,
  `csi_missing`, `csi_drop` (30/50/80% severity), `radar1_blind`, `radar2_blind`.
- Quantified outputs: baseline vs fault macro F1, occupancy accuracy, false-vacant
  rate, UNKNOWN rate, median latency, per-class metrics, per-trial breakdown, and
  failure-induced vs recovered error counts.
- Exposed via `POST /api/failure_experiment` (token-protected, cached per session) and
  an interactive card on the Research tab with a per-trial drill-down.
- Full quantified results: `PHANTOM_BENCHMARK_REPORT.md`, Section 5.

### 3. Guided Presentation Tour
- New "Guided Tour" button in the header launches a 6-step narrative walkthrough:
  Baseline Empty Room → Stationary Presence → Active Walking → Entry/Exit Event →
  Sensor Dropout & Resilient Recovery → Automated Smart Building Control.
- Each step seeks the correct recorded trial, switches to the relevant view, applies
  or clears fault injection as needed, and is explicitly labeled REPLAY or SIMULATED.
  The transport pickers stay in sync with programmatic seeks.

### 4. Premium Spatial Map & Visual Polish
- Room maps now render radar coverage cones (FOV ±60°, clipped to the room interior),
  dashed zone grid lines, and a door marker on both the raw and stabilized maps.
- The stabilized map adds a live tracking vector trail (fading, last 30 s of
  centroids) and a centroid marker for the current position estimate.
- Design tokens refined: card elevation with hover states, tabular numerals for
  metrics, slim scrollbars, table row hover, and a subtle header accent gradient.

### 5. Updated Verification
- `test_phantom_app.py`: **8/8 passed** (adds failure-experiment framework,
  determinism, action caching, HTTP POST + auth rejection, enriched trace and
  conv1/conv2 heatmap assertions).
- `test_phantom_app_dom.js`: all assertions passed (adds heatmap pixel checks, guided
  tour walkthrough, failure experimentation UI end-to-end run).
- New screenshot set: `docs/studio-screenshots/` (10-command-center through
  90-guided-tour, captured at 2× device scale).

---

## Test Verification & Quality Assurance

Both the Python backend and browser-level Document Object Model (DOM) interactions are validated through automated suites:

1. **Backend Regression Test Suite** (`pytest`):
   - `test_phantom_app.py`: 8 tests covering unified server state, explainability (incl. CNN conv1/conv2 feature maps and enriched fusion trace), adapters, transport, benchmarks, and the repeatable failure-experiment framework with HTTP endpoint auth.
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
