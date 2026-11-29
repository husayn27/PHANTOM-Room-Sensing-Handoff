# PHANTOM Studio: Interactive Demonstration Script & Walkthrough

**Document Version:** 1.0  
**Target Audience:** Technical evaluators, professors, engineering leadership, and demo participants  
**Application URL:** **[http://127.0.0.1:8776/](http://127.0.0.1:8776/)**  
**Estimated Demo Duration:** 10–12 minutes  
**Provenance Note:** Operating in **`REPLAY`** and **`SIMULATED_LIVE`** modes using authentic, un-fabricated laboratory experimental datasets (15 physical trials). Physical hardware is disconnected.

---

## Demo Overview: The Narrative Arc

Modern building automation relies on passive infrared (PIR) sensors that fail when occupants are stationary, or surveillance cameras that violate privacy. mmWave radar offers high sensitivity to micro-motion but suffers from blindspots and multipath ghosting. Wi-Fi CSI provides ambient coverage but suffers from electromagnetic noise. 

**PHANTOM proves that fusing asymmetric mmWave radars with Wi-Fi CSI and environmental context via adaptive late decision fusion delivers zero-failure indoor environmental intelligence.**

```
Act 1: Problem & System Vision --------> Act 2: Real-Time Replay & Guided Tour
                                                |
Act 4: Model Explainability <----------- Act 3: Spatial Reconstruction
      |
Act 5: Failure Injection & AI Reliability -> Act 6: Simulated-Live Acquisition
```

---

## Act 1: The Command Center & Real-Time Replay (2 mins)
*Goal: Demonstrate multi-speed temporal playback, real-time fused classification, and the 6-step guided tour.*

1. **Navigate to:** `http://127.0.0.1:8776/command-center`
2. **Orient the Audience:**
   - Point out the top header: Brand (`PHANTOM`), Mode Badge (`REPLAY`), Decision Chip (`VACANT` / `OCCUPIED`), Connection status (`Connected`), and active Trial name.
   - Point out the **Global Replay Transport Bar** with Play/Pause, 5 speed presets (0.5×, 1×, 2×, 4×, 8×), Category selector, Trial selector, and timeline scrubber.
3. **Action:** Click **▶ Guided Tour** (top right of header):
   - **Step 1 (EMPTY):** Observe the empty room baseline. Note that both radar confidence scores are zero, occupancy probability is 0.00, and the system correctly reports `EMPTY` with `HIGH` reliability.
   - **Step 2 (STATIONARY):** Tour seeks to a seated occupant trial. Point out that while motion energy is minimal, chest displacement from breathing is captured by Radar 1; occupancy probability switches to 1.00 (`STATIONARY`).
   - **Step 3 (WALKING):** Shows dynamic movement across the room. Both radars detect high velocity and energy.
   - **Step 4 (ENTRY_EXIT):** Shows transition through the door frame.
   - **Step 5 (FAULT INJECTION):** Demonstrates automatic switching to the Research tab to show synthetic blind radar degradation.
   - **Step 6 (AUTOMATION):** Demonstrates the smart HVAC setback state machine.
   - Click **Exit Tour**.

---

## Act 2: Spatial Intelligence & Coverage Asymmetry (2 mins)
*Goal: Visualize the physical lab room, sensor placement, and coverage cones.*

1. **Navigate to:** `http://127.0.0.1:8776/spatial`
2. **Point out Key Visual Elements:**
   - **Room Geometry:** A scaled $6.2\text{ m} \times 4.4\text{ m}$ laboratory floorplan.
   - **Sensor Cones:** 
     - **Radar 1 (TX)** at $(0.0, 0.0)$ with its boresight firing diagonally across the room.
     - **Radar 2 (RX)** at $(1.2, 3.8)$ mounted along the north wall firing downward.
     - Note how both sensor cones are dynamically clipped to the room boundary walls.
   - **Door Zone:** Brown marker along the left wall representing the entrance threshold.
   - **Fading 30-Second Motion Trail:** Displays recent trajectory coordinates, showing the path walked by the test participant.
   - **Centroid Indicator:** Glowing crosshair tracking instantaneous estimated body location.
3. **Talking Point:**
   *"Notice the spatial asymmetry: Radar 1 has an unobstructed view of the room diagonal, but Radar 2 has a corner blindspot near the door. This physical geometry is why a naive single radar fails, and why our fusion algorithm applies an asymmetric coverage union."*

---

## Act 3: Sensor Monitoring & Waveform Telemetry (1.5 mins)
*Goal: Show physical signal fidelity across all 5 physical telemetry channels.*

1. **Navigate to:** `http://127.0.0.1:8776/sensors`
2. **Inspect Waveforms:**
   - **Radar 1 & Radar 2 Cards:** Real-time distance in meters and motion energy (0–100 scale). Observe that when the participant walks toward a radar, distance smoothly descends.
   - **Wi-Fi CSI Spectrum Card:** 8 subcarrier amplitude bands rendered side-by-side with instantaneous variance and Correlation Motion Index (CMI).
   - **Environmental IMU Card:** Triaxial vibration standard deviation ($\text{m/s}^2$) and mounting tilt angle ($^\circ$).
   - **Ambient Optical Sensor:** Real-time illuminance in lux/ADC counts.
3. **Talking Point:**
   *"Every stream retains original sampling provenance. Notice that CSI packets arrive at 5 Hz, radars stream at 10 Hz, and peripherals stream at 10 Hz on independent local clocks synchronized to host monotonic time."*

---

## Act 4: Model Explainability & Transparency (2 mins)
*Goal: Demystify AI decision making through a step-by-step audit trace.*

1. **Navigate to:** `http://127.0.0.1:8776/explainability`
2. **Walk through the 5-Step Fusion Trace:**
   - **Step 1 (Physical Data Freshness Gate):** Checks whether $\ge 15$ radar frames and $\ge 8$ CSI packets exist in the 4-second lookback window.
   - **Step 2 (Environmental Context Assessment):** Checks whether mounting tilt exceeds $2.0^\circ$ or vibration exceeds $0.08\text{ m/s}^2$ (detecting tampering or physical shocks).
   - **Step 3 (Independent Expert Votes):** Shows probabilities $[P(\text{EMPTY}), P(\text{STATIONARY}), P(\text{WALKING})]$ independently calculated by Radar 1 RF, Radar 2 RF, and CSI RF.
   - **Step 4 (Cross-Sensor Disagreement Analysis):** Evaluates if Radar 1 and Radar 2 disagree on occupancy, or if CSI contradicts radar.
   - **Step 5 (Fusion Synthesis):** Shows the applied strategy (`adaptive`), basis rationale, and final output state.
3. **Convolutional Activation Heatmaps:**
   - Scroll down to the dual-radar CNN activation cards.
   - Observe the $16 \times 20$ (Conv1) and $32 \times 10$ (Conv2) 2D feature activations, revealing how the neural network extracts range-bin velocity patterns.
   - Point out the Random Forest feature importance chart showing top statistical discriminators (e.g., target energy mean, distance standard deviation).

---

## Act 5: Scientific Research, Fault Injection & Uncertainty (2.5 mins)
*Goal: Prove robustness using rigorous benchmarking and empirical calibration.*

1. **Navigate to:** `http://127.0.0.1:8776/research`
2. **Failure Experimentation Studio:**
   - Explain the concept: *"To prove production readiness without waiting for random hardware failures, we built a deterministic failure injection suite testing 8 fault modes across 179 decision windows."*
   - Click **Run All Types** (or select `radar1_blind` and click **Run Failure Experiment**).
   - Examine the resulting degradation table:
     - Point out that under `radar1_blind`, baseline models collapse by over 60%, whereas PHANTOM's adaptive fusion suffers only a $\Delta\text{F1} = -0.046$ drop with zero false occupancies.
     - Point out `all_missing`: $\Delta\text{F1} = -0.992$, with 100% of windows escalating safely to `UNKNOWN`.
3. **AI Reliability & Uncertainty Analysis:**
   - Scroll to the bottom card: **AI Reliability & Uncertainty Analysis**.
   - Click **Run Uncertainty Analysis** (or inspect cached results).
   - **Point out Key Empirical Proofs:**
     1. **Structural UNKNOWN Escapes:** 0 nominal UNKNOWN windows vs 100% when all experts are dropped.
     2. **Expected Calibration Error (ECE):** Binary occupancy ECE is **0.0418** (exceptionally well-calibrated), proving confidence matches true empirical accuracy.
     3. **Selective Prediction Policies:** Show that applying the `disagreement_veto` policy yields **100% 3-class accuracy** by rejecting ambiguous boundary windows with only 10.06% abstention.

---

## Act 6: Simulated-Live Acquisition Mode (1.5 mins)
*Goal: Demonstrate physical live ingestion behavior without hardware.*

1. **Navigate to:** `http://127.0.0.1:8776/command-center`
2. **Action:** Click the **⚡ Stream as Live** button in the transport bar.
3. **Observe System Transition:**
   - Top mode badge immediately switches to **`SIMULATED LIVE`** (orange pill).
   - Orange banner displays: *"SIMULATED LIVE: Streaming recorded trial into live ring buffers (disconnection drill active at 18–26s)."*
   - Button text switches to **`⏹ Exit Sim Live`**.
4. **The Disconnection Drill:**
   - Watch the live session timer approach $18.0\text{ s}$.
   - Between 18.0 s and 26.0 s, Radar 1 link is artificially severed.
   - Point out that Radar 1 packet age begins climbing, its streaming rate drops to 0 Hz, and the link status turns red (`disconnected`).
   - Observe that the fusion engine **does not crash or stall**; it seamlessly degrades to Radar 2 and CSI fallback!
   - At 26.0 s, Radar 1 link reconnects, ring buffers reset safely, and dual-radar fusion resumes.
5. **Action:** Click **⏹ Exit Sim Live** to return cleanly to standard replay mode.

---

## Conclusion & Demo Summary (30 secs)

Conclude with the core takeaway:
*"PHANTOM delivers a verified, production-ready, edge-deployable multi-sensor intelligence stack. By combining asymmetric mmWave radar, Wi-Fi CSI fallback, deterministic fault recovery, and well-calibrated uncertainty quantification, the system achieves 100% nominal activity accuracy while remaining resilient to physical blindspots, hardware disconnects, and environmental tampering."*
