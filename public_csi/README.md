# PHANTOM on Husayn’s Mac

Open public-baseline/results.html directly for the first real-data run. To serve the same report over local HTTP, double-click Start-PHANTOM.command in the project root and open http://127.0.0.1:8777. Ctrl-C stops it. PUBLIC mode serves recorded experiment results. Original LIVE and REPLAY modes still use the existing PHANTOM pipeline.

## Reproduce training

From the project root run the following in Mac Terminal. Training prints accepted windows per recording and the loss every 50 epochs. Choose a fresh output directory for each run.

```sh
.venv/bin/python public_csi/train.py \
  --buet ~/Downloads/esp32-based-presence-and-motion-detection-using-wifi-csi-main.zip \
  --thu4n ~/Downloads/ESP32-WiFi-Sensing-master.zip \
  --out public_csi/run-02
```

The two archives are read directly. Only raw recordings are consumed. Git revisions and archive digests appear in inputs.json. The model has a 24-unit tanh hidden layer, a train-only scaler and a class-balanced softmax objective with fixed seed 4764. Source supervision uses the original seven activity codes and splits repetitions 1–3 / 4–6 before windowing. BUET uses the phase 2 manifest and RX1 with the author's train/validation/test groups. Training initializes the shared hidden weights from the source and fits a fresh target head and target scaler. The scratch comparison uses the same optimizer and architecture. Per-window predictions, trial IDs and confusion matrices are in metrics.json.

Each window spans four seconds, uses 20 Hz bin means, and must contain at least 64 populated bins with no long gaps. Both public adapters use inner LLTF bins. Local PHANTOM exports contain HT-LTF, so the transfer adapter uses carrier-distribution summary features and retrains the scaler. Local transfer still requires independent validation. Publication of public benchmarks does not establish cross-room performance.

## Adapt to PHANTOM

Copy the team's classroom dataset.npz into experiments/overnight-20261201/dataset/ next to its existing dataset-meta.json. Run:

```sh
.venv/bin/python public_csi/adapt.py experiments/overnight-20261201/dataset \
  --init public_csi/public-baseline/buet-1.npz --out public_csi/classroom-candidate.npz
```

Only valid, completed, training-split trials for empty, seated/standing, or walking are read. The experiment does not use radar, historical test trials, multi-person labels, or bundled third-party weights. Compare against training on PHANTOM alone using fresh sessions before deployment. Native Phase 7 replay needs recordings/phase7/P7-S01; the newer original activity engine additionally needs models/activity-v1/bundle.joblib. The team archive provides its checkpoint manifest. The new NPZ files are research models with a different feature contract.

Dataset sources: [thu4n](https://github.com/thu4n/ESP32-WiFi-Sensing), [BUET](https://github.com/Tahmid-Mahmud-Fahim/esp32-based-presence-and-motion-detection-using-wifi-csi). PHANTOM source snapshot 1d00e6d8bbb8fc759a9d48d913dab57e254b462a. The local project is an extracted GitHub archive.
