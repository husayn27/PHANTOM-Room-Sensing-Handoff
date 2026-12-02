# Study-room scene experiment

Open study-room-cloud.html to compare recorded walks and still controls. For live signal points, restart Run-Two-USB.command, collect a quiet reference, and choose Open live CSI point cloud. Its axes are time, OFDM subcarrier and relative amplitude in dB. Static reflectors contribute to the reference. A peak cannot be assigned to a wall or chair.

## Predicting a physical point cloud

Test a small, repeatable scene change first, such as one chair in position A or B. Keep both ESP32s fixed. Obtain a registered ASCII PLY scan in metres for each observed scene using an independent depth source. Use identical room axes, scale, and crop for every scan. Crop around the chair so shared walls do not dominate the score. The current experiment supports static scenes only.

For each configuration, take still trials with the room in that configuration. Leave the scanner operator outside the sensing area during CSI capture. Alternate the order of configurations and collect each in at least two separately set up sessions. Keep the association between each capture and its actual scan. A single reference file reused for every observation of a configuration evaluates template recognition only. Independent test scans also test geometric agreement.

Create a CSV with columns capture,cloud,session. Paths are relative to the CSV. Each row pairs one saved CSI trial with its corresponding registered PLY. Run from the PHANTOM project directory.

    .venv/bin/python phantom_cloud.py --manifest pairs.csv

Evaluation leaves a whole session out. Compare the predicted scan against the held-out scan using bidirectional mean nearest-surface distance in metres after five-centimetre voxel sampling. The fixed predictor always returns the training scan most central among training scenes. Inspect per-trial errors as well as the overall mean. Add an unseen configuration to expose forced matches. The present estimator always selects a known scene and cannot discover new geometry.

To display a prediction, supply a separate trial outside the reference CSV:

    .venv/bin/python phantom_cloud.py --manifest pairs.csv --query new-trial.json --output estimated-room.html

The resulting points belong to the best matching reference scan. CSI selects that scan using normalized spectral shape and spread. For a new set of walk replays, run .venv/bin/python phantom_cloud.py again.
