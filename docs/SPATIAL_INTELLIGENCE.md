# NEW-E — Spatial intelligence: room geometry + zone design

Status: geometry machinery implemented (`room_geometry.py`, tests pass); zone
classification is a **design** bound to the Phase-10 protocol — no accuracy
claims until measured four-node data.

## Why geometry first

Ph13/Ph14 closed single-link feature iteration: sitting vs standing failed
because the separating information is spatial (which path the body blocks), not
temporal. Four nodes give 12 directional links whose TX-RX segments tile the
room; a body in zone Z perturbs exactly the links whose Fresnel paths cross Z.
That incidence structure is a **physical prior** — at 2-5 trials/class the
model cannot learn room geometry from data, so we inject it.

## Components (implemented)

`room_geometry.py` (schema `phantom-room-geometry-v1`):
- `RoomGeometry.load/save`: room dimensions, `node_xy` (meters, room frame),
  polygon `zones`. Validation: nodes inside room, zones ≥3 points.
- `zone_of(x, y)`: point membership (ray casting).
- `link_incidence(links)`: zone × link 0/1 matrix (segment-sampled).
- `zone_response(links, link_activity)`: per-zone mean response over incident
  links (+ incident counts). Consumes any per-link scalar (e.g. energy of the
  link's feature vector on the current window from `CrossLinkAssembler`'s
  dominant-link computation).

## Zone classification design (pre-registered)

- Labels: zone per window during Phase-10 acquisition (recorded spot → zone,
  plus a fine "transition" flag when the path crosses zone boundaries).
- Inputs: assembled cross-link vector (NEW-C) **plus** the zone-response
  vector above (Z dims) and the incidence matrix as constant auxiliary input.
- Model arm A: `SetMLP` trunk + zone head (`MultiTask(..., n_zone=Z)`).
- Model arm B (prior-boosted): zone logits biased by `log(zone_response + ε)`
  — the geometry prior enters as an additive offset, learnable residual on
  top. Pre-registered; if B fails to beat A paired-by-seed, the prior is
  declared unhelpful and dropped.
- Evaluation: same paired-by-seed grouped CV as MULTILINK_MODELS.md; primary
  metric zone BA, secondary mean per-zone recall; confusion must be reported
  per adjacent zone pair (adjacent-zone confusion is less harmful than
  across-room confusion — report both raw and adjacency-weighted error).

## Room-config governance

- One config file per deployment (`studio` can edit it; schema-validated).
- Reposition detection (NEW-G) watches background drift per link and flags
  when the deployed node positions no longer match the config — the alarm
  means "re-measure node_xy", not "retrain".
- Zone edits do not require model retraining for arm B (incidence is an
  input), but any zone-set change creates a new evaluation version.
