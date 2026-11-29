// Node DOM harness, not a real-browser test. No HTTP, serial, or model loading.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(__dirname + "/live_csi.html", "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const elements = new Map();
const ctx = new Proxy({}, {get: (o, k) => o[k] || (() => {}), set: (o,k,v) => (o[k]=v, true)});
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    textContent: "", innerHTML: "", style: {}, value: "10", checked: false,
    addEventListener() {}, append() {}, appendChild() {}, after() {}, getContext: () => ctx,
  });
  return elements.get(id);
}
const sandbox = {console, document: {
  getElementById: element, querySelectorAll: () => [], createElement: () => element("option"),
}, window: {addEventListener() {}}, setTimeout: () => 1, clearTimeout() {},
  fetch: () => { throw Error("Harness must not fetch"); }, Date, Math};
vm.createContext(sandbox);
scripts.forEach(script => vm.runInContext(script.replace(/\bpoll\(\);\s*$/, ""), sandbox));
const render = (m, live) => {
  sandbox.fixture = m; sandbox.isLive = live;
  vm.runInContext("renderModel(fixture, isLive)", sandbox);
};
render(null, false);
assert.equal(element("model-label").textContent, "MODEL NOT TRAINED");
assert.match(element("model-bars").textContent, /unavailable/);
const model = {
  model_dir: "/synthetic-ui-fixture", model_id: "fixture-only", cohort: "fixture",
  task: "three-class", trained_sessions: ["A", "B"], classes: ["EMPTY", "PERSON_STANDING", "PERSON_WALKING"],
  validation: {macro_f1: .5}, latest_evaluation: null, window_s: 12,
  uses_reference: true, reference_source: "empty_room_dataset",
  reference_quality: {accepted: true}, history: [],
  latest: {status: "ok", t: 12, label: "PERSON_STANDING", probabilities: [.1,.8,.1],
    smoothed: [.1,.8,.1], reference_age_s: 40, latency_ms: 3,
    quality: {packets: 60, required_packets: 45, max_gap_s: .2}},
};
render(model, true);
assert.match(element("model-label").textContent, /PERSON_STANDING/);
assert.match(element("model-info").textContent, /fixture-only.*cohort fixture/);
assert.match(element("model-detail").textContent, /reference age 40/);
assert.match(element("model-detail").textContent, /gates passed/);
model.latest.label = "UNCERTAIN";
model.latest.transition_pending = "PERSON_WALKING";
render(model, true);
assert.equal(element("model-label").textContent, "UNKNOWN (UNCERTAIN)");
assert.match(element("model-detail").textContent, /pending one confirming/);
render(model, false);
assert.match(element("model-label").textContent, /UNKNOWN.*unavailable/);
assert.doesNotMatch(element("model-bars").innerHTML, /width:80%|left:80%/);
model.latest = {status: "reference_needed"};
render(model, true);
assert.equal(element("model-label").textContent, "Empty-room reference needed");
assert.doesNotMatch(element("model-bars").innerHTML, /width:80%/);
sandbox.fixture = {latest: {label: "LOW_MOTION", reasons: []}, history: []};
vm.runInContext("renderMotion(fixture, false)", sandbox);
assert.match(element("motion-label").textContent, /UNAVAILABLE/);
for (const mode of ["live", "replay", "simulation"]) {
  sandbox.fixture = {mode, inference_latency_ms: 3, signal_health: {
    status: "invalid", connected: false, packets: 0, expected_packets: 20,
    missing_fraction: 1, baseline_status: "missing", baseline_age_s: null,
    reasons: ["receiver disconnected"], warnings: [],
  }};
  vm.runInContext("renderHealth(fixture)", sandbox);
  assert.match(element("acquisition-mode").textContent, new RegExp(mode.toUpperCase()));
  assert.match(element("signal-health").textContent, /disconnected/);
  assert.match(element("signal-health").textContent, /baseline missing/);
}
console.log(JSON.stringify({passed: true, assertions: 22,
  coverage: ["not trained", "class probabilities", "model ID/cohort", "baseline age/quality",
    "pending transition", "unknown", "stale probabilities hidden", "reference needed", "provisional stale",
    "live/replay/simulation labels", "signal health", "disconnected and missing baseline"],
  limitation: "Node DOM harness, not browser layout or end-to-end rendering"}, null, 2));
