"""P12-14: replay/live engine + playground.

Replays the classroom acquisition through the IMPROVED pipeline:
  CSI (CRC-verified) -> 4 s sliding windows (2 s hop)
  -> common_mode + pca + norm_amp features
  -> RF occupancy/3-class/movement/count heads (trained on the TRAIN split)
  -> LOF novelty gate (P6 winner) flags unknown-looking windows
Radar1/2 + aux features are fused when present in the window.

Outputs experiments/.../replay/decisions.jsonl (one record per hop) and a
scored replay-metrics.json using manifest ground truth, directly comparable
to the frozen baseline table. A stdlib HTTP playground serves the live replay
state on port 8777 while the engine runs.

Model artifacts (model.pkl) are regenerable and gitignored.
"""
import argparse
import base64
import binascii
import collections
import json
import os
import pickle
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import csi_metrics
from phantom_rep_study_classroom import (REPS, iter_windows, trial_grid,
                                         trial_labels)

CARRIERS = csi_metrics.CARRIERS
FS = 20.0
WIN_S = 4.0
HOP_S = 2.0
REPS_USED = ("common_mode", "pca", "norm_amp")

PLAYGROUND_HTML = """<!doctype html><meta charset=utf-8><title>Phantom replay playground</title>
<style>body{font:14px/1.5 -apple-system,sans-serif;background:#0b0f14;color:#dfe7ee;
margin:2em auto;max-width:880px}h1{font-size:20px}.card{background:#131a22;border:1px
solid #233142;border-radius:10px;padding:14px;margin:10px 0}.big{font-size:26px;font-weight:
600}.tag{display:inline-block;padding:2px 10px;border-radius:12px;background:#1e2c3c;margin:2px}
.novel{background:#5c1f1f}.ok{background:#163a2a}table{border-collapse:collapse}td{padding:2px
10px;color:#9fb3c8}canvas{width:100%;height:120px;background:#0d1319;border-radius:8px}</style>
<h1>Phantom replay playground <span class=tag id=src></span></h1>
<div class=card><div class=big id=pred>&mdash;</div><div id=conf></div>
<div id=novelty class="tag ok">novelty: &mdash;</div> <span class=tag id=count></span>
<span class=tag id=motion></span></div>
<div class=card><div>amp waveform (mean |z|, last 8 s)</div><canvas id=cv width=800 height=120></canvas></div>
<div class=card><table id=log></table></div>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let hist=[];
async function tick(){try{const s=await (await fetch('/state')).json();
document.getElementById('src').textContent=s.source+' t+'+s.t_s.toFixed(0)+'s';
document.getElementById('pred').textContent=s.prediction||'-';
document.getElementById('conf').textContent='confidence '+(s.confidence||0).toFixed(2)+' | truth: '+(s.truth||'unlabeled');
document.getElementById('count').textContent='count: '+s.count_pred;
document.getElementById('motion').textContent='movement: '+(s.movement_pred||'-');
const n=document.getElementById('novelty');n.textContent='novelty: '+s.novelty_score.toFixed(2)+(s.novel? ' UNKNOWN':' normal');
n.className='tag '+(s.novel?'novel':'ok');
hist.push(s.amp_mean);if(hist.length>240)hist.shift();
ctx.clearRect(0,0,800,120);ctx.strokeStyle='#4fc3f7';ctx.beginPath();
const mx=Math.max(...hist,1);hist.forEach((v,i)=>{const y=110-v/mx*100;i?ctx.lineTo(i/hist.length*800,y):ctx.moveTo(0,y)});ctx.stroke();
const tr=document.getElementById('log');tr.innerHTML=s.recent.map(r=>`<tr><td>t+${r.t.toFixed(0)}s</td><td>${r.pred}</td><td>${r.novel?'UNKNOWN':''}</td><td>truth ${r.truth||'-'}</td></tr>`).join('');
}catch(e){}} setInterval(tick,1000);tick();
</script>"""


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = dict(source="replay", t_s=0.0, prediction=None, confidence=0.0,
                         truth=None, novelty_score=0.0, novel=False, count_pred="-",
                         movement_pred=None, amp_mean=0.0, recent=[])

    def update(self, **kw):
        with self.lock:
            self.data.update(kw)
            if "recent_item" in kw:
                self.data["recent"] = (self.data["recent"] + [kw["recent_item"]])[-10:]
            self.data.pop("recent_item", None)


def serve(state, port):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/state":
                body = json.dumps(state.data).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
            else:
                body = PLAYGROUND_HTML.encode()
                self.send_response(200)
                self.send_header("content-type", "text/html")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def decode_csi(raw_hex):
    try:
        text = bytes.fromhex(raw_hex).decode("ascii")
        fields = text.strip().split(",")
        if fields[0] != "CSI_B64" or len(fields) != 16:
            return None
        payload = base64.b64decode(fields[15], validate=True)
        if len(payload) != int(fields[12]):
            return None
        head = text[:text.rindex(",", 0, text.rindex(",")) + 1].encode()
        if zlib.crc32(payload, zlib.crc32(head)) != int(fields[14], 16):
            return None
        b = [v - 256 if v > 127 else v for v in payload]
        return np.array([complex(b[2 * (64 + k % 64)], b[2 * (64 + k % 64) + 1])
                         for k in CARRIERS], dtype=np.complex64)
    except (ValueError, binascii.Error, IndexError):
        return None


def radar_vec(values):
    v = values or {}
    return [(v.get("detection_distance_cm") or 0) / 100.0,
            float(v.get("moving_energy") or 0), float(v.get("stationary_energy") or 0),
            float(bool(v.get("moving_target"))), float(bool(v.get("stationary_target"))),
            float(bool(v.get("reported_presence")))]


def radar_feats_win(rows):
    if rows is None or len(rows) == 0:
        return np.zeros(13)
    w = np.array(rows)
    return np.array([w[:, 0].mean(), w[:, 0].std(), w[:, 0].min(), w[:, 0].max(),
                     w[:, 1].mean(), w[:, 1].std(), w[:, 1].max(),
                     w[:, 2].mean(), w[:, 2].std(), w[:, 2].max(),
                     w[:, 3].mean(), w[:, 4].mean(), w[:, 5].mean()], dtype=np.float32)


def build_training(meta, ds):
    """Fit heads + novelty gate on ALL train-split windows. Returns bundle."""
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("split") == "train" and t["verdict"] in ("valid", "questionable")]
    Xc, yr, y_occ, y_cls3, y_mov, y_cnt, keep_cls3, keep_mov = [], [], [], [], [], [], [], []
    staged = []
    for t in trials:
        tid = t["trial_id"]
        z = ds[f"{tid}__csi_z"]; tt = ds[f"{tid}__csi_t"]
        if len(tt) < 8:
            continue
        g, gz, mask = trial_grid(z, tt)
        if g is None:
            continue
        r1t, r1x = ds[f"{tid}__radar1_t"], ds[f"{tid}__radar1_x"]
        r2t, r2x = ds[f"{tid}__radar2_t"], ds[f"{tid}__radar2_x"]
        for _tr, t0, zw in iter_windows(t, g, gz, mask, WIN_S):
            lo = int(t0); hi = int(t0 + WIN_S * 1e9)
            m1 = (r1t >= lo) & (r1t < hi)
            m2 = (r2t >= lo) & (r2t < hi)
            rad = np.concatenate([radar_feats_win(r1x[m1]), radar_feats_win(r2x[m2])])
            staged.append((t, zw, rad))
    A = np.concatenate([np.abs(zw) for _t, zw, _r in staged])
    mu = A.mean(axis=0)
    _u, _s, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)], full_matrices=False)
    ctx = dict(pca_mu=mu, pca_v=vt[:8])
    for t, zw, rad in staged:
        lab = trial_labels(t)
        csi = np.concatenate([REPS[n](zw, ctx) for n in REPS_USED])
        Xc.append(np.concatenate([csi, rad]))
        y_occ.append(lab["occ"]); y_cnt.append(str(t["occupant_count"]))
        yr.append(rad); keep_cls3.append(lab["cls3"]); keep_mov.append(lab["movement"])
    X = np.stack(Xc)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    bundle = dict(scaler=sc, ctx=ctx)
    # heads chosen per P4/P5 winners: logreg (occ, count), svm_rbf (cls3),
    # histgb (movement); LOF novelty gate (P6 winner)
    bundle["occ"] = LogisticRegression(max_iter=3000, class_weight="balanced",
                                       random_state=42).fit(Xs, y_occ)
    bundle["count"] = LogisticRegression(max_iter=3000, class_weight="balanced",
                                         random_state=42).fit(Xs, y_cnt)
    sel = np.array([c is not None for c in keep_cls3])
    bundle["cls3"] = SVC(kernel="rbf", class_weight="balanced",
                         random_state=42).fit(Xs[sel], np.array(keep_cls3)[sel])
    selm = np.array([c is not None for c in keep_mov])
    bundle["movement"] = HistGradientBoostingClassifier(
        random_state=42).fit(Xs[selm], np.array(keep_mov)[selm])
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xs)
    train_scores = -lof.score_samples(Xs)
    bundle["lof"] = lof
    bundle["lof_thr"] = float(np.quantile(train_scores, 0.95))  # ~5% FPR on train
    return bundle


def truth_at(t_ns, spans):
    for s in spans:
        if s["start_mono_ns"] <= t_ns <= s["end_mono_ns"]:
            return s
    return None


def view_decisions(path, speed, port):
    """Standalone playground: serve recorded decisions without models/acquisition."""
    rows = [json.loads(l) for l in open(path)]
    state = State()
    state.data["source"] = "replay-view"
    threading.Thread(target=serve, args=(state, port), daemon=True).start()
    print(f"viewing {len(rows)} decisions on http://127.0.0.1:{port} at {speed}x")
    t0 = time.time()
    for d in rows:
        want = d["t_rel_s"] / speed
        dt = want - (time.time() - t0)
        if dt > 0:
            time.sleep(min(0.1, dt))
        tr = d.get("truth")
        state.update(t_s=d["t_rel_s"], prediction=d["pred"]["occ"],
                     confidence=d["pred"].get("occ_conf", 0.0),
                     truth=(tr["occ"] if tr else None),
                     novelty_score=d["novelty"]["score"], novel=d["novelty"]["novel"],
                     count_pred=d["pred"].get("count", "-"),
                     movement_pred=d["pred"].get("movement"),
                     amp_mean=0.0,
                     recent_item=dict(t=d["t_rel_s"], pred=d["pred"]["occ"],
                                      novel=d["novelty"]["novel"],
                                      truth=(tr["occ"] if tr else None)))
    print("view complete; server stays up. Ctrl-C to exit.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset")
    ap.add_argument("--meta")
    ap.add_argument("--manifest")
    ap.add_argument("--acq")
    ap.add_argument("--out")
    ap.add_argument("--view", help="serve recorded decisions.jsonl, no models needed")
    ap.add_argument("--speed", type=float, default=50.0, help="replay speed factor")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--serve", action="store_true")
    args = ap.parse_args()
    if args.view:
        view_decisions(args.view, args.speed, args.port)
        return
    os.makedirs(args.out, exist_ok=True)

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    print("fitting heads on train split...", flush=True)
    bundle = build_training(meta, ds)
    with open(os.path.join(args.out, "model.pkl"), "wb") as fh:
        pickle.dump(bundle, fh)
    print("fitted; replaying acquisition", flush=True)

    man = json.load(open(args.manifest))
    spans = [t for t in man["trials"] if t["status"] == "done"
             and t["verdict"] in ("valid", "questionable")]

    state = State()
    if args.serve:
        threading.Thread(target=serve, args=(state, args.port), daemon=True).start()
        print(f"playground on http://127.0.0.1:{args.port}")

    # ---- stream merge: radar1 journal + radar2 journal by host_ns
    events = []
    with open(os.path.join(args.acq, "radar1", "events.jsonl")) as fh:
        for line in fh:
            if '"packet"' not in line:
                continue
            r = json.loads(line)
            if r.get("kind") == "packet":
                p = r["payload"]
                events.append((p["host_ns"], "r1", p))
    csi_n = 0
    with open(os.path.join(args.acq, "radar2", "events.jsonl")) as fh:
        for line in fh:
            if '"csi_packet"' in line:
                pass
            elif '"packet"' in line:
                pass
            else:
                continue
            r = json.loads(line)
            k = r.get("kind")
            if k == "csi_packet":
                p = r["payload"]
                z = decode_csi(p.get("raw_hex", ""))
                if z is not None:
                    events.append((p["host_ns"], "csi", z))
                    csi_n += 1
            elif k == "packet":
                p = r["payload"]
                if p.get("sensor") == "radar2":
                    events.append((p["host_ns"], "r2", p))
    events.sort(key=lambda e: e[0])
    print(f"stream: {len(events)} events ({csi_n} csi)", flush=True)

    t0 = events[0][0]
    buf = collections.deque()  # (t, z)
    r1buf, r2buf = collections.deque(), collections.deque()
    decisions = []
    last_hop = None
    replay_start = time.time()
    for t_ns, kind, p in events:
        if kind == "csi":
            buf.append((t_ns, p))
        elif kind == "r1":
            r1buf.append((t_ns, radar_vec(p.get("values"))))
        elif kind == "r2":
            r2buf.append((t_ns, radar_vec(p.get("values"))))
        while buf and buf[0][0] < t_ns - WIN_S * 1e9:
            buf.popleft()
        while r1buf and r1buf[0][0] < t_ns - WIN_S * 1e9:
            r1buf.popleft()
        while r2buf and r2buf[0][0] < t_ns - WIN_S * 1e9:
            r2buf.popleft()
        if last_hop is None or t_ns - last_hop >= HOP_S * 1e9:
            last_hop = t_ns
            if len(buf) < 24:
                continue
            ts = np.array([b[0] for b in buf], dtype=np.int64)
            zs = np.stack([b[1] for b in buf])
            _g, gz, mask = trial_grid(zs, ts)
            if gz is None or len(gz) < int(WIN_S * FS * 0.8):
                continue
            csi = np.concatenate([REPS[n](gz, bundle["ctx"]) for n in REPS_USED])
            rad = np.concatenate([radar_feats_win([v for _t, v in r1buf]),
                                  radar_feats_win([v for _t, v in r2buf])])
            X = bundle["scaler"].transform(np.concatenate([csi, rad]).reshape(1, -1))
            po = bundle["occ"].predict_proba(X)[0]
            occ = bundle["occ"].classes_[po.argmax()]
            cnt = bundle["count"].predict(X)[0]
            c3 = bundle["cls3"].predict(X)[0]
            mv = bundle["movement"].predict(X)[0]
            nov_score = float(-bundle["lof"].score_samples(X)[0])
            tr = truth_at(t_ns, spans)
            lab = trial_labels(tr) if tr else None
            d = dict(t_ns=int(t_ns), t_rel_s=round((t_ns - t0) / 1e9, 2),
                     pred=dict(occ=occ, occ_conf=round(float(po.max()), 3),
                               count=cnt, cls3=c3, movement=mv),
                     novelty=dict(score=round(nov_score, 3), novel=nov_score > bundle["lof_thr"]),
                     truth=(dict(trial=tr["trial_id"], occ=lab["occ"], cls3=lab["cls3"],
                                 movement=lab["movement"], count=str(tr["occupant_count"]))
                            if tr else None))
            decisions.append(d)
            state.update(t_s=(t_ns - t0) / 1e9, prediction=occ, confidence=float(po.max()),
                         truth=(lab["occ"] if lab else None), novelty_score=nov_score,
                         novel=nov_score > bundle["lof_thr"], count_pred=cnt, movement_pred=mv,
                         amp_mean=float(np.abs(zs).mean()),
                         recent_item=dict(t=(t_ns - t0) / 1e9, pred=occ, novel=nov_score > bundle["lof_thr"],
                                          truth=(lab["occ"] if lab else None)))
        # pace the replay
        want = (t_ns - t0) / 1e9 / args.speed
        dt = want - (time.time() - replay_start)
        if dt > 0:
            time.sleep(min(0.05, dt))

    with open(os.path.join(args.out, "decisions.jsonl"), "w") as fh:
        for d in decisions:
            fh.write(json.dumps(d) + "\n")

    # ---- score vs ground truth (same metrics family as the frozen baseline)
    rows = [d for d in decisions if d["truth"]]
    def acc(key, keymap=None):
        ok = [d for d in rows if d["truth"][key] is not None]
        if not ok:
            return None
        return round(float(np.mean([d["pred"][keymap or key] == d["truth"][key]
                                    for d in ok])), 4)
    empty = [d for d in rows if d["truth"]["occ"] == "EMPTY"]
    occp = [d for d in rows if d["truth"]["occ"] == "OCCUPIED"]
    metrics = dict(
        n_decisions=len(decisions), n_labeled=len(rows),
        occ_acc=round(float(np.mean([d["pred"]["occ"] == d["truth"]["occ"]
                                     for d in rows])), 4),
        false_occupied=round(float(np.mean([d["pred"]["occ"] != "EMPTY"
                                            for d in empty])), 4) if empty else None,
        false_vacant=round(float(np.mean([d["pred"]["occ"] != "OCCUPIED"
                                          for d in occp])), 4) if occp else None,
        cls3_acc=acc("cls3"), movement_acc=acc("movement"), count_acc=acc("count"),
        novelty_rate_on_unlabeled=round(float(np.mean(
            [d["novelty"]["novel"] for d in decisions if not d["truth"]])), 4),
        replay_seconds=round((decisions[-1]["t_rel_s"] if decisions else 0), 1),
        wall_seconds=round(time.time() - replay_start, 1))
    with open(os.path.join(args.out, "replay-metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
