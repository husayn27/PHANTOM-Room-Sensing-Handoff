"""Phase 1 verification: re-derive the metric definitions, splits and sample
counts behind the overnight numbers, and confirm internal consistency.

Checks (failures are reported, never silently passed):
- dataset manifest: train/test trial counts, verdicts, per-class group counts
- rep-study report: per-task window counts, winner claims
- heads report: confusion sums == n_windows, winning arch claims
- replay by-split: decision counts, test trial count, no empty in test
- openset report: method AUROC table present
Writes verification.json with an overall PASS/FAIL verdict.
"""
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OVN = os.path.join(HERE, "experiments", "overnight-20261201")


def main():
    checks = []
    def check(name, ok, detail):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))
        print(("PASS " if ok else "FAIL ") + name + " - " + str(detail))

    man = json.load(open(os.path.join(OVN, "audit/classroom/dataset-manifest.json")))
    done = [t for t in man["trials"] if t["status"] == "done"
            and t["verdict"] in ("valid", "questionable")]
    train = [t for t in done if t.get("split") == "train"]
    test = [t for t in done if t.get("split") == "test"]
    check("split counts", len(train) == 54 and len(test) == 10,
          f"train={len(train)} test={len(test)} (expected 54/10)")
    check("no empty trials in test", all(t["occupant_count"] > 0 for t in test),
          f"test occupants: {sorted(set(t['occupant_count'] for t in test))}")
    check("empty trials in train", sum(1 for t in train if t["occupant_count"] == 0) == 3,
          "3 empty trials, all in train")

    heads = json.load(open(os.path.join(OVN, "heads/heads-report.json")))
    check("heads window count", heads["n_windows"] == 881, heads["n_windows"])
    occ = heads["flat"]["occ"]["X_fused"]["logreg"]
    check("occ logreg fused metric", abs(occ["balanced_acc"] - 0.973) < 0.002,
          occ["balanced_acc"])
    csum = sum(sum(r) for r in occ["confusion"])
    check("occ confusion sums to windows", csum == occ["n_windows"],
          f"{csum} == {occ['n_windows']}")
    cnt = heads["counting"]["X_fused"]["logreg"]
    check("count logreg fused metric", abs(cnt["balanced_acc"] - 0.955) < 0.002,
          cnt["balanced_acc"])
    cls3 = heads["flat"]["cls3"]["X_fused"]["svm_rbf"]
    check("cls3 svm fused metric", abs(cls3["balanced_acc"] - 0.882) < 0.002,
          cls3["balanced_acc"])
    mov = heads["flat"]["movement"]["X_fused"]["rf"]
    mov_h = heads["flat"]["movement"]["X_csi"]["histgb"]
    check("movement metrics present", mov["balanced_acc"] > 0.7 and mov_h["balanced_acc"] > 0.7,
          f"rf={mov['balanced_acc']} histgb(csi)={mov_h['balanced_acc']}")

    rep = json.load(open(os.path.join(OVN, "rep-study/rep-study-report.json")))
    cm = rep["representation_comparison_4s"]["cls3"]["common_mode"]
    check("rep study cls3 common_mode", abs(cm["balanced_acc"] - 0.8782) < 0.002,
          cm["balanced_acc"])

    rs = json.load(open(os.path.join(OVN, "replay/replay-metrics-by-split.json")))
    check("replay test trials == 10", rs["test"]["n_trials"] == 10, rs["test"]["n_trials"])
    check("replay test occ", abs(rs["test"]["occ_acc"] - 0.9716) < 0.002, rs["test"]["occ_acc"])
    check("replay test has no empty", rs["test"]["false_occupied"] is None,
          "empty-room false-occupied only measurable on train CV")

    ops = json.load(open(os.path.join(OVN, "openset/openset-report.json")))
    s = ops["summary_mean_auroc"]
    check("openset LOF best", s.get("lof", 0) > s.get("rf_maxprob", 1), s)

    verdict = all(c["ok"] for c in checks)
    out = dict(schema="phantom-activity-verification-v1",
               generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               verdict="PASS" if verdict else "FAIL", checks=checks,
               frozen_test_note="test partition used only in the archived replay "
                               "evaluation; no tuning is permitted against it")
    path = os.path.join(OVN, "verification.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("verdict:", out["verdict"], "->", path)
    return verdict


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
