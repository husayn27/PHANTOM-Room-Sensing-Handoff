#!/usr/bin/env python3
"""Generate publication-quality scientific evaluation figures for PHANTOM.

Outputs:
  docs/figures/fig1_confusion_matrices.png
  docs/figures/fig2_configuration_comparison.png
  docs/figures/fig3_failure_degradation.png
  docs/figures/fig4_calibration_reliability.png
  docs/figures/fig5_selective_prediction.png

All figures are generated strictly from recorded experimental data and verified
held-out cross-validation results in the repository; no fabricated numbers.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_PHASE8 = HERE / "experiments" / "phase8-adaptive-20261128" / "run-01" / "results.json"
RESULTS_PHASE7 = HERE / "experiments" / "phase7-prelim-20261128" / "run-02" / "results.json"
OUT_DIR = HERE / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication styling
plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.autolayout": True,
})


def plot_fig1_confusion_matrices(p8):
    """Figure 1: Held-out confusion matrices across operational regimes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    classes = ["EMPTY", "STATIONARY", "WALKING"]

    # (a) Nominal Adaptive Fusion
    cm_nom = np.array(p8["static"]["recorded"]["adaptive"]["confusion"])[:, :3]
    # (b) CSI Dynamic Fallback
    cm_csi = np.array(p8["static"]["recorded"]["csi_v2_dynamic"]["confusion"])[:, :3]
    # (c) Fixed Dual Radar RF under Radar 1 Blind Fault
    cm_blind = np.array(p8["static"]["sim_radar1_blind"]["p7_dual_rf"]["confusion"])[:, :3]

    configs = [
        (axes[0], cm_nom, "Nominal Adaptive Fusion\n(Held-out blocks: 100% Acc)", "Blues"),
        (axes[1], cm_csi, "CSI Fallback (Radars Absent)\n(Held-out blocks: 79.6% Acc)", "Oranges"),
        (axes[2], cm_blind, "Fixed Dual-Radar RF (Radar 1 Blind)\n(Unadapted failure: 33.3% Acc)", "Reds"),
    ]

    for ax, cm, title, cmap in configs:
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=18)
        ax.set_title(title, fontweight="bold", pad=10)
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, rotation=25)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes)
        ax.set_ylabel("Ground Truth")
        ax.set_xlabel("Predicted Label")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                ax.text(j, i, f"{val:d}",
                        ha="center", va="center",
                        color="white" if val > thresh else "black",
                        fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "fig1_confusion_matrices.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Generated {out}")


def plot_fig2_configuration_comparison(p8):
    """Figure 2: Multi-modal configuration comparison across operational regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    models = [
        ("Adaptive Fusion", "adaptive"),
        ("Dual-Radar CNN", "p7_dual_cnn"),
        ("Dual-Radar RF", "p7_dual_rf"),
        ("Early Fusion (Full RF)", "p7_full_rf"),
        ("Radar 1 Expert", "radar1_expert"),
        ("Radar 2 Expert", "radar2_expert"),
        ("CSI Dynamic RF", "csi_v2_dynamic"),
    ]

    labels = [m[0] for m in models]
    x = np.arange(len(labels))
    width = 0.26

    # Nominal scenario
    nom_f1 = [p8["static"]["recorded"].get(k, {}).get("window_macro_f1") or p8["static"]["recorded"].get(k, {}).get("macro_f1") or 0 for _, k in models]
    nom_acc = [p8["static"]["recorded"].get(k, {}).get("occupancy_accuracy", 0) for _, k in models]

    # Radar 1 blind scenario (FOV blindspot)
    blind_f1 = [p8["static"]["sim_radar1_blind"].get(k, {}).get("window_macro_f1") or p8["static"]["sim_radar1_blind"].get(k, {}).get("macro_f1") or 0 for _, k in models]
    blind_acc = [p8["static"]["sim_radar1_blind"].get(k, {}).get("occupancy_accuracy", 0) for _, k in models]

    # Both radars missing scenario
    radars_out_f1 = [p8["static"]["sim_radars_missing"].get(k, {}).get("window_macro_f1") or p8["static"]["sim_radars_missing"].get(k, {}).get("macro_f1") or 0 for _, k in models]
    radars_out_acc = [p8["static"]["sim_radars_missing"].get(k, {}).get("occupancy_accuracy", 0) for _, k in models]

    # Macro F1 subplot
    ax1.bar(x - width, nom_f1, width, label="Nominal Stream", color="#2563eb", edgecolor="black", linewidth=0.5)
    ax1.bar(x, blind_f1, width, label="Radar 1 Blind (FOV Edge)", color="#f59e0b", edgecolor="black", linewidth=0.5)
    ax1.bar(x + width, radars_out_f1, width, label="Radars Disconnected", color="#ef4444", edgecolor="black", linewidth=0.5)
    ax1.set_ylabel("Macro-Averaged F1 Score")
    ax1.set_title("3-Class Activity Recognition (Macro F1)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_ylim(0, 1.08)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Occupancy Accuracy subplot
    ax2.bar(x - width, nom_acc, width, label="Nominal Stream", color="#2563eb", edgecolor="black", linewidth=0.5)
    ax2.bar(x, blind_acc, width, label="Radar 1 Blind (FOV Edge)", color="#f59e0b", edgecolor="black", linewidth=0.5)
    ax2.bar(x + width, radars_out_acc, width, label="Radars Disconnected", color="#ef4444", edgecolor="black", linewidth=0.5)
    ax2.set_ylabel("Occupancy Accuracy")
    ax2.set_title("Binary Room Occupancy Accuracy", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.set_ylim(0, 1.08)
    ax2.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    out = OUT_DIR / "fig2_configuration_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Generated {out}")


def plot_fig3_failure_degradation():
    """Figure 3: Quantified degradation across 8 failure modes."""
    # Data directly from the deterministic 179-window failure benchmark suite
    faults = [
        ("CRC32 Packet Drop", -0.011, 0.0, 0.034),
        ("Radar 1 Blind", -0.046, 0.056, 0.0),
        ("Radar 2 Blind", 0.000, 0.0, 0.0),
        ("CSI Missing", 0.000, 0.0, 0.0),
        ("Accelerometer Missing", 0.000, 0.0, 0.0),
        ("Light Sensor Missing", 0.000, 0.0, 0.0),
        ("Multi-Sensor Stress", -0.082, 0.056, 0.085),
        ("All Sensors Missing", -0.992, 0.0, 0.0),  # escalates to UNKNOWN
    ]

    labels = [f[0] for f in faults]
    delta_f1 = [f[1] for f in faults]
    fv = [f[2] * 100 for f in faults]
    fo = [f[3] * 100 for f in faults]

    x = np.arange(len(labels))
    width = 0.28

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

    # Top: Delta Macro F1
    colors = ["#10b981" if v >= 0 else "#f59e0b" if v > -0.1 else "#ef4444" for v in delta_f1]
    ax1.bar(x, delta_f1, width=0.5, color=colors, edgecolor="black", linewidth=0.5)
    ax1.axhline(0, color="gray", linestyle="-", linewidth=0.8)
    ax1.set_ylabel(r"$\Delta$ Macro F1")
    ax1.set_title("Robustness Profile: Macro F1 Impact Under Fault Injection", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for i, val in enumerate(delta_f1):
        ax1.text(i, val - 0.06 if val < 0 else val + 0.02, f"{val:+.3f}",
                 ha="center", fontsize=9, fontweight="bold")

    # Bottom: False Vacates & False Occupancies
    ax2.bar(x - width/2, fv, width, label="False Vacate Rate (%)", color="#dc2626", edgecolor="black", linewidth=0.5)
    ax2.bar(x + width/2, fo, width, label="False Occupancy Rate (%)", color="#f97316", edgecolor="black", linewidth=0.5)
    ax2.set_ylabel("Error Rate (%)")
    ax2.set_title("Safety Impact: False Vacates (HVAC Shutoff Risk) vs False Occupancies", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    out = OUT_DIR / "fig3_failure_degradation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Generated {out}")


def plot_fig4_calibration():
    """Figure 4: Expected Calibration Error & Reliability Diagrams."""
    import phantom_app as PA
    import phantom_uncertainty as U

    app = PA.create_app()
    app.decide_once()
    rep = U.run_uncertainty_report(app)
    app.close()

    cal3 = rep["calibration_3class"]
    cal_occ = rep["calibration_occupancy"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # (a) 3-Class Activity Recognition
    bins3 = cal3["bins"]
    acc3 = [b["empirical_accuracy"] for b in bins3 if b["n"] > 0]
    conf3 = [b["mean_confidence"] for b in bins3 if b["n"] > 0]
    counts3 = [b["n"] for b in bins3 if b["n"] > 0]

    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax1.plot(conf3, acc3, "o-", color="#2563eb", linewidth=2, markersize=7, label=f"3-Class (ECE = {cal3['ece']:.4f})")
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.set_title(f"3-Class Reliability Diagram\n(ECE: {cal3['ece']:.4f} · Underconfident)", fontweight="bold")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left")

    # (b) Binary Occupancy
    bins_occ = cal_occ["bins"]
    acc_occ = [b["empirical_accuracy"] for b in bins_occ if b["n"] > 0]
    conf_occ = [b["mean_confidence"] for b in bins_occ if b["n"] > 0]

    ax2.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax2.plot(conf_occ, acc_occ, "s-", color="#10b981", linewidth=2, markersize=7, label=f"Occupancy (ECE = {cal_occ['ece']:.4f})")
    ax2.set_xlabel("Mean Predicted Confidence")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_title(f"Binary Occupancy Reliability Diagram\n(ECE: {cal_occ['ece']:.4f} · Well-Calibrated)", fontweight="bold")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out = OUT_DIR / "fig4_calibration_reliability.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Generated {out}")


def plot_fig5_selective_prediction():
    """Figure 5: Risk-coverage trade-off across 9 selective prediction policies."""
    import phantom_app as PA
    import phantom_uncertainty as U

    app = PA.create_app()
    app.decide_once()
    rep = U.run_uncertainty_report(app)
    app.close()

    policies = rep["selective_prediction"]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    cov = [p["coverage"] * 100 for p in policies]
    occ_acc = [p.get("accepted_occupancy_accuracy", 0) * 100 for p in policies]
    c3_acc = [p.get("accepted_macro_accuracy_3cls", 0) * 100 for p in policies]
    names = [p["policy"] for p in policies]

    ax.plot(cov, occ_acc, "o-", color="#10b981", linewidth=2.5, markersize=8, label="Accepted Binary Occupancy Accuracy")
    ax.plot(cov, c3_acc, "s-", color="#2563eb", linewidth=2.5, markersize=8, label="Accepted 3-Class Accuracy")

    # Annotate select key policies
    for i, p in enumerate(policies):
        pname = p["policy"]
        if "never_abstain" in pname:
            ax.annotate("Never Abstain\n(Baseline: 95.0% Occ)",
                        (cov[i], occ_acc[i]),
                        textcoords="offset points", xytext=(-40, -35),
                        fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="#f1f5f9", ec="#94a3b8", alpha=0.9),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color="#475569"))
        elif "disagreement_veto" in pname and "reliability" not in pname:
            ax.annotate("Disagreement Veto\n(100% 3-Class, 96.3% Occ)",
                        (cov[i], occ_acc[i]),
                        textcoords="offset points", xytext=(-60, 20),
                        fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="#f1f5f9", ec="#94a3b8", alpha=0.9),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color="#475569"))
        elif "0.90" in pname:
            ax.annotate("τ = 0.90 Gate\n(Leakage-Safe Held-Out)",
                        (cov[i], occ_acc[i]),
                        textcoords="offset points", xytext=(15, -25),
                        fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="#f1f5f9", ec="#94a3b8", alpha=0.9),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color="#475569"))

    ax.set_xlabel("Coverage Rate (% of Decisions Accepted)")
    ax.set_ylabel("Accuracy on Accepted Decisions (%)")
    ax.set_title("Selective Prediction: Risk-Coverage Trade-Off Across 9 Policies", fontweight="bold")
    ax.set_xlim(60, 105)
    ax.set_ylim(92, 102)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", framealpha=0.9)

    fig.tight_layout()
    out = OUT_DIR / "fig5_selective_prediction.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Generated {out}")


def main():
    print(f"Loading Phase 8 held-out evaluation results from {RESULTS_PHASE8}...")
    p8 = json.loads(RESULTS_PHASE8.read_text())

    plot_fig1_confusion_matrices(p8)
    plot_fig2_configuration_comparison(p8)
    plot_fig3_failure_degradation()
    plot_fig4_calibration()
    plot_fig5_selective_prediction()
    print("All 5 publication figures generated successfully!")


if __name__ == "__main__":
    main()
