"""Model / report_results.py - final numbers from the saved 30-seed runs."""

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

#Experiments
RUNS = {
    "All except wind: 53 channels": ("seed_runs_53ch_bs32_ep10", "53_channels"),
    "SCADA + structural: 38 channels": ("seed_runs_38ch_bs32_ep10", "38_channels"),
    "SCADA only: 10 channels": ("seed_runs_10ch_scada_bs32_ep10", "scada_only"),
    "Dias subset: 6 channels": ("seed_runs_6ch_Dias_bs32_ep10", "dias_6"),
    "TwrBsMxt only: 1 channel": ("seed_runs_TwrBsMxt_bs_32_ep10", "twrbsmxt"),
    "TwrBsMxt + YawBrFyp: 2 channels": ("seed_runs_TwrBsMxt_YawBrFyp_bs_32_ep10", "twrbsmxt_yawbrfyp"),
}

results_dir = Path(config.RESULTS_DIR)
angles = [str(y) for y in config.YAW_CLASSES]
metrics = {"accuracy": "test_accuracy", "precision": "macro_precision", "recall": "macro_recall"}

def make_cf(percent, short):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(angles)))
    ax.set_xticklabels(angles)
    ax.set_yticks(range(len(angles)))
    ax.set_yticklabels(angles)
    ax.set_xlabel("Predicted yaw angle (deg)")
    ax.set_ylabel("Actual yaw angle (deg)")
    for i in range(len(angles)):
        for j in range(len(angles)):
            colour = "white" if percent[i, j] > 50 else "black"
            ax.text(j, i, f"{percent[i, j]:.2f}", ha="center", va="center", color=colour, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / f"cf_{short}.png", dpi=150)
    plt.close(fig)

def main():
    summary = []

    for label, (name, short) in RUNS.items():
        csv_path = results_dir / f"{name}.csv"
        json_path = results_dir / f"{name}_confusion.json"
        if not csv_path.exists() or not json_path.exists():
            print(f"{label}: {name} not found\n")
            continue
        lines = []

        table = pd.read_csv(csv_path)
        matrices = json.loads(json_path.read_text())
        total = np.sum([np.array(m) for m in matrices.values()], axis=0)
        percent = total / total.sum(axis=1, keepdims=True) * 100
        recall = np.diag(total) / total.sum(axis=1) * 100
        precision = np.diag(total) / total.sum(axis=0) * 100

        lines.append(f"{label}")
        lines.append(f"{len(table)} seeds, batch size 32, 10 epochs\n")
        row = {"run": label, "seeds": len(table)}
        for metric, column in metrics.items():
            mean, std = table[column].mean() * 100, table[column].std() * 100
            row[f"{metric}_mean"] = round(mean, 2)
            row[f"{metric}_std"] = round(std, 2)
            values = table[column] * 100
            low, high = stats.t.interval(0.95, len(values) - 1, loc=mean, scale=stats.sem(values))
            lines.append(f"{metric + ':':<11}{mean:6.2f} +/- {std:5.2f}"
                         f"      min {values.min():6.2f}"
                         f"      max {values.max():6.2f}"
                         f"      95% CI {low:6.2f} to {min(high, 100):6.2f}")
        summary.append(row)

        # Hypothesis test (t-test) for all experiments
        accuracy = table["test_accuracy"]
        tests = [(1 / len(config.YAW_CLASSES), "accuracy is above chance (20%) for "),
                 (0.90, "accuracy is above 90%")]
        for threshold, hypothesis in tests:
            result = stats.ttest_1samp(accuracy, threshold, alternative="greater")
            p_text = "p < 0.001" if result.pvalue < 0.001 else f"p = {result.pvalue:.3f}"
            decision = "reject the null" if result.pvalue < 0.05 else "fail to reject the null"
            lines.append(f"\nhypothesis: {hypothesis}")
            lines.append(f"t = {result.statistic:.2f}, df = {len(accuracy) - 1}, {p_text}, {decision}")

        lines.append("\nper yaw angle:")
        per_angle = pd.DataFrame({"angle": angles, "precision": precision, "recall": recall})
        lines.append(per_angle.round(2).to_string(index=False))
        lines.append("\naverage confusion matrix per seed (rows = actual, columns = predicted):")
        lines.append(pd.DataFrame(total / len(matrices), index=angles, columns=angles).round(1).to_string())
        lines.append("\nconfusion matrix, row percent:")
        lines.append(pd.DataFrame(percent, index=angles, columns=angles).round(2).to_string())
        make_cf(percent, short)

        text = "\n".join(lines)
        print(text + "\n")
        (results_dir / f"results_{short}.txt").write_text(text + "\n")


    if summary:
        pd.DataFrame(summary).to_csv(results_dir / "final_results_summary.csv", index=False)


if __name__ == "__main__":
    main()