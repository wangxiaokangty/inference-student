"""从教师驱动的正式样本生成中位数和最小、最大值。"""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def load(name):
    data = json.loads(Path(f"results/03-{name}.json").read_text())
    assert data["schema_version"] == 2 and data["status"] == "completed"
    assert data["config"]["repeats"] == 3
    return data


def plot(name, title, groups, n):
    fig, ax = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
    for (label, samples), offset, color in zip(groups.items(), [-.16, .16], ["#526884", "#008475"]):
        for i, values in enumerate(samples):
            assert len(values) == n
            lo, mid, hi = min(values), median(values), max(values)
            print(name, labels[i], label, f"{mid:.2f} [{lo:.2f}, {hi:.2f}]")
            ax.barh(i + offset, mid, .26, color=color, label=label if not i else None)
            ax.errorbar(mid, i + offset, xerr=[[mid-lo], [hi-mid]], fmt="none",
                        ecolor="#1b283b", capsize=3, lw=1.1)
            ax.annotate(f"{mid:.2f}", (hi, i + offset), (5, 0), textcoords="offset points",
                        va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, ax.get_xlim()[1] * 1.11)
    ax.set_xlabel(f"{title} (ms)   /   median and range, n = {n}")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7ea")
    fig.savefig(f"analysis/{name}.png", dpi=200)
    plt.close(fig)


local = load("local")
cases = local["cases"]
labels = [f"{c['prefix_length']}  {'hot' if c['id'].endswith('shared') else 'cold'}" for c in cases]
for stage in ("prefill", "first_token"):
    for c in cases:
        for a, b in zip(c["full_" + stage], c["cached_" + stage], strict=True):
            assert a["request_id"] == b["request_id"] and a["suffix"] == b["suffix"]
            assert b["reused_tokens"] + b["forwarded_tokens"] == c["prompt_tokens"]
    plot(stage, stage.replace("_", " ").title(), {
        path: [[row["wall_ms"] for row in c[path + "_" + stage]] for c in cases]
        for path in ("full", "cached")
    }, 3)
