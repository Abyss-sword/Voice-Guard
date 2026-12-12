"""Freeze the course handoff facts and draw standalone scientific figures."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vguard.run_state import file_sha256, write_json


def main():
    source = ROOT / "docs/evidence/2026-11-09-discriminant-blend/analysis.json"
    study = json.loads(source.read_text(encoding="utf-8"))
    split = study["splits"]["validation"]
    profiles = split["profiles"]
    baseline = profiles["native_emb_snr20"]["all"]
    candidate = profiles["lda_blend50"]["all"]
    paired = split["paired_comparisons"]["lda_blend50"]
    assert baseline["paper_full_screen"]["denominator"] == candidate["paper_full_screen"]["denominator"] == 23
    assert baseline["strict_joint"]["denominator"] == candidate["strict_joint"]["denominator"] == 69
    assert (baseline["paper_full_screen"]["successes"], candidate["paper_full_screen"]["successes"]) == (14, 15)
    facts = {"date": "2026-11-28", "group": "尚未分配", "method_id": "group_a036_voice_guard",
             "members": [{"name": "石锐杰", "student_last4": "2665", "leader": True,
                          "contribution": "负责华为云部署与系统接入，参与算法复现和实验验证。"},
                         {"name": "张书瑞", "student_last4": "1984", "leader": False,
                          "contribution": "负责论文阅读与方法理解，参与算法复现和实验分析。"}],
             "url": "https://121.36.97.231/#/methods/group_a036_voice_guard",
             "baseline": baseline, "candidate": candidate, "paired": paired,
             "source_sha256": file_sha256(source),
             "online_methods": ["vg", "vg-projected"],
             "offline_candidate": "lda_blend50"}
    for member in facts["members"]:
        assert len(member["contribution"]) <= 50
    dest = ROOT / "docs/evidence/2026-11-28-submission"
    write_json(dest / "facts.json", facts)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out = ROOT / "docs/figures/final-2026-11-28"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    metrics = ["paper_full_screen", "strict_joint"]
    fig, ax = plt.subplots(figsize=(10.4, 4.2), constrained_layout=True)
    positions = np.arange(2)
    for offset, rows, color, label in [(-.18, baseline, "#8494A6", "Paired baseline"),
                                      (.18, candidate, "#217A78", "Fixed 50% blend")]:
        values = [rows[key]["rate"] * 100 for key in metrics]
        bars = ax.bar(positions + offset, values, .34, color=color, label=label)
        for rect, key in zip(bars, metrics):
            row = rows[key]
            ax.text(rect.get_x() + rect.get_width()/2, rect.get_height()+1.5,
                    f"{row['successes']}/{row['denominator']} ({row['rate']:.1%})", ha="center", fontsize=12)
    ax.set_xticks(positions, ["Full joint endpoint", "Strict identity endpoint"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Success among eligible clean controls (%)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    fig.savefig(out / "independent-comparison.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.4, 3.5), constrained_layout=True)
    for y, key in enumerate(metrics):
        value = 100 * (candidate[key]["rate"] - baseline[key]["rate"])
        low, high = [100*v for v in paired["intervals"][key]["paired_difference_95"]]
        ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt="o", color="#217A78", capsize=6, linewidth=2)
        ax.text(26.5, y, f"{value:+.2f} pp\n95% [{low:.2f}, {high:.2f}]", va="center", fontsize=11)
    ax.axvline(0, color="#9B3D4D", linestyle="--", linewidth=1)
    ax.set_yticks([0, 1], ["Full joint", "Strict identity"])
    ax.invert_yaxis()
    ax.set_xlim(-20, 44)
    ax.set_ylim(1.6, -.6)
    ax.set_xlabel("Paired difference in percentage points, 50% blend minus baseline")
    fig.savefig(out / "paired-uncertainty.png", dpi=200)
    plt.close(fig)
    print(dest / "facts.json")


if __name__ == "__main__":
    main()
