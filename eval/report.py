"""Turn eval/metrics.json into a markdown table (for the README) and a bar chart PNG.

Run:  python -m eval.report
"""

import json

import matplotlib

matplotlib.use("Agg")  # render to file, no window
import matplotlib.pyplot as plt  # noqa: E402

from deskmate.config import ROOT  # noqa: E402

METRICS = ROOT / "eval" / "metrics.json"
CHART = ROOT / "docs" / "screenshots" / "04-eval.png"


def fmt(value, pct=False):
    if value is None:
        return "—"
    return f"{value * 100:.0f}%" if pct else f"{value}"


def markdown_table(metrics: dict) -> str:
    lines = [
        "| Provider | Model | Prompt | Keyword recall | Citation acc. | Refusals | Judge correct. (1-5) | Judge grounded. (1-5) "
        "| Out-of-scope refused | p50 latency |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    ok_first = sorted(metrics["runs"], key=lambda r: (r["status"] != "ok", r["provider"], r.get("prompt") or ""))
    for r in ok_first:
        if r["status"] != "ok":
            lines.append(f"| {r['provider']} | — | — | not run | not run | not run | not run | not run | not run | not run |")
            continue
        lines.append(
            f"| {r['provider']} | {r['model']} | {r['prompt']} | {fmt(r['keyword_recall'], True)} | "
            f"{fmt(r['citation_accuracy'], True)} | {fmt(r['refusal_rate'], True)} | {fmt(r['judge_correctness'])} | "
            f"{fmt(r['judge_groundedness'])} | {fmt(r.get('out_of_scope_refusal_rate'), True)} | {r['latency_ms_p50'] / 1000:.1f}s |"
        )
    return "\n".join(lines)


def chart(metrics: dict) -> None:
    runs = sorted((r for r in metrics["runs"] if r["status"] == "ok"), key=lambda r: (r["provider"], r["prompt"]))
    labels = [f"{r['provider']}\n{r['prompt']}" for r in runs]
    series = {
        "keyword recall": [r["keyword_recall"] for r in runs],
        "citation accuracy": [r["citation_accuracy"] for r in runs],
        "judge correctness / 5": [(r["judge_correctness"] or 0) / 5 for r in runs],
        "judge groundedness / 5": [(r["judge_groundedness"] or 0) / 5 for r in runs],
    }
    colors = ["#2a78d6", "#1fa37a", "#e0902f", "#8a63d2"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 1]})
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        xs = [x + i * width for x in range(len(runs))]
        ax.bar(xs, values, width, label=name, color=colors[i])
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(runs))], labels)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Answer quality ({metrics['questions']} hand-written questions)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ret = metrics["retrieval"]
    keys = ["hit@1", "hit@3", "hit@5", "mrr"]
    ax2.bar(keys, [ret[k] for k in keys], color="#2a78d6")
    for x, k in enumerate(keys):
        ax2.text(x, ret[k] + 0.02, f"{ret[k]:.2f}", ha="center", fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_title(f"Retrieval ({metrics['embedder'].split('/')[-1]})")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, dpi=110)


if __name__ == "__main__":
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    table = markdown_table(data)
    (ROOT / "eval" / "metrics_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    chart(data)
    print(f"chart -> {CHART}")
