"""Step 7: the scoreboard (results/scoreboard.md + .json) and the chart (docs/scoreboard.png).

Every number comes from the saved prediction and judge files. Nothing is typed in by hand.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from triage import config  # noqa: E402

LABELS = {"baseline": "Plain small model", "gepa": "Prompt-tuned (GEPA)", "lora": "Fine-tuned (LoRA)",
          "reference": "Big model (reference)"}
COLORS = {"baseline": "#a8a8a8", "gepa": "#257de0", "lora": "#f47230", "reference": "#00b894"}


def load(name):
    p = config.RESULTS / name
    return [json.loads(line) for line in open(p, encoding="utf-8")] if p.exists() else None


def summarize(system):
    preds = load(f"predictions-{system}.jsonl")
    if not preds:
        return None
    judged = {j["id"]: j["score"] for j in (load(f"judged-{system}.jsonl") or [])}
    real = [p for p in preds if p["gold"] != "spam"]
    urgent = [p for p in preds if p["gold"] == "urgent_job"]
    tricky = [p for p in preds if p["tricky"]]
    unseen = [p for p in preds if p.get("unseen")]
    pct = lambda n, d: round(100 * n / d, 1) if d else None  # noqa: E731
    s = {
        "emails": len(preds),
        "category_accuracy": pct(sum(p["pred"] == p["gold"] for p in preds), len(preds)),
        "tricky_accuracy": pct(sum(p["pred"] == p["gold"] for p in tricky), len(tricky)),
        "tricky_emails": len(tricky),
        "unseen_accuracy": pct(sum(p["pred"] == p["gold"] for p in unseen), len(unseen)),
        "unseen_emails": len(unseen),
        "urgent_missed": sum(p["pred"] != "urgent_job" for p in urgent),
        "urgent_emails": len(urgent),
        "spam_answered": sum(p["gold"] == "spam" and bool(p["reply"]) for p in preds),
        "customers_unanswered": sum(not p["reply"] for p in real),
        "replies_pass_rules": pct(sum(not p["problems"] for p in real), len(real)),
        "unparseable": sum(not p["parsed"] for p in preds),
        "median_seconds": round(statistics.median(p["seconds"] for p in preds), 2),
    }
    if judged:
        scores = [judged[p["id"]] for p in real if p["id"] in judged]
        s["judge_mean"] = round(statistics.mean(scores), 2)
        s["ready_to_send"] = pct(sum(x >= 4 for x in scores), len(scores))
    return s


def chart(board, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = [s for s in LABELS if s in board]
    panels = [("Sorted into the right pile", "category_accuracy", "% of test emails, higher is better", "%"),
              ("Replies ready to send", "ready_to_send", "% the judge scored 4 or 5, higher is better", "%"),
              ("Seconds per email", "median_seconds", "median on one RTX-class GPU, lower is better", "s")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), dpi=200)
    for ax, (title, key, sub, unit) in zip(axes, panels):
        vals = [board[s].get(key) for s in systems]
        xs = range(len(systems))
        bars = ax.bar(xs, [v or 0 for v in vals], width=0.68, color=[COLORS[s] for s in systems],
                      edgecolor="white", linewidth=2)
        top = 100 if unit == "%" else max(v or 0 for v in vals) * 1.25
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02,
                        f"{v:g}{'%' if unit == '%' else ' s'}", ha="center", va="bottom", fontsize=11,
                        fontweight="bold", color="#191919")
        ax.set_ylim(0, top)
        ax.set_xticks(list(xs), [LABELS[s].replace(" (", "\n(").replace("Plain small model", "Plain small\nmodel") for s in systems], fontsize=8.5, color="#444")
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0, labelsize=8.5)
        ax.set_title(title + "\n", loc="left", fontsize=12, fontweight="bold", color="#191919")
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=8.5, color="#666")
    n = board[systems[0]]["emails"]
    fig.suptitle(f"Front-desk email triage: {n} held-out sample emails", x=0.012, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.text(0.012, 0.015, "Sample data written by a language model. Same test emails for every system; "
             "none were used for tuning.", fontsize=8.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")


def main():
    board = {s: v for s in LABELS if (v := summarize(s))}
    (config.RESULTS / "scoreboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8", newline="\n")
    rows = [("Sorted into the right pile", "category_accuracy", "%"),
            ("...on the tricky emails", "tricky_accuracy", "%"),
            ("...on situations never seen in tuning", "unseen_accuracy", "%"),
            ("Urgent jobs missed", "urgent_missed", "of {urgent_emails}"),
            ("Replies ready to send (judge 4-5)", "ready_to_send", "%"),
            ("Average judge score (1-5)", "judge_mean", ""),
            ("Replies that pass the office rules", "replies_pass_rules", "%"),
            ("Spam that got a reply", "spam_answered", ""),
            ("Answers the script couldn't read", "unparseable", ""),
            ("Seconds per email (median)", "median_seconds", "s")]
    systems = list(board)
    md = ["| | " + " | ".join(LABELS[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for label, key, unit in rows:
        cells = []
        for s in systems:
            v = board[s].get(key)
            u = unit.format(**board[s]) if "{" in unit else unit
            cells.append("n/a" if v is None else f"{v:g}{'%' if u == '%' else (' ' + u if u else '')}")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    (config.RESULTS / "scoreboard.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    chart(board, config.ROOT / "docs" / "scoreboard.png")


if __name__ == "__main__":
    main()
