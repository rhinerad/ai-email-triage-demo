"""Step 2: prompt tuning with DSPy GEPA.

GEPA runs the small model on training emails, shows a bigger model what went wrong (in plain words, from the
metric below), and lets it rewrite the instructions. It keeps the versions that score best on the
validation emails. The test emails are never shown to it.

Output: results/gepa_instructions.txt (the tuned prompt) and results/gepa_log.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dspy  # noqa: E402

from triage import config, data, llm, task  # noqa: E402


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Score 0-1: 0.6 for the right category, 0.4 for a reply that follows the office rules.
    The feedback text is what GEPA's reflection model reads."""
    cat = task.normalize_category(getattr(pred, "category", ""))
    reply = (getattr(pred, "reply", "") or "").strip()
    if reply.lower() in ('""', "''", "none", "n/a"):
        reply = ""
    notes = []
    score = 0.0
    if cat == gold.category:
        score += 0.6
    else:
        notes.append(f"Wrong category: answered {cat or repr(getattr(pred, 'category', ''))}, "
                     f"the right answer is {gold.category}.")
    problems = task.reply_checks(gold.category, gold.email, reply)
    score += 0.4 * max(0.0, 1 - 0.34 * len(problems))
    notes += [f"Reply problem: {p}." for p in problems]
    if gold.category != "spam" and gold.reply:
        notes.append("A good reply would be close to: " + gold.reply[:400])
    return dspy.Prediction(score=round(score, 3), feedback=" ".join(notes) or "Correct, and the reply follows the rules.")


def main():
    llm.gpu_check()
    student = llm.dspy_lm(config.STUDENT)
    reflection = llm.dspy_lm(config.TEACHER, temperature=1.0, max_tokens=4000)
    dspy.configure(lm=student, adapter=dspy.ChatAdapter())
    train, val = data.examples("train"), data.examples("val")
    optimizer = dspy.GEPA(metric=metric, auto="light", reflection_lm=reflection, num_threads=1,
                          track_stats=True, seed=config.SEED)
    tuned = optimizer.compile(task.make_program(), trainset=train, valset=val)
    instructions = tuned.signature.instructions
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "gepa_instructions.txt").write_text(instructions, encoding="utf-8", newline="\n")
    r = tuned.detailed_results
    log = {"student": config.STUDENT, "reflection_model": config.TEACHER, "budget": "auto=light",
           "train_emails": len(train), "val_emails": len(val),
           "val_scores_per_candidate": list(r.val_aggregate_scores),
           "best_candidate": r.best_idx, "metric_calls": r.total_metric_calls}
    (config.RESULTS / "gepa_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(log, indent=2))
    print("\nTuned instructions:\n" + instructions)


if __name__ == "__main__":
    main()
