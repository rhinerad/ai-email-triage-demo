"""Load the SAMPLE DATA splits."""
import json

import dspy

from . import config


def load(split):
    rows = []
    with open(config.DATA / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "_note" not in r:
                rows.append(r)
    return rows


def examples(split):
    """DSPy examples: email in, category (and the teacher's reply, where there is one) out."""
    return [dspy.Example(email=r["email"], category=r["category"], reply=r.get("reply", ""), id=r["id"])
            .with_inputs("email") for r in load(split)]
