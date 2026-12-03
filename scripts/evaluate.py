"""Step 3/5: run one system over the test emails and save every answer.

Systems:
  baseline   the small model with the plain instructions
  gepa       the small model with the prompt GEPA wrote (needs scripts/tune_prompt.py first)
  lora       the fine-tuned small model (needs scripts/train_lora.py first)
  reference  the big teacher model with the plain instructions, for comparison

Output: results/predictions-<system>.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dspy  # noqa: E402

from triage import config, data, llm, task  # noqa: E402

SYSTEMS = {
    "baseline": lambda: (config.STUDENT, None),
    "gepa": lambda: (config.STUDENT, (config.RESULTS / "gepa_instructions.txt").read_text(encoding="utf-8")),
    "lora": lambda: (config.LORA_MODEL, None),
    "reference": lambda: (config.TEACHER, None),
}


def run(system, split="test"):
    model, instructions = SYSTEMS[system]()
    program = task.make_program(instructions)
    lm = llm.dspy_lm(model)
    rows = data.load(split)
    config.RESULTS.mkdir(exist_ok=True)
    out_path = config.RESULTS / f"predictions-{system}.jsonl"
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        program(email=rows[0]["email"])                      # warm-up: load the model before timing
        with open(out_path, "w", encoding="utf-8", newline="\n") as out:
            for i, r in enumerate(rows, 1):
                t0 = time.perf_counter()
                try:
                    p = program(email=r["email"])
                    raw_cat, reply, ok = p.category, (p.reply or "").strip(), True
                except Exception as e:                          # a broken answer counts against the system
                    raw_cat, reply, ok = "", "", False
                    print(f"  {r['id']}: unparseable answer ({type(e).__name__})")
                secs = time.perf_counter() - t0
                cat = task.normalize_category(raw_cat)
                if reply.strip().lower() in ('""', "''", "none", "n/a", "(empty)", "[empty]"):
                    reply = ""
                rec = {"id": r["id"], "gold": r["category"], "tricky": r["tricky"], "unseen": r.get("unseen_kind", False), "pred": cat,
                       "raw_category": raw_cat, "reply": reply, "parsed": ok, "seconds": round(secs, 3),
                       "problems": task.reply_checks(r["category"], r["email"], reply)}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{i:3d}/{len(rows)} {system:9s} {r['category']:14s} -> {cat or '?':14s} {secs:5.1f}s",
                      flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=SYSTEMS)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    llm.gpu_check()
    print("saved", run(a.system, a.split))
