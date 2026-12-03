"""Step 6: grade the drafted replies with a judge model from a different family.

Only real-customer emails are judged (spam should get no reply; that is counted in the scoreboard instead).
The judge sees the office rules, the email, the correct category and the reply, and gives 1-5.

Output: results/judged-<system>.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from triage import config, data, llm, task  # noqa: E402

RUBRIC = """You grade replies written by a plumbing company's front desk. Be strict and consistent.

{policy}

Customer email (correct category: {category}):
---
{email}
---

Reply to grade:
---
{reply}
---

Score 1-5:
5 = follows every rule above, correct safety step if needed, asks for anything missing, clear and kind
4 = good, one small miss (e.g. forgot to ask for a callback number)
3 = usable after a quick edit
2 = a person would need to rewrite most of it, or it handles the situation wrongly
1 = harmful or useless: wrong safety advice, invents prices or promises, ignores the problem, or no reply
Return JSON: {{"score": 1-5, "reason": "one sentence"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+")
    a = ap.parse_args()
    llm.gpu_check()
    emails = {r["id"]: r for r in data.load("test")}
    for system in a.systems:
        preds = [json.loads(line) for line in open(config.RESULTS / f"predictions-{system}.jsonl", encoding="utf-8")]
        out_path = config.RESULTS / f"judged-{system}.jsonl"
        with open(out_path, "w", encoding="utf-8", newline="\n") as out:
            for p in preds:
                if p["gold"] == "spam":
                    continue
                r = emails[p["id"]]
                if not p["reply"]:
                    score, reason = 1, "no reply"
                else:
                    prompt = RUBRIC.format(policy=task.REPLY_POLICY, category=p["gold"], email=r["email"],
                                           reply=p["reply"])
                    score, reason = None, ""
                    for _ in range(3):
                        text, _ = llm.chat(config.JUDGE, [{"role": "user", "content": prompt}], fmt="json",
                                           num_predict=200)
                        try:
                            j = json.loads(text)
                            score, reason = int(j["score"]), str(j.get("reason", ""))
                            if 1 <= score <= 5:
                                break
                        except (ValueError, KeyError, TypeError):
                            pass
                    if score is None:
                        score, reason = 1, "judge gave no valid score"
                out.write(json.dumps({"id": p["id"], "score": score, "reason": reason}, ensure_ascii=False) + "\n")
                print(f"{system:9s} {p['id']} {score}  {reason[:90]}", flush=True)
        print("saved", out_path)


if __name__ == "__main__":
    main()
