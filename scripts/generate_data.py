"""Step 1: write the SAMPLE DATA.

A local model turns the hand-written seeds in data/scenarios.py into realistic emails, then writes a model
reply for each training email (the "teacher" answers the fine-tune learns from). Two other models then sort
every email; emails where both disagree with the intended category are set aside for a person to check.

Output: data/emails.jsonl (all emails), data/train|val|test.jsonl. All people and details are invented.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

from scenarios import SCENARIOS, STYLES  # noqa: E402
from triage import config, llm, task  # noqa: E402

FIRST = ["Dana", "Marcus", "Priya", "Tom", "Keisha", "Luis", "Ellen", "Sam", "Grace", "Omar", "Beth", "Wes",
         "Hannah", "Jorge", "Nina", "Carl", "Tasha", "Raj", "Molly", "Dewayne"]
LAST = ["Alder", "Brooks", "Castillo", "Dunn", "Ellery", "Fenn", "Garza", "Holt", "Ibarra", "Jessup", "Kerr",
        "Lowe", "Marsh", "Nolan", "Ortiz", "Pruitt", "Quinlan", "Reyes", "Sutter", "Tate"]
STREETS = ["Maple Ridge Dr", "Old Mill Rd", "Cedar Hollow Ln", "Lakeview Ct", "Pine Bluff Ave", "Hickory St"]

WRITE_EMAIL = """You write realistic SAMPLE emails for testing a plumbing company's email sorter.
The company is {company}. Write ONE email to its front desk.

Situation: {scenario}
Writing style: {style}
Sender (made up): {name}{extra}

Rules: no real people, companies, phone numbers or web links (use example.com for any link). Don't name the
category or say it is a test. Return JSON: {{"subject": "...", "body": "..."}}"""

WRITE_REPLY = """You work the front desk at {company}.
{policy}

This email was sorted as: {category}

Email:
{email}

Write the reply the front desk should send (empty string for spam). Return JSON: {{"reply": "..."}}"""

SORT = """Sort this email sent to a plumbing company's front desk into exactly one category.
{cats}

Email:
{email}

Return JSON: {{"category": "..."}}"""


def sender(rng):
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    extra = ""
    if rng.random() < 0.5:
        extra += f", address {rng.randint(100, 9899)} {rng.choice(STREETS)} (made up)"
    if rng.random() < 0.5:
        extra += f", phone 555-01{rng.randint(10, 99)}"
    return name, extra


def ask_json(model, prompt, key, temperature):
    for attempt in range(3):
        text, _ = llm.chat(model, [{"role": "user", "content": prompt}], temperature=temperature,
                           num_predict=900, fmt="json")
        try:
            data = json.loads(text)
            if isinstance(data.get(key), str):
                return data
        except ValueError:
            pass
    raise RuntimeError(f"{model} never returned valid JSON with {key!r}")


def teacher_reply(r):
    """Ask the teacher for a reply; if it breaks a front-desk rule, show it the problems and ask again."""
    prompt = WRITE_REPLY.format(company=task.COMPANY, policy=task.REPLY_POLICY, category=r["category"],
                                email=r["email"])
    reply, problems = "", []
    for _ in range(3):
        extra = ("" if not problems else "\n\nYour last reply broke these rules, fix them:\n- "
                 + "\n- ".join(problems) + "\nLast reply:\n" + reply)
        reply = ask_json(config.TEACHER, prompt + extra, "reply", 0.3)["reply"].strip()
        problems = task.reply_checks(r["category"], r["email"], reply)
        if not problems:
            break
    return reply, problems


def write_replies(rows):
    for r in rows:
        if r["category"] == "spam":
            r["reply"] = ""
            continue
        r["reply"], problems = teacher_reply(r)
        r["reply_problems"] = problems
        print("reply", r["id"], "ok" if not problems else problems, flush=True)


def repair_replies():
    """Re-ask the teacher only for saved train/val replies that break a rule (no new emails)."""
    for name in ("train", "val"):
        path = config.DATA / f"{name}.jsonl"
        lines = open(path, encoding="utf-8").read().splitlines()
        note, rows = lines[0], [json.loads(x) for x in lines[1:]]
        bad = [r for r in rows if r["category"] != "spam" and task.reply_checks(r["category"], r["email"], r["reply"])]
        write_replies(bad)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(note + "\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        left = sum(bool(r.get("reply_problems")) for r in bad)
        print(f"{name}: re-asked {len(bad)}, still breaking a rule: {left}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=60)
    ap.add_argument("--repair-replies", action="store_true", help="only re-ask for rule-breaking saved replies")
    a = ap.parse_args()
    llm.gpu_check()
    if a.repair_replies:
        return repair_replies()
    rng = random.Random(config.SEED)
    config.DATA.mkdir(exist_ok=True)
    rows = []
    for cat, seeds in SCENARIOS.items():
        for i in range(a.per_category):
            seed = seeds[i % len(seeds)]
            style = rng.choice(STYLES)
            name, extra = sender(rng)
            mail = ask_json(config.TEACHER, WRITE_EMAIL.format(company=task.COMPANY, scenario=seed, style=style,
                                                                name=name, extra=extra), "body", 0.9)
            email = f"Subject: {mail.get('subject', '').strip()}\n\n{mail['body'].strip()}"
            rows.append({"id": f"{cat[:2]}{i:03d}", "category": cat, "seed": seed, "style": style,
                         "tricky": seeds.index(seed) >= len(seeds) - 3, "email": email})
            print(f"{len(rows):4d} {cat:14s} {seed[:60]}", flush=True)

    # Two different models sort every email; disagreement with the intended category gets flagged.
    cats = "\n".join(f"- {c}: {task.CATEGORY_HELP[c]}" for c in task.CATEGORIES)
    # One model at a time, so the GPU isn't swapping models on every email.
    for r in rows:
        r["check_votes"] = []
    for m in (config.TEACHER, config.JUDGE):
        for r in rows:
            got = ask_json(m, SORT.format(cats=cats, email=r["email"]), "category", 0.0)["category"]
            r["check_votes"].append(task.normalize_category(got))
        print("sorted by", m, flush=True)
    for r in rows:
        r["flagged"] = all(v != r["category"] for v in r["check_votes"])
    flagged = [r for r in rows if r["flagged"]]
    print(f"\n{len(flagged)} emails flagged (both checkers disagreed with the intended category)")

    # Split per category: about 50% train, 17% val, 33% test. Two whole seed situations per category (one
    # ordinary, one tricky) appear only in the test set, so part of the test is situations no system was tuned
    # or trained on. Flagged emails are kept out of the test set.
    split = {"train": [], "val": [], "test": []}
    for cat, seeds in SCENARIOS.items():
        held = {seeds[2], seeds[-1]}
        mine = [r for r in rows if r["category"] == cat]
        for r in mine:
            r["unseen_kind"] = r["seed"] in held
        rng.shuffle(mine)
        mine.sort(key=lambda r: (not r["unseen_kind"], r["flagged"]))   # held-out first, then clean ones
        n = len(mine)
        n_test, n_val = round(n / 3), round(n / 6)
        test = [r for r in mine if r["unseen_kind"]]
        others = [r for r in mine if not r["unseen_kind"]]
        test += others[:max(0, n_test - len(test))]
        others = [r for r in others if r not in test]
        split["test"] += test
        split["val"] += others[:n_val]
        split["train"] += others[n_val:]

    # Teacher replies for the training emails only: what the fine-tune learns to write.
    write_replies(split["train"] + split["val"])

    note = {"_note": "SAMPLE DATA: every email, name, address and number here is made up by a language model."}
    for name, items in [("emails", rows)] + list(split.items()):
        with open(config.DATA / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(note) + "\n")
            for r in sorted(items, key=lambda r: r["id"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, items in split.items():
        print(name, len(items), dict(Counter(r["category"] for r in items)))


if __name__ == "__main__":
    main()
