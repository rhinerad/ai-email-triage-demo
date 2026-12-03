"""Try it on emails: python demo.py [--system gepa|lora|baseline] [email.txt ...]

The model is loaded first and that time is shown on its own line. With no file, it reads the email from the keyboard (finish with an empty line twice).
"""
import argparse
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dspy  # noqa: E402

from triage import config, llm, task  # noqa: E402

PICK = {"baseline": (config.STUDENT, None), "lora": (config.LORA_MODEL, None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="gepa", choices=["baseline", "gepa", "lora"])
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.system == "gepa":
        model, instr = config.STUDENT, (config.RESULTS / "gepa_instructions.txt").read_text(encoding="utf-8")
    else:
        model, instr = PICK[a.system]
    t0 = time.perf_counter()
    llm.chat(model, [{"role": "user", "content": "hi"}], num_predict=1)   # load the model once
    print(f"Model loaded ({time.perf_counter() - t0:.1f} s)")
    for f in a.files or [None]:
        email = Path(f).read_text(encoding="utf-8") if f else read_keyboard()
        if f:
            print("\n" + "-" * 88 + "\n" + email.strip())
        run(model, instr, email, a.system)


def read_keyboard():
    print("Paste an email, then press Enter twice:")
    lines, blanks = [], 0
    for line in sys.stdin:
        blanks = blanks + 1 if not line.strip() else 0
        if blanks >= 2:
            break
        lines.append(line.rstrip("\n"))
    return "\n".join(lines).strip()


def run(model, instr, email, system):
    with dspy.context(lm=llm.dspy_lm(model), adapter=dspy.ChatAdapter()):
        t0 = time.perf_counter()
        p = task.make_program(instr)(email=email)
        secs = time.perf_counter() - t0
    cat = task.normalize_category(p.category) or p.category
    print(f"\nPile:  {cat}   ({secs:.1f} s, {system})")
    reply = (p.reply or "").strip()
    print("Reply:" if reply else "Reply: (none: spam is not answered)")
    for para in reply.splitlines():
        print(textwrap.fill(para, 88, initial_indent="  ", subsequent_indent="  ") if para else "")


if __name__ == "__main__":
    main()
