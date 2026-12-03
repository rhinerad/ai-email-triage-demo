# Front-desk email triage with a small local model

A demo of tuning a small AI model to do one office job: read the email that comes in to a plumbing company's front desk, put it in the right pile (**urgent job**, **quote request**, **billing**, **spam**), and draft a reply that follows the office's rules.

The model is **Qwen2.5 1.5B**. It is small enough to run on an ordinary office PC through [Ollama](https://ollama.com), so no email leaves the building. I compare three ways of using it against a model ten times its size, all on the same 80 test emails that none of them saw while being tuned.

> **Sample data.** The company ("Copperline Plumbing"), every email, name, address and phone number here was made up by a language model for this demo. Nothing comes from a real inbox.

![Scoreboard: sorted correctly, replies ready to send, seconds per email](docs/scoreboard.png)

## Results

80 held-out test emails, 20 per pile. Same emails for every system.

| | Plain small model | Prompt-tuned (GEPA) | Fine-tuned (LoRA) | Big model (reference) |
|---|---|---|---|---|
| Sorted into the right pile | 65% | 70% | **83.8%** | 85% |
| ...on the tricky emails (24) | 66.7% | 75% | 75% | 75% |
| ...on kinds of situation never seen in tuning (39) | 64.1% | 64.1% | 71.8% | 71.8% |
| Urgent jobs missed (of 20) | 7 | 6 | **2** | 1 |
| Replies ready to send (judge gave 4 or 5) | 13.3% | 20% | **81.7%** | 76.7% |
| Average judge score (1-5) | 2.25 | 2.38 | **4.38** | 3.9 |
| Replies that pass the office rules (code check) | 10% | 48.3% | **93.3%** | 51.7% |
| Spam that got a reply (of 20) | 18 | 18 | 11 | 11 |
| Seconds per email (median, model already loaded) | 0.24 | 0.28 | 0.24 | 1.07 |

The full table is in [results/scoreboard.md](results/scoreboard.md) and every prediction is in `results/`. The numbers are written by [scripts/scoreboard.py](scripts/scoreboard.py) from those files, not typed in.

**What this shows**

- **Fine-tuning made the small model about as good at sorting as the 14B model, and better at following the reply rules.** It went from missing 7 of 20 urgent jobs to missing 2, and still answers in about a quarter of a second.
- **Prompt tuning helped, but much less.** GEPA rewrote the instructions (the result is in [results/gepa_instructions.txt](results/gepa_instructions.txt)). That lifted rule-following from 10% to 48%, but a 1.5B model can only follow so much from instructions alone.
- **Spam is the weak spot for every system.** Even the best systems replied to 11 of the 20 test spam emails. Those are the tricky ones on purpose: fake invoices, fake "urgent" claims and sales pitches dressed up as customers. A real setup would need more spam examples or a separate spam filter in front.

![Demo: three sample emails sorted and answered by the fine-tuned model](docs/demo.gif)

## How it works

```mermaid
flowchart LR
    S["Hand-written situations<br/>(data/scenarios.py)"] --> G["qwen3:14b writes<br/>240 sample emails"]
    G --> C["Two models re-sort every email;<br/>emails both disagree on are flagged"]
    C --> SP["Split: 120 train / 40 val / 80 test<br/>(test never used for tuning)"]
    SP --> P["GEPA: rewrite the prompt<br/>using train + val"]
    SP --> R["qwen3:14b writes model replies;<br/>code checks the rules, retries"]
    R --> L["LoRA fine-tune of<br/>Qwen2.5 1.5B (Unsloth)"]
    P --> E["Score all systems<br/>on the 80 test emails"]
    L --> E
    E --> J["gemma4:12b grades the replies<br/>(different model family)"]
    J --> B["Scoreboard + chart"]
```

1. **Sample data** ([scripts/generate_data.py](scripts/generate_data.py)). A 14B model turns 50 hand-written situations into 240 emails in different writing styles. Some situations are tricky on purpose, like a "billing" email that is really phishing. Two models re-sort every email, and the 19 emails where both disagree with the intended pile are kept out of the test set.
2. **Split.** Per pile: about half for training, a sixth for checking during tuning, a third for the final test. Two whole situations per pile appear only in the test set, so part of the test is kinds of email no system was tuned on.
3. **Prompt tuning** ([scripts/tune_prompt.py](scripts/tune_prompt.py)). [DSPy GEPA](https://dspy.ai/api/optimizers/GEPA/) runs the small model on training emails, and the 14B model reads written feedback about each mistake (for example, wrong pile, or which reply rule was broken) and proposes better instructions. Candidates are compared on the separate validation emails: the best scored 0.79 there, against 0.69 for the starting prompt.
4. **Fine-tuning** ([scripts/prepare_finetune.py](scripts/prepare_finetune.py), [scripts/train_lora.py](scripts/train_lora.py)). The 14B model writes a reply for each training email. Code checks each reply against the office rules; a reply that breaks one is sent back with the problems listed, and any that still fail are left out (1 of 160). A LoRA adapter is trained on the remaining 159 with [Unsloth](https://unsloth.ai) (3 epochs, about a minute), exported to GGUF and loaded into Ollama.
5. **Scoring** ([scripts/evaluate.py](scripts/evaluate.py), [scripts/judge_replies.py](scripts/judge_replies.py)). Every system sorts and answers the 80 test emails. Code checks the pile and the hard rules (safety step on urgent jobs, on-call promise, photos and free estimate on quotes, sign-off, no prices, under about 120 words). A judge from a different model family scores each reply 1 to 5.

## Quick start

You need Python (tested on 3.12), [Ollama](https://ollama.com), and an NVIDIA GPU for the full run (the demo itself runs on CPU, slowly).

```bash
git clone https://github.com/rhinerad/ai-email-triage-demo
cd ai-email-triage-demo
pip install -r requirements.txt
ollama pull qwen2.5:1.5b && ollama pull qwen3:14b && ollama pull gemma4:12b
python run_all.py
```

`run_all.py` runs every step in order and skips any step whose output already exists, so you can stop it and start it again. The sample data and results are already in the repo; delete `results/` to score again, or pass `--fresh` to redo everything (writing the data takes a few hours).

The fine-tune step needs a separate Python environment with Unsloth (see [requirements-train.txt](requirements-train.txt)). Point `TRAIN_PYTHON` at it before running `run_all.py`. Model names and the Ollama address are environment variables; [.env.example](.env.example) lists them with their defaults.

**Try one email:**

```bash
python demo.py --system lora examples/*.txt    # or --system gepa / baseline; no file = paste it in
```

## Limits

- **The data is made up, and made up by a model.** 240 emails written by qwen3:14b are tidier and more alike than a real inbox. These numbers say the method works on this task; they don't predict the accuracy on a real business's email. A real project would start from a few hundred of that business's own emails.
- **The test set is small.** 80 emails, 20 per pile. One email is 1.25 points, so a difference of a few points between systems is not meaningful. The big gaps (65% to 84% sorting, 13% to 82% ready-to-send) are.
- **The labels follow what the sender wants, not how the email looks.** A fake invoice is spam, not billing. 19 emails where two checker models disagreed with the intended pile were kept out of the test set rather than relabeled, so the test set is a little easier than the training set.
- **The fine-tune had an advantage on the reply rules.** It learned from 14B replies that code had checked and, where needed, repaired. The 14B reference row answers in one try with no checks. That is the point of fine-tuning, but it is why the 1.5B model beats the 14B model on rule-following.
- **The reply grades come from another AI model.** gemma4:12b, from a different family than the models it grades, with a fixed rubric. I did not grade the replies by hand.
- **Spam is not solved.** See above: 11 of 20 test spam emails still got a reply from the best systems.
- **Speed was measured on one RTX 5080** with the model already loaded. The first email after starting takes longer while the model loads.

## Layout

```
data/        sample emails (emails.jsonl, train/val/test), situations they were written from, fine-tune set
triage/      the task: categories, reply rules, the DSPy program, code checks
scripts/     one script per step, run in order by run_all.py
results/     tuned prompt, predictions, judge grades, scoreboard
examples/    three sample emails for demo.py
docs/        chart and demo recording
```

## Related

- [ai-document-extractor-demo](https://github.com/rhinerad/ai-document-extractor-demo): the same approach for invoice and work-order PDFs.
- [soc-ticket-assistant](https://github.com/rhinerad/soc-ticket-assistant): the same approach for security alerts, where the small model fell short.
- [local-agent-core](https://github.com/rhinerad/local-agent-core): the private assistant I run on my own PC.

## License

MIT. See [LICENSE](LICENSE).
