#!/usr/bin/env python3
"""Label matrix cells with decision models, via OpenRouter's Decisions API.

Liquid's d1-ultra labels every cell: it answers yes/no ("noul") questions with
a probability from one forward pass - no generated tokens - and bills input
tokens only ($0.042/M), so the whole matrix costs well under a dollar. Each
question is billed with the shared state text, so the state stays one
sentence; batching questions per request only saves requests.

On its own it hedges more than the DeepSeek labels, but as an independent
second estimate it's as good as the thinking-mode second opinions and covers
every cell; tools/calibrate.py combines the two.

Every cell is asked in two orders, so each gets two independent reads: object
by object (the object is the shared state and its questions are batched; pass
"d1", exported to d1_ultra.csv) and question by question (the question is the
state and objects are batched; pass "d1q", d1_ultra_q.csv). Both CSVs have
rows = questions, columns = objects.

Second opinions: nace-ai's Drex Max and respan's Span-02 label only the cells
games actually ask (--cells, from tools/simulate.py --asked-out and logged
games), in the same two orders, exported with blanks elsewhere (drex_max.csv,
span_02.csv and their _q twins). They were picked on dev games for how much
they add to the engine's own estimate, and as a pair because their mistakes
differ; neither may be used as an evaluation player.

    python3 data/decisions.py                    # object order
    python3 data/decisions.py --order question   # question order
    python3 data/decisions.py --model nace-ai/drex-max --cells asked.json [--order question]
"""

import argparse
import csv
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
API_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "liquid/d1-ultra"
STATE = ("In a game of 20 Questions, someone is thinking of: {obj}. Answer each question the way most people "
         "thinking of it would, using the everyday sense of the thing and of the question.")
STATE_Q = ("In a game of 20 Questions, the guesser asks: \"{question}\" For each thing below, answer the way most "
           "people thinking of it would, using the everyday sense of the thing and of the question.")
THING_Q = "Is the answer yes if they are thinking of: {obj}?"
LABELERS = {  # model: (pass name, CSV stem, questions per request)
    "liquid/d1-ultra": ("d1", "d1_ultra", 100),
    "nace-ai/drex-max": ("drex", "drex_max", 16),
    "respan/span-02": ("span", "span_02", 16),
}


def load_list(path):
    return [x.strip() for x in Path(path).read_text().strip().split(",") if x.strip()]


def load_api_key():
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "OPENROUTER_API_KEY":
            return value.strip()
    sys.exit("OPENROUTER_API_KEY missing from .env")


def decide(api_key, state, prompts, model=MODEL):
    """Asks each prompt under the shared state; returns ([P(yes) per prompt], cost in dollars)."""
    body = json.dumps({
        "model": model, "state": state,
        "questions": {f"q{i}": {"type": "noul", "instructions": p} for i, p in enumerate(prompts)},
    }).encode()
    delay = 2
    for attempt in range(10):
        req = urllib.request.Request(API_URL, data=body, headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
            "X-Title": "djinn"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 9:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            if attempt == 9:  # includes the local network's DNS outages
                raise
        time.sleep(delay)
        delay = min(delay * 2, 60)
    answers = data["answers"]
    return [answers[f"q{i}"]["noul"] for i in range(len(prompts))], data["usage"].get("cost", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=LABELERS, default=MODEL)
    ap.add_argument("--order", choices=("object", "question"), default="object")
    ap.add_argument("--cells", type=Path, help="JSON [object, question] pairs: label only these (second opinions)")
    ap.add_argument("--only-questions", type=int, help="only the first N questions (pilot)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--db", type=Path, default=DATA / "matrix.db")
    args = ap.parse_args()

    objects, questions = load_list(DATA / "objects.txt"), load_list(DATA / "questions.txt")
    if args.only_questions:
        questions = questions[:args.only_questions]
    by_question = args.order == "question"
    pass_name, stem, batch = LABELERS[args.model]
    pass_name += "q" if by_question else ""
    out_csv = DATA / f"{stem}{'_q' if by_question else ''}.csv"
    api_key = load_api_key()
    db = sqlite3.connect(args.db, timeout=120)
    db.execute("CREATE TABLE IF NOT EXISTS logprobs (object TEXT, question TEXT, pass TEXT, prob REAL, "
               "PRIMARY KEY (object, question, pass))")
    have = {(o, q) for o, q in db.execute("SELECT object, question FROM logprobs WHERE pass = ?", (pass_name,))}
    if args.cells:
        known_o, known_q = set(objects), set(questions)
        wanted = {(o, q) for o, q in json.loads(args.cells.read_text()) if o in known_o and q in known_q}
    else:
        wanted = None

    # A job is one request: the shared state, then (object, question) cells to ask under it.
    jobs = []
    if by_question:
        for q in questions:
            todo = [o for o in objects if (o, q) not in have and (wanted is None or (o, q) in wanted)]
            jobs += [(STATE_Q.format(question=q), [(o, q) for o in todo[i:i + batch]],
                      [THING_Q.format(obj=o) for o in todo[i:i + batch]]) for i in range(0, len(todo), batch)]
    else:
        for o in objects:
            todo = [q for q in questions if (o, q) not in have and (wanted is None or (o, q) in wanted)]
            jobs += [(STATE.format(obj=o), [(o, q) for q in todo[i:i + batch]], todo[i:i + batch])
                     for i in range(0, len(todo), batch)]
    print(f"{sum(len(cells) for _, cells, _ in jobs)} cells to label in {len(jobs)} requests "
          f"({args.model}, {args.order} order)")

    cost, failed, t0 = 0.0, 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(decide, api_key, state, prompts, args.model): cells for state, cells, prompts in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                probs, c = fut.result()
            except Exception as e:
                failed += 1
                print(f"  failed: {e}", flush=True)
                continue
            cost += c
            db.executemany("INSERT OR REPLACE INTO logprobs VALUES (?, ?, ?, ?)",
                           [(o, q, pass_name, p) for (o, q), p in zip(futures[fut], probs)])
            if i % 500 == 0:
                db.commit()
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s, ${cost:.2f})", flush=True)
    db.commit()
    print(f"labeled for ${cost:.2f}; {failed} failed requests")
    if args.only_questions:
        return

    got = {(o, q): p for o, q, p in
           db.execute("SELECT object, question, prob FROM logprobs WHERE pass = ?", (pass_name,))}
    missing = sum((o, q) not in got for o in objects for q in questions
                  if wanted is None or (o, q) in wanted)
    if missing:
        sys.exit(f"{missing} cells still missing - rerun to fill; not exporting")
    # Second opinions export every cell this pass has labeled so far (earlier --cells runs too), blank elsewhere.
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + objects)
        for q in questions:
            w.writerow([q] + [f"{got[(o, q)]:.4f}" if (o, q) in got else "" for o in objects])
    print(f"exported {sum((o, q) in got for o in objects for q in questions)} cells "
          f"({len(questions)} x {len(objects)}) to {out_csv}")


if __name__ == "__main__":
    main()
