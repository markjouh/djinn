#!/usr/bin/env python3
"""Label every matrix cell with Liquid's d1-ultra decision model, via OpenRouter.

d1-ultra answers yes/no ("noul") questions with a probability from one
forward pass - no generated tokens - and bills input tokens only ($0.042/M),
so the whole matrix costs well under a dollar. Each question is billed with
the shared state text, so the state stays one sentence; batching questions
per object only saves requests.

On its own it hedges more than the DeepSeek labels, but as an independent
second estimate it's as good as the thinking-mode second opinions and covers
every cell; tools/calibrate.py combines the two. Stored in matrix.db (pass
"d1") and exported to d1_ultra.csv (rows = questions, columns = objects).

    python3 data/decisions.py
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
BATCH = 100


def load_list(path):
    return [x.strip() for x in Path(path).read_text().strip().split(",") if x.strip()]


def load_api_key():
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "OPENROUTER_API_KEY":
            return value.strip()
    sys.exit("OPENROUTER_API_KEY missing from .env")


def decide(api_key, obj, questions):
    """Returns ({question: P(yes)}, cost in dollars)."""
    body = json.dumps({
        "model": MODEL, "state": STATE.format(obj=obj),
        "questions": {f"q{i}": {"type": "noul", "instructions": q} for i, q in enumerate(questions)},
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
    return {q: answers[f"q{i}"]["noul"] for i, q in enumerate(questions)}, data["usage"].get("cost", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--db", type=Path, default=DATA / "matrix.db")
    ap.add_argument("--csv", type=Path, default=DATA / "d1_ultra.csv")
    args = ap.parse_args()

    objects, questions = load_list(DATA / "objects.txt"), load_list(DATA / "questions.txt")
    api_key = load_api_key()
    db = sqlite3.connect(args.db)
    db.execute("CREATE TABLE IF NOT EXISTS logprobs (object TEXT, question TEXT, pass TEXT, prob REAL, "
               "PRIMARY KEY (object, question, pass))")
    have = {(o, q) for o, q in db.execute("SELECT object, question FROM logprobs WHERE pass = 'd1'")}

    jobs = []
    for o in objects:
        todo = [q for q in questions if (o, q) not in have]
        jobs += [(o, todo[i:i + BATCH]) for i in range(0, len(todo), BATCH)]
    print(f"{sum(len(qs) for _, qs in jobs)} cells to label in {len(jobs)} requests")

    cost, failed, t0 = 0.0, 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(decide, api_key, o, qs): o for o, qs in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                probs, c = fut.result()
            except Exception as e:
                failed += 1
                print(f"  failed: {e}", flush=True)
                continue
            cost += c
            obj = futures[fut]
            db.executemany("INSERT OR REPLACE INTO logprobs VALUES (?, ?, 'd1', ?)",
                           [(obj, q, p) for q, p in probs.items()])
            if i % 500 == 0:
                db.commit()
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s, ${cost:.2f})", flush=True)
    db.commit()
    print(f"labeled for ${cost:.2f}; {failed} failed requests")

    got = {(o, q): p for o, q, p in db.execute("SELECT object, question, prob FROM logprobs WHERE pass = 'd1'")}
    missing = sum((o, q) not in got for o in objects for q in questions)
    if missing:
        sys.exit(f"{missing} cells still missing - rerun to fill; not exporting")
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + objects)
        for q in questions:
            w.writerow([q] + [f"{got[(o, q)]:.4f}" for o in objects])
    print(f"exported {len(questions)} x {len(objects)} to {args.csv}")


if __name__ == "__main__":
    main()
