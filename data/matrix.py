import argparse
import csv
import re
import sqlite3
import threading
import time
import concurrent.futures
from pathlib import Path

import requests
from tqdm import tqdm

API_KEY = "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"
MODEL = "openai/gpt-oss-120b"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """You are playing 20 questions. Someone is thinking of an object and you need to know how most people would answer yes-or-no questions about it.

Answer the way a normal person would — go with your gut, not a technicality. If the question is ambiguous, weight your answer by how most people would interpret it.

Respond with ONLY a single number from 0.0 to 1.0. No other text.

Object: {obj}
Question: {question}"""


objects = Path("objects.txt").read_text().strip().split(",")
questions = [q.strip() for q in Path("questions.txt").read_text().strip().split(",") if q.strip()]


def init_db(path):
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS results (object TEXT, question TEXT, prob REAL, PRIMARY KEY (object, question))")
    db.commit()
    return db


def call_model(prompt, max_tokens):
    for attempt in range(3):
        try:
            r = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "reasoning": {"effort": "low"},
                },
                timeout=30,
            )
            data = r.json()
            if "choices" not in data:
                raise ValueError(f"No choices: {data.get('error', data)}")
            text = (data["choices"][0]["message"]["content"] or "").strip()
            numbers = re.findall(r'[01]\.\d+', text)
            if numbers:
                return min(max(float(numbers[-1]), 0.0), 1.0)
            if text in ("0", "1"):
                return float(text)
            raise ValueError(f"No number in: {repr(text[:100])}")
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def yes_prob(obj, question):
    return call_model(PROMPT.format(obj=obj, question=question), 500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, help="limit to first N objects")
    parser.add_argument("-q", type=int, help="limit to first Q questions")
    parser.add_argument("-w", "--workers", type=int, default=15)
    parser.add_argument("-o", "--output", default="matrix.db")
    args = parser.parse_args()

    objs = objects[:args.n] if args.n else objects
    qs = questions[:args.q] if args.q else questions
    db = init_db(args.output)

    done = set(db.execute("SELECT object, question FROM results").fetchall())
    todo = [(o, q) for o in objs for q in qs if (o, q) not in done]
    total = len(objs) * len(qs)
    print(f"{len(todo)} to do, {len(done)} cached, {args.workers} workers")

    db_lock = threading.Lock()
    bar = tqdm(total=total, initial=len(done), unit="cell")

    failed = []
    fail_lock = threading.Lock()

    def process(pair):
        obj, q = pair
        try:
            p = round(yes_prob(obj, q), 4)
        except Exception as e:
            with fail_lock:
                failed.append((obj, q, str(e)))
            bar.update(1)
            return
        with db_lock:
            db.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?)", (obj, q, p))
            db.commit()
            bar.update(1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process, todo))

    bar.close()
    if failed:
        print(f"\n{len(failed)} FAILED (re-run to retry):")
        for obj, q, err in failed[:20]:
            print(f"  {obj} / {q}: {err}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")
    print(f"done — {total - len(failed)} entries in {args.output}, {len(failed)} failed")

    # export as csv — rows=questions, columns=objects
    csv_path = Path(args.output).with_suffix(".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + objs)
        for q in qs:
            row = dict(db.execute("SELECT object, prob FROM results WHERE question = ?", (q,)).fetchall())
            if len(row) == len(objs):
                w.writerow([q] + [row[o] for o in objs])
    print(f"exported to {csv_path}")


if __name__ == "__main__":
    main()
