#!/usr/bin/env python3
"""Populate the answer matrix from DeepSeek-V4.1-Flash logprobs.

Every cell is P(yes | object, question), read from the logprobs of a Yes/No
answer token (thinking disabled, temperature 1 so logprobs are unscaled).

Two passes, laid out around DeepSeek's prefix cache. Measured behaviour of
deepseek-flash: cache hits come in 128-token blocks, and the last ~115-125
tokens before the point where a request diverges from a cached prefix are
always billed as misses (cache hit $0.003/M vs miss $0.15/M off-peak).

1. list pass - one request per object. The system prompt (instructions plus
   every question, numbered) is byte-identical for all objects, so its ~3k
   tokens are cached once and each request misses only the ~125-token tail
   plus the object name. The model answers "N. Yes" per line, and P(yes) for
   question N comes from the logprobs of that line's answer token.
2. cell pass - for cells the list pass wasn't confident about (p strictly
   between LIST_CONFIDENT and 1 - LIST_CONFIDENT) or didn't return, ask the
   question on its own. Asking one question at a time is more accurate (in a
   pilot vs. a thinking-mode reference: 97.5% vs 96.3% overall, equal on the
   cells the list pass is confident about), but the prompt is shorter than the
   uncacheable tail, so every request pays full price. It's reserved for the
   ~8% of cells that need it.
3. think pass (--think) - a second opinion with thinking enabled, for the
   cells games actually use. After reasoning the answer is a hard y/n (its
   logprobs are all 0 or 1), so it's exported separately to
   second_opinions.csv; tools/calibrate.py averages it with the logprob label,
   so where they disagree the cell lands near 0.5 (players contradict those
   cells far more often). Batched per object, since reasoning output is nearly
   all of the cost and the prompts are too short to cache.

    python3 data/matrix.py            # both passes, then export matrix.csv
    python3 data/matrix.py -n 30      # pilot on the first 30 objects
    python3 data/matrix.py --cells asked.json --think asked.json
    python3 data/matrix.py --export-only   # no API calls; cells without a label stay blank

Cells left blank are calibrated from d1-ultra alone (tools/calibrate.py).
"""

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"  # DeepSeek-V4.1-Flash-1017
LIST_CONFIDENT = 0.02

LIST_PROMPT = (
    "You are labeling data for a 20 Questions game. The user will name a thing. Answer each question "
    "below about that thing the way most people would if they were thinking of it in a game of 20 "
    "Questions: use the common, everyday sense of the thing and of the question, not technicalities or "
    "rare exceptions. If a question doesn't really apply, answer No.\n\nQuestions:\n{questions}\n\n"
    "Answer every question, in order, one per line, in exactly this format:\n1. Yes\n2. No\n...{pad}"
)
# Cached prefix = 128 * floor((shared_tokens - ~120) / 128) on deepseek-flash, so a
# shared prefix of 126 mod 128 tokens wastes the least. " -" is exactly one token.
CACHE_BLOCK, CACHE_TAIL = 128, 126

THINK_PROMPT = (
    "You are labeling data for a 20 Questions game. Someone is thinking of: {obj}\n\n"
    "For each question, decide how most people thinking of it would answer: use the common, everyday "
    "sense of the thing and of the question, not technicalities or rare exceptions.\n\n{questions}\n\n"
    "Reply with one line per question: the number, a period, then y or n."
)
THINK_BATCH = 40

CELL_PROMPT = (
    "You are labeling data for a 20 Questions game. Answer the way most people would if they were "
    "thinking of this thing in a game of 20 Questions: use the common, everyday sense of the thing and "
    "of the question, not technicalities or rare exceptions. If the question doesn't really apply, "
    "answer No.\n\nThing: {obj}\nQuestion: {question}\nAnswer Yes or No."
)


def load_list(path):
    return [x.strip() for x in Path(path).read_text().strip().split(",") if x.strip()]


def load_api_key():
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "DEEPSEEK_API_KEY":
            return value.strip()
    sys.exit("DEEPSEEK_API_KEY missing from .env")


class Client:
    def __init__(self, api_key):
        self.api_key = api_key
        self.lock = threading.Lock()
        self.usage = {"requests": 0, "hit": 0, "miss": 0, "output": 0}

    def complete(self, messages, max_tokens, raw=False, think=False):
        body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                           "reasoning_effort": "low"} if think else {
            "model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "thinking": {"type": "disabled"}, "temperature": 1.0,
            "logprobs": True, "top_logprobs": 5,
        }).encode()
        delay = 2
        for attempt in range(12):
            req = urllib.request.Request(API_URL, data=body, headers={
                "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300 if think else 90) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 11:
                    raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, OSError, json.JSONDecodeError):
                if attempt == 11:  # includes the local network's DNS outages
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
        u = data["usage"]
        with self.lock:
            self.usage["requests"] += 1
            self.usage["hit"] += u.get("prompt_cache_hit_tokens", 0)
            self.usage["miss"] += u.get("prompt_cache_miss_tokens", 0)
            self.usage["output"] += u.get("completion_tokens", 0)
        return data if raw else data["choices"][0]["logprobs"]["content"]

    def cost(self):
        u = self.usage  # off-peak prices; peak (weekday 01-04, 06-10 UTC) is double
        return (u["hit"] * 0.003 + u["miss"] * 0.15 + u["output"] * 0.6) / 1e6


def p_yes(top_logprobs):
    """P(yes) from one token's alternatives, or None if it wasn't a Yes/No answer."""
    yes = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower() == "yes")
    no = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower() == "no")
    return yes / (yes + no) if yes + no >= 0.5 else None


def list_system_prompt(client, questions):
    """The list-pass system prompt, padded so its cacheable prefix ends on a block boundary."""
    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    probe = client.complete([{"role": "system", "content": LIST_PROMPT.format(questions=numbered, pad="")},
                             {"role": "user", "content": "a"}], max_tokens=1, raw=True)
    shared = probe["usage"]["prompt_tokens"] - 3  # minus "a" and the assistant-turn tokens
    pad = (CACHE_TAIL - shared) % CACHE_BLOCK
    return LIST_PROMPT.format(questions=numbered, pad="\n" + " -" * pad if pad else "")


def list_pass(client, obj, questions, system):
    """Returns {question_index: p} for every line that came back well-formed."""
    tokens = client.complete(
        [{"role": "system", "content": system}, {"role": "user", "content": obj}],
        max_tokens=6 * len(questions) + 50)
    out, line = {}, ""
    for t in tokens:
        m = re.fullmatch(r"(\d+)\.", line.strip())
        if m and t["token"].strip().lower() in ("yes", "no"):
            i = int(m.group(1)) - 1
            if 0 <= i < len(questions) and i not in out:
                out[i] = p_yes(t["top_logprobs"])
        line = (line + t["token"]).split("\n")[-1]
    return {i: p for i, p in out.items() if p is not None}


def think_pass(client, obj, questions):
    """Hard y/n verdicts with reasoning on; returns {question: 0.0 or 1.0}."""
    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    data = client.complete([{"role": "user", "content": THINK_PROMPT.format(obj=obj, questions=numbered)}],
                           max_tokens=16000, raw=True, think=True)
    out = {}
    for line in (data["choices"][0]["message"]["content"] or "").splitlines():
        m = re.fullmatch(r"\s*(\d+)\.\s*([yn]).*", line.strip().lower())
        if m and 0 < int(m.group(1)) <= len(questions):
            out[questions[int(m.group(1)) - 1]] = 1.0 if m.group(2) == "y" else 0.0
    return out


def cell_pass(client, obj, question):
    tokens = client.complete(
        [{"role": "user", "content": CELL_PROMPT.format(obj=obj, question=question)}], max_tokens=1)
    return p_yes(tokens[0]["top_logprobs"])


def init_db(path):
    db = sqlite3.connect(path, check_same_thread=False, timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS logprobs (object TEXT, question TEXT, pass TEXT, prob REAL, "
               "PRIMARY KEY (object, question, pass))")
    db.commit()
    return db


def run(label, jobs, fn, workers, db, lock):
    """Run fn over jobs in parallel; fn returns rows to insert."""
    if not jobs:
        return 0
    failed, done, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, *j) for j in jobs]
        for fut in as_completed(futures):
            try:
                rows = fut.result()
            except Exception as e:
                failed += 1
                print(f"  {label} failed: {e}", flush=True)
                continue
            with lock:
                db.executemany("INSERT OR REPLACE INTO logprobs VALUES (?, ?, ?, ?)", rows)
                db.commit()
            done += 1
            if done % max(1, len(jobs) // 10) == 0:
                print(f"  {label}: {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, help="only the first N objects (pilot)")
    ap.add_argument("--workers", type=int, default=400)
    ap.add_argument("--db", type=Path, default=DATA / "matrix.db")
    ap.add_argument("--csv", type=Path, default=DATA / "matrix.csv")
    ap.add_argument("--cells", type=Path,
                    help="JSON [object, question] pairs to re-ask one at a time, e.g. from simulate.py --asked-out")
    ap.add_argument("--think", type=Path, help="JSON [object, question] pairs to get a thinking-mode second opinion on")
    ap.add_argument("--export-only", action="store_true", help="skip every pass and export, leaving unlabeled cells blank")
    args = ap.parse_args()

    objects = load_list(DATA / "objects.txt")[:args.n]
    questions = load_list(DATA / "questions.txt")
    q_index = {q: i for i, q in enumerate(questions)}
    db, lock = init_db(args.db), threading.Lock()
    client = None if args.export_only else Client(load_api_key())

    def have(pass_name):
        rows = db.execute("SELECT object, question, prob FROM logprobs WHERE pass = ?", (pass_name,))
        return {(o, q): p for o, q, p in rows}

    # Group objects by which questions they still lack (after adding questions, that's
    # the new ones for everybody), so each group shares one cached system prompt. A few
    # stray gaps from malformed lines go straight to the cell pass instead.
    listed = have("list")
    groups = {}
    for o in [] if args.export_only else objects:
        lacking = tuple(q for q in questions if (o, q) not in listed)
        if len(lacking) >= 10:
            groups.setdefault(lacking, []).append(o)

    for qs, todo in groups.items():
        qs = list(qs)
        system = list_system_prompt(client, qs)

        def do_list(obj, qs=qs, system=system):
            return [(obj, qs[i], "list", p) for i, p in list_pass(client, obj, qs, system).items()]

        print(f"list pass: {len(todo)} objects x {len(qs)} questions")
        # DeepSeek only caches a shared prefix once two requests have shared it, so send
        # two objects one after the other and give the cache time to build before the burst.
        run("list", [(o,) for o in todo[:2]], do_list, 1, db, lock)
        time.sleep(10)
        run("list", [(o,) for o in todo[2:]], do_list, args.workers, db, lock)
    listed = have("list")
    if client:
        print(f"  {client.usage} ~${client.cost():.2f}")

    def confident(p):
        return p is not None and (p <= LIST_CONFIDENT or p >= 1 - LIST_CONFIDENT)

    celled = have("cell")
    unsure = [] if args.export_only else [(o, q) for o in objects for q in questions
                                         if (o, q) not in celled and not confident(listed.get((o, q)))]
    if args.cells:
        # Cells the engine actually asks about; the list pass's confident errors matter most here.
        wanted = {tuple(c) for c in json.loads(args.cells.read_text())}
        known, queued = set(objects), set(unsure)
        unsure += sorted(c for c in wanted if c not in celled and c not in queued
                         and c[0] in known and c[1] in q_index)
    missing = sum((o, q) not in listed for o in objects for q in questions)
    print(f"cell pass: {len(unsure)} cells ({missing} missing from the list pass)")

    def do_cell(obj, question):
        p = cell_pass(client, obj, question)
        return [(obj, question, "cell", p)] if p is not None else []

    failed = run("cell", unsure, do_cell, args.workers, db, lock)
    if client:
        print(f"  {client.usage} ~${client.cost():.2f}")

    if args.think and client:
        thought = have("think")
        known = set(objects)
        wanted = sorted({tuple(c) for c in json.loads(args.think.read_text())
                         if c[0] in known and c[1] in q_index and tuple(c) not in thought})
        by_obj = {}
        for o, q in wanted:
            by_obj.setdefault(o, []).append(q)
        jobs = [(o, qs[i:i + THINK_BATCH]) for o, qs in by_obj.items() for i in range(0, len(qs), THINK_BATCH)]

        def do_think(obj, qs):
            return [(obj, q, "think", v) for q, v in think_pass(client, obj, qs).items()]

        print(f"think pass: {len(wanted)} cells in {len(jobs)} requests")
        failed += run("think", jobs, do_think, args.workers, db, lock)
        print(f"  {client.usage} ~${client.cost():.2f}")

    # Export: rows = questions, columns = objects. The cell pass wins over the list pass;
    # second opinions go to their own file (blank where there is none).
    listed, celled, thought = have("list"), have("cell"), have("think")
    grid, holes = [], 0
    for q in questions:
        row = []
        for o in objects:
            p = celled.get((o, q), listed.get((o, q)))
            holes += p is None
            row.append(p)
        grid.append(row)
    if holes and not args.export_only:
        print(f"{holes} cells still missing ({failed} failed requests) - rerun to fill; not exporting")
        sys.exit(1)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + objects)
        for q, row in zip(questions, grid):
            w.writerow([q] + ["" if p is None else f"{p:.4f}" for p in row])
    with open(args.csv.with_name("second_opinions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + objects)
        for q in questions:
            w.writerow([q] + [("" if (o, q) not in thought else str(int(thought[(o, q)]))) for o in objects])
    print(f"exported {len(questions)} x {len(objects)} to {args.csv} ({len(thought)} second opinions, "
          f"{holes} cells without a label)")


if __name__ == "__main__":
    main()
