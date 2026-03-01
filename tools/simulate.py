#!/usr/bin/env python3
"""DJINN game simulator — plays games in parallel using an LLM via OpenRouter."""

import csv
import json
import os
import sys
import random
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

MATRIX_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "matrix.csv")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-4.6"

MAX_QUESTIONS = 40
GUESS_THRESHOLD = 3000
SCORE_CUTOFF = 2000


def load_matrix(path):
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        objects = header[1:]
        questions = []
        grid = []
        for row in reader:
            questions.append(row[0])
            grid.append([round(min(max(float(v), 0.05), 0.95) * 255) for v in row[1:]])
    return objects, questions, grid


def ask_llm(api_key, obj, question):
    """Ask the LLM a yes/no question about an object. Returns 'y' or 'n'."""
    body = json.dumps({
        "model": MODEL,
        "max_tokens": 1,
        "temperature": 0,
        "messages": [
            {"role": "user", "content":
             f"You are thinking of: {obj}\n"
             f"Answer this yes/no question with ONLY the letter y or n.\n"
             f"{question}"}
        ]
    }).encode()

    req = urllib.request.Request(OPENROUTER_URL, data=body, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })

    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read())

    answer = data["choices"][0]["message"]["content"].strip().lower()
    return "y" if answer.startswith("y") else "n"


def play_game(api_key, objects, questions, grid, target_idx):
    """Play one full game. Returns (target_name, guess_name, num_questions, rank)."""
    n_obj = len(objects)
    n_q = len(questions)
    scores = [0] * n_obj
    asked = [False] * n_q
    target = objects[target_idx]
    log = []

    for round_num in range(MAX_QUESTIONS):
        # Pick question (same logic as game.h)
        best_score = max(scores)
        cutoff = best_score - SCORE_CUTOFF

        best_q, best_diff = 0, n_obj
        for q in range(n_q):
            if asked[q]:
                continue
            yes_count = 0
            alive = 0
            for o in range(n_obj):
                if scores[o] < cutoff:
                    continue
                alive += 1
                if grid[q][o] >= 128:
                    yes_count += 1
            diff = abs(yes_count - alive // 2)
            if diff < best_diff:
                best_diff = diff
                best_q = q

        # Ask the LLM
        answer = ask_llm(api_key, target, questions[best_q])
        ans_val = 1 if answer == "y" else 0

        # Apply answer (same logic as game.h)
        for o in range(n_obj):
            v = grid[best_q][o]
            scores[o] += (v - 128) if ans_val else (128 - v)
        asked[best_q] = True

        log.append(f"  Q{round_num+1}: {questions[best_q]} -> {answer}")

        # Check if confident enough to guess
        sorted_scores = sorted(scores, reverse=True)
        gap = sorted_scores[0] - sorted_scores[1]
        if gap >= GUESS_THRESHOLD:
            break

    guess_idx = scores.index(max(scores))
    rank = sorted(scores, reverse=True).index(scores[target_idx]) + 1
    num_q = sum(asked)

    return target, objects[guess_idx], num_q, rank, log


def main():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Set OPENROUTER_API_KEY environment variable")
        sys.exit(1)

    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    print(f"Loading matrix from {MATRIX_CSV}...")
    objects, questions, grid = load_matrix(MATRIX_CSV)
    print(f"{len(questions)} questions x {len(objects)} objects")

    targets = random.sample(range(len(objects)), min(n_games, len(objects)))

    print(f"\nPlaying {len(targets)} games ({workers} parallel)...\n")

    correct = 0
    top5 = 0
    results = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(play_game, api_key, objects, questions, grid, t): t
            for t in targets
        }
        for i, future in enumerate(as_completed(futures)):
            target, guess, num_q, rank, log = future.result()
            hit = "OK" if target == guess else f"MISS (rank #{rank})"
            results.append((target, guess, num_q, rank))
            if target == guess:
                correct += 1
            if rank <= 5:
                top5 += 1

            print(f"[{i+1}/{len(targets)}] {target} -> {guess} ({num_q}q) {hit}")
            if target != guess:
                for line in log:
                    print(line)
                print()

    n = len(results)
    print(f"\n{'='*40}")
    print(f"Results: {correct}/{n} correct ({100*correct/n:.0f}%)")
    print(f"Top 5:   {top5}/{n} ({100*top5/n:.0f}%)")
    avg_rank = sum(r[3] for r in results) / n
    print(f"Avg rank: {avg_rank:.1f}")
    avg_q = sum(r[2] for r in results) / n
    print(f"Avg questions: {avg_q:.1f}")


if __name__ == "__main__":
    main()
