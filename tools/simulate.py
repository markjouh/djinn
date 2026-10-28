#!/usr/bin/env python3
"""Free, fast engine evaluation: the host-built firmware vs. a simulated player.

The simulated player answers from the matrix: by default yes with probability
equal to the raw label, or with --calibration, the way logged players answer a
cell like that (tools/calibrate.py). Answers are then flipped with probability
--flip. It agrees with the matrix by construction, so it's an upper bound on
real play - use it to compare engine settings, and tools/eval_asker.py to
measure real (LLM) players. --asked-out lists the cells each target's games
asked about, which is what data/matrix.py --cells / --think spend money on.

    python3 tools/simulate.py --flip 0 --calibration data/calibration.json
    python3 tools/simulate.py --flip 0.05 --calibration data/calibration.json --repeat 5 --asked-out asked.json
    python3 tools/simulate.py -D GUESS_CONFIDENCE=0.5f      # engine overrides build their own binary
"""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calibrate import cell_bytes, cell_probability, load_labels
from eval_asker import GAME_OVER, Device, build_host


def play(binary, objects, q_index, grid, opinions, decisions, target, flip, seed, cal=None):
    rng = random.Random(seed)
    t = objects.index(target)
    device, guesses, questions = Device(binary), [], []
    try:
        screen = device.read()
        while GAME_OVER not in screen:
            guess = re.search(r"I think it's: (.*)\n", screen)
            if guess:
                guesses.append(guess.group(1))
                answer = guess.group(1) == target
            else:
                q = re.findall(r"^Q\d+: (.*)$", screen, re.M)[-1].strip()
                v = grid[q_index[q]][t]
                if cal:  # answer the way logged players do for a cell like this
                    answer = rng.random() < cell_probability(cal, q, v, opinions[q_index[q]][t],
                                                             cell_bytes(decisions, q_index[q], t))
                else:
                    answer = rng.random() < (decisions["d1"][q_index[q]][t] if v is None else v) / 255
                answer ^= rng.random() < flip
                questions.append(q)
            device.send("y" if answer else "n")
            screen = device.read()
    finally:
        device.close()
    won = re.search(r"Got it in (\d+) questions!", screen)
    return {"won": bool(won), "moves": int(won.group(1)) if won else None,
            "questions": questions, "guesses": guesses, "target": target}


def summarize(results):
    n = len(results)
    wins = sorted(r["moves"] for r in results if r["won"])
    first = sum(bool(r["guesses"]) and r["guesses"][0] == r["target"] for r in results)
    wrong = sum(len(r["guesses"]) - r["won"] for r in results)
    return (f"wins {len(wins) / n:.1%}  within 20 moves {sum(m <= 20 for m in wins) / n:.1%}  "
            f"median moves {wins[len(wins) // 2] if wins else '-'}  first guess right {first / n:.1%}  "
            f"wrong guesses/game {wrong / n:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, help="random sample of objects (default: all, once each)")
    ap.add_argument("--flip", type=float, default=0.04, help="chance the player flips an answer")
    ap.add_argument("--calibration", type=Path, help="answer like logged players (tools/calibrate.py output)")
    ap.add_argument("-D", dest="defines", action="append", default=[], help="engine override, e.g. NOISE_EPS=0.05f")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=1, help="games per target (different noise)")
    ap.add_argument("--asked-out", type=Path, help="write the [object, question] cells asked about each target")
    args = ap.parse_args()

    objects, questions, grid, opinions, decisions = load_labels()
    q_index = {q: i for i, q in enumerate(questions)}
    targets = random.Random(args.seed).sample(objects, args.games) if args.games else objects
    targets = [t for t in targets for _ in range(args.repeat)]
    binary = build_host(args.defines)
    cal = json.loads(args.calibration.read_text()) if args.calibration else None
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(
            lambda it: play(binary, objects, q_index, grid, opinions, decisions, it[1], args.flip, args.seed * 100003 + it[0], cal),
            enumerate(targets)))
    player = "calibrated player" if cal else f"flip {args.flip}"
    print(f"{len(results)} games, {player}, {' '.join(args.defines) or 'defaults'}: {summarize(results)}")
    if args.asked_out:
        cells = sorted({(r["target"], q) for r in results for q in r["questions"]})
        args.asked_out.write_text(json.dumps(cells))
        print(f"wrote {len(cells)} asked cells to {args.asked_out}")


if __name__ == "__main__":
    main()
