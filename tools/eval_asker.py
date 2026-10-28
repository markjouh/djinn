#!/usr/bin/env python3
"""Black-box eval of the DJINN asker: LLM players vs. the real firmware.

Each game runs firmware.ino built for the host (tools/host/), which talks over
stdin/stdout exactly like USB serial. The player is told only its secret object
and knows nothing about the matrix, the question list, or the object list:
- a chat model sees the raw serial output and replies y/n, with the whole game
  so far in context. The default is Claude Haiku 5.5 through OpenRouter
  (anthropic/claude-haiku-5.5, high effort), which labeled none of the matrix;
  DeepSeek (--model deepseek-flash, or deepseek/deepseek-v4.1-flash-1017 on
  OpenRouter) agrees with its own labels and flatters the asker;
- an OpenRouter decision model (--model perplexity/pplx-decider-v1.2, any slug
  with a "/") gets each question on its own and answers yes if the probability
  it returns is at least 0.5, like one consistent person (--sample instead
  answers yes with that probability, like a random person from a crowd).
Don't use the model that labeled the matrix (liquid/d1-ultra) as a player.

After a game, the harness replays the answers against matrix.csv (offline, the
player never sees this) to say why a game was lost.

    python3 tools/eval_asker.py --targets eval_runs/dev300_targets.txt --out eval_runs/run.jsonl
    python3 tools/eval_asker.py --model perplexity/pplx-decider-v1.2 --targets eval_runs/dev300_targets.txt --out eval_runs/run_pplx.jsonl
"""

import argparse
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX_CSV = ROOT / "data" / "matrix.csv"
HOST_DIR = ROOT / "tools" / "host"
HOST_BIN = HOST_DIR / "build" / "djinn_host"
FIRMWARE_DIR = ROOT / "firmware"

API_URL = "https://api.deepseek.com/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_CHAT = ("deepseek/", "anthropic/")  # OpenRouter slugs that play as chat models, not decision models
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"  # or deepseek-flash, or an OpenRouter decision model slug
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

GAME_OVER = "Press any button for a new game"

SYSTEM_PROMPT = """You're playing 20 Questions against a guessing machine. You think of a secret thing; the machine asks yes/no questions and tries to guess it.

Your secret thing is: {word}

Each message you receive is the machine's screen output. Answer each question truthfully, the way an ordinary person thinking of "{word}" would. If a question doesn't fit perfectly, give whichever answer is closer to the truth. When the machine guesses and asks whether it was right, answer y only if the guess is your secret thing (or the same thing under another name).

Reply with a single character: y or n."""

# With --allow-skip the player may use the device's skip button on questions.
SKIP_RULE = (" If you genuinely can't say (the question doesn't apply to it, or could honestly go either way), "
             "reply ? to skip that question; the machine just moves on. You can't skip a guess.\n\n"
             "Reply with a single character: y, n, or ?.")


def load_api_key(name="DEEPSEEK_API_KEY"):
    key = os.environ.get(name)
    if key:
        return key
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key_name, _, value = line.partition("=")
            if key_name.strip() == name:
                return value.strip()
    sys.exit(f"Set {name} (environment or .env)")


def is_decision_model(model):
    return "/" in model and not model.startswith(OPENROUTER_CHAT)


def is_openrouter(model):
    return "/" in model


def build_host(defines=()):
    """Compile the firmware for the host (rebuilding if any source changed); returns the binary.

    defines are extra -D overrides such as "NOISE_EPS=0.05f", each built to its own binary.
    """
    binary = HOST_BIN.with_name("_".join([HOST_BIN.name, *defines]).replace("=", "-"))
    sources = list(HOST_DIR.glob("*.h")) + [HOST_DIR / "main.cpp"] + list(FIRMWARE_DIR.glob("*"))
    if binary.exists() and binary.stat().st_mtime > max(p.stat().st_mtime for p in sources):
        return binary
    binary.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["c++", "-std=c++17", "-O2", f"-I{HOST_DIR}", f"-I{FIRMWARE_DIR}",
         *[f"-D{d}" for d in defines], str(HOST_DIR / "main.cpp"), "-o", str(binary)],
        check=True,
    )
    return binary


def load_matrix():
    """Objects, question texts, and the uint8 grid exactly as generate_header.py quantizes it."""
    with open(MATRIX_CSV) as f:
        reader = csv.reader(f)
        objects = next(reader)[1:]
        questions, grid = [], []
        for row in reader:
            questions.append(row[0])
            grid.append([None if v == "" else round(min(max(float(v), 0.0), 1.0) * 255) for v in row[1:]])
    return objects, questions, grid


def load_engine_matrix(path=None):
    """The cells exactly as the firmware sees them (calibrated, quantized) and its NOISE_EPS."""
    header = Path(path or FIRMWARE_DIR / "matrix.h").read_text()
    names = re.search(r"object_names\[\] = \{(.*?)\};", header, re.S).group(1)
    objects = [json.loads(n) for n in re.findall(r'"(?:[^"\\]|\\.)*"', names)]
    texts = re.search(r"question_texts\[\] = \{(.*?)\};", header, re.S).group(1)
    questions = [json.loads(n) for n in re.findall(r'"(?:[^"\\]|\\.)*"', texts)]
    body = header[header.index("const uint8_t matrix["):]
    rows = [[int(x, 16) for x in re.findall(r"0x([0-9A-F]{2})", r)] for r in re.findall(r"\{(0x[^}]*)\}", body)]
    eps = float(re.search(r"#define NOISE_EPS ([0-9.]+)f", (FIRMWARE_DIR / "game.h").read_text()).group(1))
    return objects, questions, rows, eps


class Device:
    """One firmware process; the harness only ever sees its serial text."""

    def __init__(self, binary=HOST_BIN):
        self.proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def read(self):
        """Read until the device waits for input ("> ") or the game ends."""
        buf = b""
        while True:
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError(f"device exited unexpectedly: {buf.decode()!r}")
            buf += chunk
            text = buf.decode()
            if text.endswith("> ") or GAME_OVER in text:
                return text

    def send(self, answer):
        self.proc.stdin.write(f"{answer}\n".encode())
        self.proc.stdin.flush()

    def close(self):
        self.proc.kill()
        self.proc.wait()


class Player:
    """An LLM that knows only its secret word and the device's screen output."""

    effort = None  # reasoning effort for OpenRouter chat players (--effort); None leaves the model's default

    def __init__(self, api_key, model, word, allow_skip=False):
        self.api_key = api_key
        self.model = model
        prompt = SYSTEM_PROMPT.format(word=word)
        if allow_skip:
            prompt = prompt.replace("\n\nReply with a single character: y or n.", SKIP_RULE)
        self.allow_skip = allow_skip
        self.messages = [{"role": "system", "content": prompt}]
        self.usage = {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "calls": 0}
        if is_openrouter(model):
            self.usage["cost"] = 0.0

    def _call(self, messages):
        via_openrouter = is_openrouter(self.model)
        body = {"model": self.model, "messages": messages, "max_tokens": 4000}
        if via_openrouter:  # thinking on, as with the DeepSeek API's default (Haiku 5.5: adaptive, medium effort)
            body["reasoning"] = {"effort": self.effort} if self.effort else {"enabled": True}
        body = json.dumps(body).encode()
        delay = 2
        for attempt in range(12):
            req = urllib.request.Request(OPENROUTER_CHAT_URL if via_openrouter else API_URL, data=body, headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            })
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 11:
                    raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, OSError, json.JSONDecodeError):
                # Includes the local network's intermittent DNS outages.
                if attempt == 11:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
        u = data.get("usage", {})
        self.usage["calls"] += 1
        self.usage["prompt"] += u.get("prompt_tokens", 0)
        self.usage["cached"] += u.get("prompt_cache_hit_tokens", 0) or (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        self.usage["completion"] += u.get("completion_tokens", 0)
        self.usage["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        if "cost" in self.usage:  # with your own key (BYOK) the provider bills you directly as well
            self.usage["cost"] += u.get("cost", 0.0) + (
                (u.get("cost_details") or {}).get("upstream_inference_cost") or 0.0 if u.get("is_byok") else 0.0)
        msg = data["choices"][0]["message"]
        return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""

    def answer(self, screen):
        """Returns ('y' | 'n' | '?', reasoning). Only the clean answer goes back into history."""
        self.messages.append({"role": "user", "content": screen})
        can_skip = self.allow_skip and "I think it's:" not in screen
        tries = self.messages
        for _ in range(3):
            content, reasoning = self._call(tries)
            if can_skip and content.strip().startswith("?"):
                self.messages.append({"role": "assistant", "content": "?"})
                return "?", reasoning
            word = re.sub(r"[^a-z]", "", content.strip().lower())
            if word in ("y", "yes", "n", "no"):
                self.messages.append({"role": "assistant", "content": word[0]})
                return word[0], reasoning
            tries = tries + [{"role": "assistant", "content": content},
                             {"role": "user", "content": "Reply with just y or n." if not can_skip else "Reply with just y, n, or ?."}]
        raise RuntimeError(f"unparseable answer: {content!r}")


class DecisionPlayer:
    """A decision model that knows only its secret word; asked one question at a time."""

    STATE = ('You\'re playing 20 Questions. Your secret thing is: {word}. Answer as an ordinary '
             'person thinking of "{word}" would.')

    def __init__(self, api_key, model, word, seed, sample=False):
        self.api_key, self.model, self.word = api_key, model, word
        self.rng = random.Random(f"{seed}:{model}:{word}") if sample else None
        self.usage = {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "calls": 0, "cost": 0.0}

    def _p_yes(self, instructions):
        body = json.dumps({"model": self.model, "state": self.STATE.format(word=self.word),
                           "questions": {"a": {"type": "noul", "instructions": instructions}}}).encode()
        delay = 2
        for attempt in range(10):
            req = urllib.request.Request(DECISIONS_URL, data=body, headers={
                "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 9:
                    raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, OSError, json.JSONDecodeError):
                if attempt == 9:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
        u = data.get("usage", {})
        self.usage["calls"] += 1
        self.usage["prompt"] += u.get("input_tokens", 0)
        self.usage["completion"] += u.get("output_tokens", 0)
        self.usage["cost"] += u.get("cost", 0.0)
        return data["answers"]["a"]["noul"]

    def answer(self, screen):
        guess = re.search(r"I think it's: (.*)\n", screen)
        if guess:  # accept only when sure: right guesses all score >= 0.95, lenient near-misses 0.5-0.95
            p = self._p_yes(f'The other player guesses "{guess.group(1).strip()}". Is that your secret thing '
                            "(or the same thing under another name)?")
            return ("y" if p >= 0.9 else "n"), f"p={p:.3f}"
        question = re.findall(r"^Q\d+: (.*)$", screen, re.M)[-1].strip()
        p = self._p_yes(question)
        yes = self.rng.random() < p if self.rng else p >= 0.5
        return ("y" if yes else "n"), f"p={p:.3f}"


def play_game(api_key, model, target, binary, seed=0, sample=False, allow_skip=False):
    device = Device(binary)
    player = (DecisionPlayer(api_key, model, target, seed, sample) if is_decision_model(model)
              else Player(api_key, model, target, allow_skip))
    events = []
    try:
        screen = device.read()
        while GAME_OVER not in screen:
            ans, reasoning = player.answer(screen)
            guess = re.search(r"I think it's: (.*)\n", screen)
            if guess:
                events.append({"type": "guess", "name": guess.group(1).strip(),
                               "answer": ans, "reasoning": reasoning})
            else:
                n, text = re.findall(r"^Q(\d+): (.*)$", screen, re.M)[-1]
                events.append({"type": "q", "n": int(n), "text": text.strip(), "answer": ans,
                               **({"p": float(reasoning[2:])} if reasoning.startswith("p=") else {})})
            device.send(ans)
            screen = device.read()
    finally:
        device.close()

    won = re.search(r"Got it in (\d+) questions!", screen)
    guesses = [e for e in events if e["type"] == "guess"]
    accepted = next((g["name"] for g in guesses if g["answer"] == "y"), None)
    return {
        "target": target,
        "won": bool(won),
        "questions": int(won.group(1)) if won else sum(e["type"] == "q" for e in events),
        "accepted_guess": accepted,
        "guessed_target": any(g["name"] == target for g in guesses),
        "rejected_target": any(g["name"] == target and g["answer"] == "n" for g in guesses),
        "guesses": [g["name"] for g in guesses],
        "events": events,
        "usage": player.usage,
    }


def diagnose(game, objects, questions, grid, engine):
    """Replay the game offline to explain the outcome.

    Contradictions and the target's rank after each question both use the cells
    the firmware actually scores with (calibrated, quantized).
    """
    e_objects, e_questions, e_rows, eps = engine
    e_q = {q: i for i, q in enumerate(e_questions)}
    if game["target"] not in e_objects:  # a target this build doesn't know can't be replayed
        return {"final_rank": None, "ranks": [], "contradictions": []}
    t = e_objects.index(game["target"])
    log_yes = [math.log(eps + (1 - 2 * eps) * v / 255) for v in range(256)]
    log_no = [math.log(1 - eps - (1 - 2 * eps) * v / 255) for v in range(256)]
    wrong = {e_objects.index(g) for g in game["guesses"] if g != game["target"] and g in e_objects}
    scores = [0.0] * len(e_objects)
    contradictions, ranks = [], []
    for e in game["events"]:
        if e["type"] != "q":
            continue
        if e["answer"] not in ("y", "n"):  # skipped: the engine learned nothing
            continue
        yes = e["answer"] == "y"
        row, table = e_rows[e_q[e["text"]]], (log_yes if yes else log_no)
        for o in range(len(e_objects)):
            scores[o] += table[row[o]]
        ranks.append(1 + sum(s > scores[t] for o, s in enumerate(scores) if o not in wrong))
        v = row[t]
        # The player's answer is strongly at odds with what the engine expected.
        if (yes and v <= 64) or (not yes and v >= 191):
            contradictions.append({"q": e["text"], "answer": e["answer"], "p_yes": round(v / 255, 2)})
    return {"final_rank": ranks[-1] if ranks else None, "ranks": ranks, "contradictions": contradictions}


def summarize(games):
    n = len(games)
    if not n:
        return "no games"
    true_wins = [g for g in games if g["won"] and g["accepted_guess"] == g["target"]]
    false_accepts = [g for g in games if g["won"] and g["accepted_guess"] != g["target"]]
    losses = [g for g in games if not g["won"]]
    win_q = sorted(g["questions"] for g in true_wins)
    within20 = sum(q <= 20 for q in win_q)
    first_right = sum(bool(g["guesses"]) and g["guesses"][0] == g["target"] for g in games)
    wrong_guesses = [sum(x != g["target"] for x in g["guesses"]) for g in games]
    repeats = sum(len(g["guesses"]) - len(set(g["guesses"])) for g in games)
    games_with_repeats = sum(len(g["guesses"]) != len(set(g["guesses"])) for g in games)
    contra = [len(g["diag"]["contradictions"]) for g in games]
    asked = sum(sum(e["type"] == "q" and e["answer"] in ("y", "n") for e in g["events"]) for g in games)
    skips = sum(sum(e["type"] == "q" and e["answer"] == "?" for e in g["events"]) for g in games)
    u = {k: sum(g["usage"][k] for g in games) for k in games[0]["usage"]}

    def pct(k):
        return f"{k}/{n} ({100 * k / n:.0f}%)"

    lines = [
        f"Games: {n}",
        f"Wins (guessed the exact target, player confirmed): {pct(len(true_wins))}",
        f"  within 20 moves (questions + wrong guesses): {pct(within20)}",
        f"  moves to win: median {win_q[len(win_q) // 2] if win_q else '-'}, "
        f"mean {sum(win_q) / len(win_q):.1f}" if win_q else "  moves to win: -",
        f"First guess correct: {pct(first_right)}",
        f"Player accepted a different object: {len(false_accepts)}"
        + "".join(f"\n    {g['target']} <- '{g['accepted_guess']}'" for g in false_accepts),
        f"Player rejected the correct guess: {sum(g['rejected_target'] for g in games)}",
        f"Losses (ran out of moves): {pct(len(losses))}",
        f"Wrong guesses per game: mean {sum(wrong_guesses) / n:.2f}, max {max(wrong_guesses)}",
        f"Skipped questions: {skips} ({skips / n:.2f} per game)",
        f"Repeated the same wrong guess: {repeats} times across {games_with_repeats} games",
        f"Answers that contradict the target's matrix cell (p<=0.25 vs y, p>=0.75 vs n): "
        f"{sum(contra)}/{asked} ({100 * sum(contra) / max(asked, 1):.1f}%)",
        f"  in wins: {sum(len(g['diag']['contradictions']) for g in true_wins) / max(len(true_wins), 1):.2f}/game, "
        f"in losses: {sum(len(g['diag']['contradictions']) for g in losses) / max(len(losses), 1):.2f}/game",
        f"Tokens: {u['calls']} calls, {u['prompt']:,} prompt ({u['cached']:,} cached), "
        f"{u['completion']:,} completion ({u['reasoning']:,} reasoning)"
        + (f", ${u['cost']:.3f}" if "cost" in u else ""),
    ]
    if losses:
        lines.append("Losses (target: final rank in matrix replay, guesses made):")
        for g in sorted(losses, key=lambda g: g["diag"]["final_rank"]):
            lines.append(f"  {g['target']}: rank #{g['diag']['final_rank']}, "
                         f"{len(g['diag']['contradictions'])} contradictions, guesses {g['guesses']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=100)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="DeepSeek chat model, or an OpenRouter decision model slug (contains '/')")
    ap.add_argument("--binary", type=Path, help="play this host build instead of building the current firmware")
    ap.add_argument("--allow-skip", action="store_true", help="chat players may answer ? to skip a question")
    ap.add_argument("--effort", choices=("low", "medium", "high"),
                    help="reasoning effort for OpenRouter chat players (default: high for Claude, else the model's own)")
    ap.add_argument("--header", type=Path, help="the matrix.h --binary was built from, for the post-game replay")
    ap.add_argument("--sample", action="store_true",
                    help="decision players answer yes with the model's probability instead of p >= 0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", type=Path, help="file of secret words, one per line (instead of a random sample)")
    ap.add_argument("--out", type=Path, default=ROOT / "eval_runs" / "run.jsonl")
    ap.add_argument("--summary-only", action="store_true", help="just summarize --out")
    args = ap.parse_args()

    Player.effort = args.effort or ("high" if args.model.startswith("anthropic/") else None)
    objects, questions, grid = load_matrix()
    engine = load_engine_matrix(args.header)
    if args.targets:
        targets = args.targets.read_text().split("\n")
        targets = [t for t in targets if t.strip()]
    else:
        targets = random.Random(args.seed).sample(objects, args.games)

    args.out.parent.mkdir(exist_ok=True)
    done = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            g = json.loads(line)
            done[g["target"]] = g
    todo = [t for t in targets if t not in done]

    if not args.summary_only and todo:
        binary = args.binary or build_host()
        api_key = load_api_key("OPENROUTER_API_KEY" if is_openrouter(args.model) else "DEEPSEEK_API_KEY")
        print(f"Playing {len(todo)} games with {args.model} ({len(done)} already in {args.out})")
        lock = threading.Lock()
        failed = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool, open(args.out, "a") as out:
            futures = {pool.submit(play_game, api_key, args.model, t, binary, args.seed, args.sample,
                                   args.allow_skip): t for t in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                target = futures[fut]
                try:
                    g = fut.result()
                except Exception as e:
                    failed.append(target)
                    print(f"[{i}/{len(todo)}] {target}: ERROR {e}", flush=True)
                    continue
                g["diag"] = diagnose(g, objects, questions, grid, engine)
                with lock:
                    out.write(json.dumps(g) + "\n")
                    out.flush()
                done[target] = g
                status = (f"WIN in {g['questions']}q" if g["won"] and g["accepted_guess"] == target
                          else f"ACCEPTED '{g['accepted_guess']}'" if g["won"]
                          else "LOSS")
                print(f"[{i}/{len(todo)}] {target}: {status}, guesses {g['guesses']}", flush=True)
        if failed:
            print(f"\n{len(failed)} games errored (rerun to retry): {failed}")

    print("\n" + summarize([done[t] for t in targets if t in done]))


if __name__ == "__main__":
    main()
