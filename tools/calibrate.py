#!/usr/bin/env python3
"""Fit how players actually answer, given the matrix, from logged LLM games.

The raw matrix holds DeepSeek's logprob confidence, which isn't P(a player says
yes): cells it calls a clear "no" are contradicted ~3% of the time, clear "yes"
cells ~6%, and anything in between is close to a coin flip. Questions differ a
lot too ("Does it have fur or hair?" vs "Would a child play with it?").

Each cell's feature is its logprob label v, or, if it has a thinking-mode second
opinion t (data/second_opinions.csv), the average (v + t) / 2 - agreeing cells
stay at the extremes and disputed ones land near 0.5. Two models are fit, one
for cells with a second opinion and one ("plain") for cells without, plus one per decision model on its probability (the
log-odds mean of its two reads of the cell, object order and question order):
"d1" for Liquid's d1-ultra (data/d1_ultra.csv, d1_ultra_q.csv), which labels
every cell, and "drex" / "span" for nace-ai's Drex Max and respan's Span-02,
second opinions on the cells games actually ask (data/decisions.py --cells).
Each is

    P(yes | feature x, question q) = lo_q + (hi_q - lo_q) * shape(x)

where shape is a monotone curve over x (isotonic fit, scaled to [0, 1]) and
lo_q / hi_q are the question's yes-rates on clear-no / clear-yes cells, shrunk
toward the model's global rates. A cell's probability averages every estimate
it has in logit space - DeepSeek's (none for cells blank in matrix.csv), d1-ultra's
and any second opinions: on held-out games DeepSeek + d1-ultra beat either alone
(log loss 0.142 vs 0.164 / 0.191). Writes data/calibration.json, which
generate_header.py bakes into matrix.h.

Only pass runs you're willing to train on - never the held-out evaluation.

    python3 tools/calibrate.py eval_runs/train_v4.jsonl eval_runs/final_benchmark.jsonl ...
"""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAR_NO, CLEAR_YES = 5, 250   # feature bytes (p <= 0.02 / p >= 0.98)
PRIOR = 30                     # pseudo-answers pulling each question toward the global rates
SHAPE_BINS = 32
DECIDERS = {  # calibration model: the CSVs holding its two reads (object order, question order)
    "d1": ("d1_ultra.csv", "d1_ultra_q.csv"),
    "drex": ("drex_max.csv", "drex_max_q.csv"),
    "span": ("span_02.csv", "span_02_q.csv"),
}


def load_grid(path, objects, questions, parse):
    """A rows=questions, columns=objects CSV as [q][o] values (None where blank or missing)."""
    grid = [[None] * len(objects) for _ in questions]
    if path.exists():
        with open(path) as f:
            reader = csv.reader(f)
            col = {o: i for i, o in enumerate(next(reader)[1:])}
            cols = [(col[o], i) for i, o in enumerate(objects) if o in col]
            row_of = {q: i for i, q in enumerate(questions)}
            for row in reader:
                if row[0] in row_of:
                    values = row[1:]
                    for c, i in cols:
                        if values[c] != "":
                            grid[row_of[row[0]]][i] = parse(values[c])
    return grid


def load_labels():
    """Objects, questions, and as [q][o] grids: logprob labels (bytes or None), second
    opinions (0, 1 or None) and, by DECIDERS name, decision-model probabilities (bytes or None)."""
    with open(ROOT / "data" / "matrix.csv") as f:
        reader = csv.reader(f)
        objects = next(reader)[1:]
        questions, labels = [], []
        for row in reader:
            questions.append(row[0])
            labels.append([None if v == "" else round(min(max(float(v), 0.0), 1.0) * 255) for v in row[1:]])
    opinions = load_grid(ROOT / "data" / "second_opinions.csv", objects, questions, int)
    return objects, questions, labels, opinions, {
        name: decision_feature(files, objects, questions) for name, files in DECIDERS.items()}


def decision_feature(files, objects, questions):
    """A decision model's estimate of each cell as a byte: the mean in log-odds of its two reads,
    object order and question order, or whichever exists (None where neither does)."""
    reads = [load_grid(ROOT / "data" / name, objects, questions, float) for name in files]

    def logit(p):
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))

    grid = []
    for rows in zip(*reads):
        out = []
        for ps in zip(*rows):
            ps = [p for p in ps if p is not None]
            out.append(round(255 / (1 + math.exp(-sum(map(logit, ps)) / len(ps)))) if ps else None)
        grid.append(out)
    return grid


def feature(v, t):
    """The byte calibration works on: the label, averaged with a second opinion if there is one."""
    return v if t is None else round((v + 255 * t) / 2)


def model_probability(model, question, x):
    c = model["questions"].get(question, model)
    return c["lo"] + (c["hi"] - c["lo"]) * model["shape"][x]


def cell_bytes(decisions, q, o):
    """The decision-model bytes of one cell, by name, from load_labels' grids."""
    return {name: grid[q][o] for name, grid in decisions.items()}


def cell_probability(cal, question, v, t, d):
    """Calibrated P(a player says yes) for a cell with label byte v (None if DeepSeek
    never labeled it), second opinion t and decision-model bytes d ({name: byte or None}):
    the mean in log-odds of every estimate the cell has."""
    estimates = [] if v is None else [model_probability(cal["plain" if t is None else "checked"], question, feature(v, t))]
    estimates += [model_probability(cal[name], question, x) for name, x in d.items() if x is not None and name in cal]

    def logit(x):  # decision models' extremes fit to exactly 0 or 1 on the data we have
        x = min(max(x, 0.002), 0.998)
        return math.log(x / (1 - x))

    return 1 / (1 + math.exp(-sum(map(logit, estimates)) / len(estimates)))


def isotonic(ys, ws):
    """Pool-adjacent-violators: the closest non-decreasing sequence to ys."""
    blocks = []  # [mean, weight, count]
    for y, w in zip(ys, ws):
        blocks.append([y, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out = []
    for m, _, c in blocks:
        out += [m] * c
    return out


def fit(answers, questions):
    """answers: (question, feature byte, said yes). Returns one model."""
    def rate(rows):
        return sum(y for _, _, y in rows) / len(rows)

    no_rows = [a for a in answers if a[1] <= CLEAR_NO]
    yes_rows = [a for a in answers if a[1] >= CLEAR_YES]
    lo, hi = rate(no_rows), rate(yes_rows)

    # Shape over the feature, binned, made monotone, scaled so clear no -> 0, clear yes -> 1.
    sums, counts = [0.0] * SHAPE_BINS, [0] * SHAPE_BINS
    for _, v, y in answers:
        b = v * SHAPE_BINS // 256
        sums[b] += y
        counts[b] += 1
    filled = [b for b in range(SHAPE_BINS) if counts[b]]
    fitted = isotonic([sums[b] / counts[b] for b in filled], [counts[b] for b in filled])
    by_bin, j = [], 0
    for b in range(SHAPE_BINS):  # carry the fit across empty bins
        if j < len(filled) and filled[j] == b:
            j += 1
        by_bin.append(fitted[max(j - 1, 0)])
    shape = [min(max((by_bin[v * SHAPE_BINS // 256] - lo) / (hi - lo), 0.0), 1.0) for v in range(256)]
    shape[:CLEAR_NO + 1] = [0.0] * (CLEAR_NO + 1)
    shape[CLEAR_YES:] = [1.0] * (256 - CLEAR_YES)

    per_q = {}
    for q in questions:
        qn = [a for a in no_rows if a[0] == q]
        qy = [a for a in yes_rows if a[0] == q]
        per_q[q] = {
            "lo": (sum(y for _, _, y in qn) + PRIOR * lo) / (len(qn) + PRIOR),
            "hi": (sum(y for _, _, y in qy) + PRIOR * hi) / (len(qy) + PRIOR),
            "n": len(qn) + len(qy),
        }
    return {"lo": lo, "hi": hi, "shape": shape, "questions": per_q, "answers": len(answers)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "calibration.json")
    args = ap.parse_args()

    objects, questions, labels, opinions, decisions = load_labels()
    index, row_of = {o: i for i, o in enumerate(objects)}, {q: i for i, q in enumerate(questions)}
    plain, checked, decided = [], [], {name: [] for name in decisions}
    for run in args.runs:
        for line in run.read_text().splitlines():
            game = json.loads(line)
            if game["target"] not in index:
                continue
            o = index[game["target"]]
            for e in game["events"]:
                if e["type"] == "q" and e["text"] in row_of and e["answer"] in ("y", "n"):
                    q = row_of[e["text"]]
                    v, t, y = labels[q][o], opinions[q][o], e["answer"] == "y"
                    if v is not None:
                        plain.append((e["text"], v, y))  # what the cell would say without a second opinion
                    if v is not None and t is not None:
                        checked.append((e["text"], feature(v, t), y))
                    for name, x in cell_bytes(decisions, q, o).items():
                        if x is not None:
                            decided[name].append((e["text"], x, y))

    cal = {"plain": fit(plain, questions), "checked": fit(checked, questions)}
    cal.update({name: fit(rows, questions) for name, rows in decided.items() if rows})
    args.out.write_text(json.dumps(cal, indent=1))
    for name, m in cal.items():
        print(f"{name:<8} {m['answers']:6} answers: clear-no cells said yes {m['lo']:.3f}, clear-yes cells said yes {m['hi']:.3f}; "
              "shape at 0.05/0.2/0.5/0.8/0.95: " + " ".join(f"{m['shape'][round(p * 255)]:.2f}" for p in (0.05, 0.2, 0.5, 0.8, 0.95)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
