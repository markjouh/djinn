#!/usr/bin/env python3
"""Sanity-check matrix.csv with implications that must hold for every object.

A violation is P(premise) >= 0.75 with P(conclusion) <= 0.25, e.g. "a mammal
that isn't an animal". Clean data has a handful (genuinely odd objects);
misaligned or corrupted labels show up as hundreds.

    python3 tools/check_matrix.py [matrix.csv]
"""

import csv
import sys
from pathlib import Path

IMPLIES = [
    ("Is it a mammal?", "Is it an animal?"),
    ("Is it a bird?", "Is it an animal?"),
    ("Is it a fish or sea creature?", "Is it alive or a living thing?"),
    ("Is it a reptile or amphibian?", "Is it an animal?"),
    ("Is it an insect or arachnid?", "Is it an animal?"),
    ("Is it an animal?", "Is it alive or a living thing?"),
    ("Is it a tree?", "Is it a plant or part of a plant?"),
    ("Is it a flower?", "Is it a plant or part of a plant?"),
    ("Is it a dinosaur?", "Is it extinct?"),
    ("Can you fit it in your pocket?", "Can you hold it in one hand?"),
    ("Is it smaller than your hand?", "Is it smaller than a cat?"),
    ("Is it smaller than a baseball?", "Is it smaller than a cat?"),
    ("Is it bigger than a house?", "Is it bigger than a car?"),
    ("Is it bigger than a car?", "Is it bigger than a person?"),
    ("Is it bigger than a horse?", "Is it bigger than a dog?"),
    ("Is it a fruit?", "Is it food or drink?"),
    ("Is it a vegetable?", "Is it food or drink?"),
    ("Is it a candy?", "Is it a dessert or sweet treat?"),
    ("Is it an alcoholic drink?", "Is it a drink or beverage?"),
    ("Is it a drink or beverage?", "Is it food or drink?"),
    ("Is it a planet in our solar system?", "Is it a celestial object or found in space?"),
    ("Is it a string instrument?", "Is it a musical instrument?"),
    ("Is it a wind instrument you blow into?", "Is it a musical instrument?"),
    ("Is it a bladed weapon?", "Is it a weapon?"),
    ("Is it a car or type of car?", "Is it a vehicle or mode of transportation?"),
    ("Is it a type of truck?", "Is it a vehicle or mode of transportation?"),
    ("Is it worn on your feet?", "Is it a piece of clothing or worn on the body?"),
    ("Does it have a screen?", "Is it electronic or uses electricity?"),
    ("Is it a kitchen appliance?", "Is it found in a kitchen?"),
    ("Is it a precious gem or jewel?", "Is it a type of stone or mineral?"),
    ("Is it a board game or card game?", "Is it a toy or game?"),
]
EXCLUDES = [
    ("Is it an animal?", "Is it man-made or manufactured?"),
    ("Is it bigger than a car?", "Can you hold it in one hand?"),
    ("Is it bigger than a house?", "Is it smaller than a cat?"),
    ("Can you fit it in your pocket?", "Is it bigger than a dog?"),
]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "matrix.csv"
    with open(path) as f:
        reader = csv.reader(f)
        objects = next(reader)[1:]
        rows = {r[0]: [float(v) for v in r[1:]] for r in reader}
    total = 0
    for kind, pairs, bad in (("=>", IMPLIES, lambda a, b: a >= 0.75 and b <= 0.25),
                             ("excludes", EXCLUDES, lambda a, b: a >= 0.75 and b >= 0.75)):
        for a, b in pairs:
            if a not in rows or b not in rows:
                continue
            hits = [o for o, pa, pb in zip(objects, rows[a], rows[b]) if bad(pa, pb)]
            total += len(hits)
            if hits:
                print(f"{len(hits):4}  {a} {kind} {b}: {', '.join(hits[:8])}{' ...' if len(hits) > 8 else ''}")
    print(f"{total} violations over {len(objects)} objects")


if __name__ == "__main__":
    main()
