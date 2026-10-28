#!/usr/bin/env python3
"""Sanity-check matrix.csv with implications that must hold for every object.

A violation is P(premise) >= 0.75 with P(conclusion) <= 0.25, e.g. "a mammal
that isn't an animal". Clean data has a handful (genuinely odd objects);
misaligned or corrupted labels show up as hundreds. Cells DeepSeek never
labeled use d1-ultra's estimate.

    python3 tools/check_matrix.py
"""

from calibrate import load_labels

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
    ("Is it bigger than a house?", "Is it bigger than a car?"),
    ("Is it bigger than a car?", "Is it bigger than a person?"),
    ("Is it bigger than a person?", "Is it bigger than a dog?"),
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
    ("Is it a rodent?", "Is it a mammal?"),
    ("Is it a monkey or ape?", "Is it a mammal?"),
    ("Is it a job or occupation?", "Is it a person or a type of person?"),
    ("Is it royalty or nobility?", "Is it a person or a type of person?"),
    ("Is it a store or business?", "Is it a place people go to or visit?"),
]
PERSON = "Is it a person or a type of person?"
EXCLUDES = [
    ("Is it an animal?", "Is it man-made or manufactured?"),
    ("Is it bigger than a car?", "Can you hold it in one hand?"),
    ("Is it bigger than a house?", "Is it smaller than a cat?"),
    ("Can you fit it in your pocket?", "Is it bigger than a dog?"),
    ("Is it a person or a type of person?", "Is it a plant or part of a plant?"),
    ("Is it a place people go to or visit?", "Can you hold it in one hand?"),
]


def main():
    objects, questions, labels, _, decisions = load_labels()
    rows = {q: [(d if v is None else v) / 255 for v, d in zip(labels[i], decisions["d1"][i])] for i, q in enumerate(questions)}
    total = 0
    for kind, pairs, bad in (("=>", IMPLIES, lambda a, b: a >= 0.75 and b <= 0.25),
                             ("excludes", EXCLUDES, lambda a, b: a >= 0.75 and b >= 0.75)):
        for a, b in pairs:
            if a not in rows or b not in rows:
                continue
            # people are mammals but not "animals" in the everyday sense the labels use
            exempt = rows.get(PERSON, [0] * len(objects)) if (a, b) == ("Is it a mammal?", "Is it an animal?") else [0] * len(objects)
            hits = [o for o, pa, pb, x in zip(objects, rows[a], rows[b], exempt) if bad(pa, pb) and x < 0.75]
            total += len(hits)
            if hits:
                print(f"{len(hits):4}  {a} {kind} {b}: {', '.join(hits[:8])}{' ...' if len(hits) > 8 else ''}")
    print(f"{total} violations over {len(objects)} objects")


if __name__ == "__main__":
    main()
