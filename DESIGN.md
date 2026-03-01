# Djinn: 20 Questions on a Microcontroller

## The Game

Djinn plays 20 questions. The player thinks of an object, and the device asks yes/no questions to guess it. The twist: it runs entirely on a microcontroller (Raspberry Pi Pico), with no internet connection, no LLM at inference time. All the intelligence is baked into a precomputed probability matrix stored in flash.

## The Matrix

The core data structure is a 2D matrix of probabilities: `matrix[question][object]`. Each cell holds P(yes | object, question) -- the probability that a person would answer "yes" to that question if they were thinking of that object. For example, P(yes | "dog", "Is it a mammal?") = 0.95.

The matrix currently has 1866 objects and 273 questions, giving ~509K cells. Each cell is quantized to a uint8 (0-255), so the full matrix is ~509KB in flash.

### How the matrix was built

We used an LLM (GPT-OSS-120B via OpenRouter) to populate every cell. The prompt asks the model to answer as a normal person would, returning a float from 0.0 to 1.0. A Python script (`matrix.py`) parallelizes API calls across 50 workers, stores results in a SQLite database, and exports to CSV. A second script (`generate_header.py`) converts the CSV into a C header file with the matrix as a `const uint8_t` array, ready to compile into Pico firmware.

### Data quality issues we found

**Fallback values.** The original script silently wrote 0.5 for any API failure. This poisoned the matrix with ~240 junk entries -- questions like "Does it make noise?" for piano returning 0.5 instead of ~0.95. We removed the fallback entirely: failures now propagate, skip the DB write, and get reported at the end. Re-running the script automatically retries missing pairs.

**Duplicate objects.** Cosine similarity analysis over all ~1.7M object pairs revealed near-duplicate feature vectors. These fell into two categories:

- *Synonyms*: chapstick/lip balm, gravestone/headstone, rock/stone, comforter/duvet, smoke alarm/smoke detector, etc. These are literally the same thing with different names -- the game could never distinguish them.
- *Subsets*: acoustic guitar/guitar, pistol/gun, spaghetti/pasta, laptop/computer, cheeseburger/hamburger, etc. The specific item's vector is nearly identical to the general one.

We removed 33 objects total (keeping the more common or more general name), dropping from 1899 to 1866. A three-way cluster (dresser/wardrobe/armoire) was collapsed to just "dresser."

**Distinguishing similar-but-different objects.** After removing duplicates, the most similar remaining pairs were things like elephant/rhinoceros (cos=0.96), crow/raven, muffin/scone, goat/sheep. These are genuinely different objects that happen to share most properties. We added 8 new questions targeting these gaps: "Is it typically striped or spotted?", "Is it typically sweet rather than savory?", "Is it native to or strongly associated with Africa?", etc. After re-running the matrix, the top cosine similarity dropped from 0.97 to 0.95, and the 20th most similar pair sits at 0.94 (alpaca/llama). By rank ~320, similarity drops below 0.90.

We also compared two models (GPT-OSS-120B vs Gemini 3 Flash) on tricky edge cases like "Is a telescope primarily made of glass?" and "Is a piano primarily made of wood?" to sanity-check the probability calibration.

## The Algorithm

### Bayesian inference

At game time, the device maintains a probability distribution (posterior) over all 1866 objects, initialized to uniform. After each yes/no answer, it updates:

```
P(object | answers) ~ P(object) * product of likelihoods
```

For a "yes" answer to question q, the likelihood for object o is `matrix[q][o] / 255`. For "no", it's `(255 - matrix[q][o]) / 255`. Objects that agree with the answer get boosted; objects that disagree get suppressed.

### Question selection

The game picks the next question to maximize expected information gain (entropy reduction). A question that splits the remaining probability mass closest to 50/50 is the most informative. Questions where every surviving candidate would answer the same way are worthless and get skipped.

The Bayesian approach naturally handles the "hierarchy problem" -- broad questions like "Is it an animal?" are high-entropy splits early in the game when everything is possible, but become worthless once the posterior concentrates on a category. Specific questions like "Is it striped?" are useless early but become critical in the endgame when discriminating between similar objects.

## Hardware Constraints

The target is a Raspberry Pi Pico (or similar ARM Cortex-M0+ microcontroller):
- 264KB SRAM
- 2MB flash (up to 16MB with larger chips)
- No FPU, no OS, no network

The matrix lives in flash (read-only, ~509KB). The posterior array is 1866 floats in RAM (~7.5KB), or can be done in fixed-point to avoid floating-point emulation. Question selection requires iterating over all objects for each candidate question, but at these sizes it completes in milliseconds.

### Storage optimization (future)

The flat matrix works at current scale but is wasteful -- questions like "Is it a dinosaur?" are 0 for 1862 of 1866 objects. Possible approaches:

- **Sparse encoding**: store only nonzero entries for low-entropy questions. Most questions have >90% of entries below 0.1.
- **One level of soft clustering**: split into ~20 clusters with 50-80 shared broad questions for all objects, plus 30-50 targeted questions per cluster. At inference time, the posterior determines which cluster's questions to load from flash. No hard commitment to a cluster -- if posterior mass shifts, different cluster questions get loaded. This would cut effective matrix size roughly in half while improving discrimination of similar objects.
- **4-bit quantization**: the probability values are already coarse (mostly at levels like 0.0, 0.05, 0.1, 0.2, ..., 0.95, 1.0). 16 levels would lose almost nothing and halve storage again.

Deep hierarchical clustering was considered but rejected -- hard boundaries don't recover well from ambiguous early answers. One level of soft clustering preserves the Bayesian posterior's ability to shift between clusters as evidence accumulates.

## Project Files

- `objects.txt` -- comma-separated list of 1866 objects
- `questions.txt` -- comma-separated list of 273 yes/no questions
- `matrix.py` -- populates the probability matrix via LLM API calls, stores in SQLite, exports CSV
- `matrix.db` -- SQLite database of (object, question, probability) triples
- `matrix.csv` -- exported matrix (rows=questions, columns=objects)
- `generate_header.py` -- converts CSV to a C header (`matrix.h`) with uint8 quantization
- `matrix.h` -- auto-generated C header for Pico firmware
- `compare.py` -- model comparison script for calibration testing
