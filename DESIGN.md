# Djinn: 20 Questions on a Microcontroller

## The Game

Djinn plays 20 questions. The player thinks of an object, and the device asks yes/no questions to guess it. The twist: it runs entirely on a microcontroller (Raspberry Pi Pico), with no internet connection, no LLM at inference time. All the intelligence is baked into a precomputed probability matrix stored in flash.

## The Matrix

The core data structure is a 2D matrix of probabilities: `matrix[question][object]`. Each cell in `firmware/matrix.h` holds P(yes | object, question) -- the calibrated probability that a player would answer "yes" to that question if they were thinking of that object. For example, P(yes | "dog", "Is it a mammal?") ≈ 0.97.

The matrix currently has 1835 objects and 378 questions, giving ~694K cells. Each cell is quantized to a uint8 (0-255), so the full matrix is ~694KB in flash.

Yes answers are sparse: only 6.5% of cells lean yes, and 91% are confident no. The matrix stays dense anyway, because the no cells are what rule objects out, and a sparse store with a default "no" would only be compression. What mattered for accuracy was how much each cell is trusted (see *Calibration*).

### How the matrix was built

Every cell comes from the logprobs of a Yes/No answer token from DeepSeek-V4.1-Flash (`deepseek-flash`, thinking disabled, temperature 1 so the logprobs are unscaled): P(yes) = P("Yes") / (P("Yes") + P("No")). `data/matrix.py` stores results in SQLite (`logprobs` table) and exports `matrix.csv`; `generate_header.py` turns that into `firmware/matrix.h`.

Prompt layout follows DeepSeek's prefix cache, which we measured: hits come in 128-token blocks, and the last ~115-125 tokens before the point where a request diverges from a cached prefix are always billed as misses (cache hits cost 1/50 of misses). A shared prefix is only cached once two requests have shared it.

1. **List pass.** One request per object. The system prompt (instructions plus every question, numbered) is identical for all objects and goes first; the object name goes last. So ~95% of input tokens are cache hits and each object misses only ~130 tokens. The prompt is padded with `" -"` tokens so the shared prefix ends where the cache can use it. The model answers `N. Yes` per line; each line's answer token gives that cell.
2. **Cell pass.** One question per request. In a pilot against a thinking-mode reference, asking questions one at a time was more accurate than the list (97.5% vs 96.3%). The list also degrades for questions late in the list. But a single-question prompt is shorter than the uncacheable tail, so every request pays full price. We use it for the ~6% of cells the list pass wasn't confident about (p strictly between 0.02 and 0.98), and for every cell the engine actually asks about when that object is the answer (`simulate.py --asked-out` → `matrix.py --cells`). Re-asked that way, 8% of confident list cells flipped.

3. **Second opinions.** For the cells games actually use, a thinking-mode verdict (`matrix.py --think`, batched per object). After reasoning the answer's logprobs are all 0 or 1, so it's a hard y/n stored in `data/second_opinions.csv`. Thinking doesn't settle disputed cells: on cells players contradicted, it sided with the player only 54% of the time. But it flags them. Averaged with the logprob label, a disputed cell lands near 0.5 and stops misleading the engine. Which cells: every cell asked when simulated players (calibrated answers plus 5% random flips, 5 games per object) play each object, so real games' side paths are covered too. ~140K cells (20% of the matrix) cover ~95% of what real games ask, at ~$4e-5 each. Reasoning output is nearly all of that; the prompts are too short to cache.

4. **d1-ultra.** Liquid's `liquid/d1-ultra` decision model, through OpenRouter's Decisions API (`data/decisions.py`, exports `data/d1_ultra.csv`). It answers a yes/no question with a probability from one forward pass and bills input tokens only, so the whole matrix cost $0.70 and took ~2 minutes. On its own it hedges more than the DeepSeek labels. But as an independent estimate it's as good as the thinking second opinions (held-out log loss 0.162 vs 0.164) and covers every cell, and the two combined beat both (0.142). Five decision models were compared as labelers on 23.6K cells; d1-ultra was best by a clear margin (calibrated log loss 0.191; jev-1.14 0.217, pplx-decider-v1.2 0.222, d1 0.260, microsoft-decision-1 0.295, pplx-decider-flash 0.323).

The logprob matrix cost about $2 to build (output tokens dominate), second opinions about $6, and d1-ultra $0.70. `tools/check_matrix.py` checks implications that must hold (mammal ⇒ animal, fits in a pocket ⇒ holdable in one hand); the current matrix has ~30 violations, all genuinely odd objects (toy dinosaur, ski as "worn on your feet").

### Data quality issues we found

(This section describes the earlier GPT-OSS-120B matrix, built by asking for a 0.0-1.0 number per cell.)

**Fallback values.** The original script silently wrote 0.5 for any API failure. This poisoned the matrix with ~240 junk entries -- questions like "Does it make noise?" for piano returning 0.5 instead of ~0.95. We removed the fallback entirely: failures now propagate, skip the DB write, and get reported at the end. Re-running the script automatically retries missing pairs.

**Duplicate objects.** Cosine similarity analysis over all ~1.7M object pairs revealed near-duplicate feature vectors. These fell into two categories:

- *Synonyms*: chapstick/lip balm, gravestone/headstone, rock/stone, comforter/duvet, smoke alarm/smoke detector, etc. These are literally the same thing with different names -- the game could never distinguish them.
- *Subsets*: acoustic guitar/guitar, pistol/gun, spaghetti/pasta, laptop/computer, cheeseburger/hamburger, etc. The specific item's vector is nearly identical to the general one.

We removed 33 objects total (keeping the more common or more general name), dropping from 1899 to 1866. A three-way cluster (dresser/wardrobe/armoire) was collapsed to just "dresser."

**Distinguishing similar-but-different objects.** After removing duplicates, the most similar remaining pairs were things like elephant/rhinoceros (cos=0.96), crow/raven, muffin/scone, goat/sheep. These are genuinely different objects that happen to share most properties. We added 8 new questions targeting these gaps: "Is it typically striped or spotted?", "Is it typically sweet rather than savory?", "Is it native to or strongly associated with Africa?", etc. After re-running the matrix, the top cosine similarity dropped from 0.97 to 0.95, and the 20th most similar pair sits at 0.94 (alpaca/llama). By rank ~320, similarity drops below 0.90.

We also compared two models (GPT-OSS-120B vs Gemini 3 Flash) on tricky edge cases like "Is a telescope primarily made of glass?" and "Is a piano primarily made of wood?" to sanity-check the probability calibration.

**The shipped matrix only had the first 91 questions.** Before this rework, `matrix.csv` held questions 0-90 of the 273 in `questions.txt`. Every question about furniture, tools, electronics, materials, colors and most sizes was missing, though most objects are man-made. Together with the old split-the-candidates selection, this left ~92K object pairs (J < 6, below) that the question set could barely tell apart. The current matrix leaves 5.

**Confusable pairs, measured.** For objects a and b, J(a, b) = sum over questions of (p_a - p_b)(logit p_a - logit p_b), with the engine's noise floor applied, is the total evidence the whole question set could ever give for telling them apart; one clean distinguishing question is worth ~6.

**Mining for new questions.** Three rounds, each generated by DeepSeek (thinking) from where the engine struggles, then hand-filtered for questions that are concrete, general and not near-duplicates:
- 42 from the most confusable pairs by J (backrest, sleeves, hooves, grows underground, carbonated, has pages, ...).
- 51 from *low-information states*: a numpy replica of the engine plays every object and logs posteriors where no question is worth even 0.5 bits. These were grab-bags of unrelated man-made things (air filter, binder, clipboard, cymbal, prism), so the new questions are size anchors and parts (larger than a shoebox? fits in a backpack? has a hinge, zipper, narrow neck), where things live (kept in a drawer, in a bag) and what they do (liquid or gas flows through it, stores data).
- 14 for the sibling clusters left after that (planets, farm animals, car types, balls, birds): webbed feet, long neck, do people ride it, built for speed, ...

Only the matrix and simulations were used to pick these, never evaluation games.

**Duplicates and ambiguous names.** Removed ~30 true synonyms and plurals (welcome mat/door mat, briefs/underpants, chopstick/chopsticks, carpet/rug, carousel/merry-go-round, ...), keeping general/specific pairs like ball/soccer ball. 27 names that ordinary people read two ways got qualifiers ("drum stick", "cooking pot", "shot of liquor", "bar (pub)", "quarter (coin)", "tablet computer").

## The Algorithm

### Bayesian inference

At game time, the device maintains a probability distribution (posterior) over all 1866 objects, initialized to uniform. After each yes/no answer, it updates:

```
P(object | answers) ~ P(object) * product of likelihoods
```

For a "yes" answer to question q, the likelihood for object o is p = `NOISE_EPS + (1 - 2 * NOISE_EPS) * matrix[q][o] / 255`; for "no" it's 1 - p. The matrix already holds calibrated P(player says yes), so `NOISE_EPS` (0.01) is only a safety floor. Scores are kept as integer log-likelihoods.

### Calibration

A raw logprob label isn't the probability a player says yes. In ~18K logged answers from LLM-player games (`tools/calibrate.py`):
- cells labeled a clear no (p < 0.02) were contradicted 2.3% of the time, and clear yes cells 6%;
- anything in between was close to a coin flip (a label of 0.05 drew "yes" 21% of the time, 0.9 only ~70%);
- questions ranged from never contradicted ("Does it have fur or hair?") to 20-36% ("Is it found in an office or school?", read far more broadly by players than by the labeler).

The old uniform 10% noise threw away evidence on the crisp ~95% of cells and over-trusted the fuzzy ones. `calibrate.py` fits P(yes | cell, question) = lo_q + (hi_q - lo_q) * shape(cell): a monotone curve over the cell (isotonic), with per-question clear-no / clear-yes rates shrunk toward the global ones. There's one model for cells with a second opinion (clear cells contradicted 1.4% / 3.2%), one for cells without (2.3% / 5.7%), and one for d1-ultra. A cell's probability averages the DeepSeek and d1-ultra estimates in logit space. `generate_header.py` bakes it into `matrix.h`. Only training-split games are used (`eval_runs/train_*.jsonl` and the benchmark-target runs), never dev or held-out ones.

### Question selection

The game asks the question with the most expected information about the object: the mutual information between the answer and the object under the current posterior, H(P(yes)) - sum_o P(o) H(P(yes | o)). That prefers questions that split the posterior mass evenly *and* that each candidate answers confidently. Only objects within 13 bits of the leader are summed over, which is all of them early in the game and a few dozen later.

The old engine counted every object within a fixed score window equally and asked whatever split them closest to 50/50. That window held nearly everything for the first ~15 questions, so the first 10 questions were the same in every game whatever the answers.

### Skip and undo

**Skip** (button, or `?` / `s` over serial) marks the question as asked and changes nothing else. It costs no move. It's for questions the player can't answer, and those are mostly the subjective ones that cause contradictions. **Undo** (button, or `u`) takes back the most recent answer, skip or "no" to a guess, using a move history: scores are plain sums, so subtracting an answer restores the exact state. The next move then re-asks that question or makes that guess again.

### Guessing

The engine guesses once the leading object holds `GUESS_CONFIDENCE` (0.6) of the posterior, and always guesses after `MAX_QUESTIONS` (40) moves. A wrong guess eliminates that object and uses up one move; the engine may guess again right away if the next object is confident enough. (The old rule needed a 3000-point lead that never happened, so every game was 40 questions and one guess.) `GUESS_CONFIDENCE` was tuned with `tools/simulate.py`: win rate within 20 moves is flat from 0.4 to 0.6, and 0.6 halves wrong guesses.

We also tried looking two questions ahead once ≤300 objects remain (of the 12 best questions, take the one that also sets up the most informative follow-up), as a cheap form of tree search. In the C engine it moved within-20 by +0.4 points, within noise, while wrong guesses rose, so it was dropped. A fixed decision tree would do worse still: it can't recover from a contradicted early answer, which the posterior handles naturally.

The Bayesian approach naturally handles the "hierarchy problem" -- broad questions like "Is it an animal?" are high-entropy splits early in the game when everything is possible, but become worthless once the posterior concentrates on a category. Specific questions like "Is it striped?" are useless early but become critical in the endgame when discriminating between similar objects.

## Hardware Constraints

The djinn v1 board (LibrePCB project, separate from this repo) is a Waveshare RP2350-Zero:
- 520KB SRAM, 4MB flash, Cortex-M33 with FPU; no OS, no network
- SSD1306 0.91" 128x32 OLED on I2C: SDA = GP4, SCL = GP5
- Buttons to GND (internal pull-ups): yes = GP27, no = GP26, undo = GP28, skip = GP29
- CR2 cell (Keystone 1011) feeding the 3V3 rail through an SS12D00 slide switch

The engine is integer-only, so it also runs on an RP2040 Pico.

The matrix lives in flash (read-only, ~694KB). Game-time math is integer only: lookup tables for log-likelihoods, entropies and posterior weights are built once at boot. The firmware builds to 810KB of flash (19%) and 34KB of RAM (6%) on the RP2350-Zero, so the object list could grow several-fold. Picking the first question is the heaviest step, ~690K multiply-adds over all objects and questions.

### Storage optimization (future)

The flat matrix works at current scale but is wasteful -- questions like "Is it a dinosaur?" are 0 for nearly every object. Possible approaches:

- **Sparse encoding**: store only nonzero entries for low-entropy questions. Most questions have >90% of entries below 0.1.
- **One level of soft clustering**: split into ~20 clusters with 50-80 shared broad questions for all objects, plus 30-50 targeted questions per cluster. At inference time, the posterior determines which cluster's questions to load from flash. No hard commitment to a cluster -- if posterior mass shifts, different cluster questions get loaded. This would cut effective matrix size roughly in half while improving discrimination of similar objects.
- **4-bit quantization**: the probability values are already coarse (mostly at levels like 0.0, 0.05, 0.1, 0.2, ..., 0.95, 1.0). 16 levels would lose almost nothing and halve storage again.

Deep hierarchical clustering was considered but rejected -- hard boundaries don't recover well from ambiguous early answers. One level of soft clustering preserves the Bayesian posterior's ability to shift between clusters as evidence accumulates.

## Project Files

- `data/objects.txt` -- comma-separated list of 1835 objects
- `data/questions.txt` -- comma-separated list of 378 yes/no questions
- `data/matrix.py` -- populates the matrix from DeepSeek logprobs plus second opinions (key `DEEPSEEK_API_KEY` in `.env`), stores in `matrix.db`, exports CSVs
- `data/matrix.csv` -- logprob labels (rows=questions, columns=objects); `data/second_opinions.csv` -- thinking-mode verdicts (blank where none)
- `data/decisions.py` -- labels every cell with d1-ultra via OpenRouter (key `OPENROUTER_API_KEY` in `.env`); `data/d1_ultra.csv` -- its export
- `data/calibration.json` -- output of `tools/calibrate.py`
- `tools/generate_header.py` -- calibrates and quantizes the CSVs into a C header (`firmware/matrix.h`)
- `tools/check_matrix.py` -- implication checks on `matrix.csv`
- `firmware/game.h` -- the engine; `firmware/firmware.ino` -- display, buttons and serial
- `tools/host/` -- Arduino stubs that build `firmware.ino` unmodified for the desktop, with Serial on stdin/stdout
- `tools/simulate.py` -- free, fast games: host firmware vs. a player that answers from the matrix with noise
- `tools/eval_asker.py` -- real games: host firmware vs. DeepSeek players who know only their secret word
- `nspire/` -- the same engine as a TI-Nspire CX II Lua program, with its build script and USB uploader (see `nspire/README.md`)
- `web/` -- the calculator version as a static web page, pixel for pixel (see `web/README.md`)

## Evaluation

`tools/eval_asker.py` plays the host-built firmware against DeepSeek-V4.1-Flash agents (thinking mode). Each agent sees only its secret word and the device's serial output, and answers y/n. The player prompt is the same throughout.

Target splits in `eval_runs/`: `train` (199) and `benchmark` (100) games are training data for calibration; `dev300` is for choosing between changes; `final300` (300 objects never used for anything) is the honest estimate.

| | Wins | Within 20 moves | Median / mean moves | First guess right |
|---|---|---|---|---|
| Original engine + 91-question matrix (benchmark) | 18% | 0% | 40 / 40 | 18% |
| Round 1: MI engine + DeepSeek matrix (held-out 100) | 95% | 65% | 17 / 19.1 | 63% |
| Round 2, dev300 before second opinions | 97% | 78% | 14 / 16.0 | 60% |
| **Round 2, final300 (fresh)** | **99%** | **92%** | **12 / 13.6** | **78%** |

What each round-2 step bought, on the same targets (dev, 100 then 300):
- calibration: within-20 61% → 74%
- new questions, dedupe and renames: → 83%
- second opinions: 78% → 86% → 89% as coverage of asked cells went 57% → 84%
- split calibration plus 95% coverage: → 92%
- final refit: → 94%

Players now contradict ~2.5% of the cells the engine asks, down from ~10%.

**Decision-model players.** DeepSeek players think with the whole game in context and agree closely with DeepSeek labels, which flatters the asker. `eval_asker.py --model <OpenRouter decision model>` instead asks a decision model each question on its own and answers yes if P(yes) ≥ 0.5: one consistent person. (`--sample` answers yes with probability P instead, like a random person from a crowd, but that makes every borderline cell a coin flip; 11% of sampled answers went against the model's own lean.) Decision players accept a guess only at P ≥ 0.9: right guesses all scored ≥ 0.95, while d1 accepted near-misses like "bridge" → "Golden Gate Bridge" at 0.56-0.94. They cost ~$0.005 per 200 games; DeepSeek remains the default player. Never use d1-ultra as a player, since it labels the matrix.

Adding d1-ultra to the matrix helped every player on dev300 (within 20 moves: DeepSeek 94% → 97%, greedy d1 66% → 76%, greedy pplx-decider 78% → 89%). The shipped calibration also includes greedy d1 training games. That makes the engine slightly more cautious, which helps noisier players (d1 76% → 83%) and leaves DeepSeek unchanged within noise.

Final, on `final300` with the shipped build:

| Player | Wins | Within 20 | Median / mean moves | First guess right |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash (chat) | 99.7% | 94% | 12 / 13.2 | 91% |
| perplexity/pplx-decider-v1.2 (unrelated to Liquid) | 100% | 95% | 13 / 13.6 | 72% |
| liquid/d1 | 97% | 88% | 13 / 14.4 | 63% | Remaining slow games mostly have two or three of those early (e.g. players saying an ashtray isn't "hollow or empty inside"), on cells both labelers agreed on.
