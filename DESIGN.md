# Djinn: 20 Questions on a Microcontroller

## The Game

Djinn plays 20 questions. The player thinks of an object, and the device asks yes/no questions to guess it. The twist: it runs entirely on a microcontroller (Raspberry Pi Pico), with no internet connection, no LLM at inference time. All the intelligence is baked into a precomputed probability matrix stored in flash.

## The Matrix

The core data structure is a 2D matrix of probabilities: `matrix[question][object]`. Each cell in `firmware/matrix.h` holds P(yes | object, question) -- the calibrated probability that a player would answer "yes" to that question if they were thinking of that object. For example, P(yes | "dog", "Is it a mammal?") ≈ 0.97.

The matrix currently has 2000 objects and 414 questions, giving 828K cells. Each cell is quantized to a uint8 (0-255), so the full matrix is ~828KB in flash.

Yes answers are sparse: only 6.5% of cells lean yes, and 91% are confident no. The matrix stays dense anyway, because the no cells are what rule objects out, and a sparse store with a default "no" would only be compression. What mattered for accuracy was how much each cell is trusted (see *Calibration*).

### How the matrix was built

Every cell comes from the logprobs of a Yes/No answer token from DeepSeek-V4.1-Flash (`deepseek-flash`, thinking disabled, temperature 1 so the logprobs are unscaled): P(yes) = P("Yes") / (P("Yes") + P("No")). `data/matrix.py` stores results in SQLite (`logprobs` table) and exports `matrix.csv`; `generate_header.py` turns that into `firmware/matrix.h`.

Prompt layout follows DeepSeek's prefix cache, which we measured: hits come in 128-token blocks, and the last ~115-125 tokens before the point where a request diverges from a cached prefix are always billed as misses (cache hits cost 1/50 of misses). A shared prefix is only cached once two requests have shared it.

1. **List pass.** One request per object. The system prompt (instructions plus every question, numbered) is identical for all objects and goes first; the object name goes last. So ~95% of input tokens are cache hits and each object misses only ~130 tokens. The prompt is padded with `" -"` tokens so the shared prefix ends where the cache can use it. The model answers `N. Yes` per line; each line's answer token gives that cell.
2. **Cell pass.** One question per request. In a pilot against a thinking-mode reference, asking questions one at a time was more accurate than the list (97.5% vs 96.3%). The list also degrades for questions late in the list. But a single-question prompt is shorter than the uncacheable tail, so every request pays full price. We use it for the ~6% of cells the list pass wasn't confident about (p strictly between 0.02 and 0.98), and for every cell the engine actually asks about when that object is the answer (`simulate.py --asked-out` → `matrix.py --cells`). Re-asked that way, 8% of confident list cells flipped.

3. **Second opinions.** For the cells games actually use, a thinking-mode verdict (`matrix.py --think`, batched per object). After reasoning the answer's logprobs are all 0 or 1, so it's a hard y/n stored in `data/second_opinions.csv`. Thinking doesn't settle disputed cells: on cells players contradicted, it sided with the player only 54% of the time. But it flags them. Averaged with the logprob label, a disputed cell lands near 0.5 and stops misleading the engine. Which cells: every cell asked when simulated players (calibrated answers plus 5% random flips, 5 games per object) play each object, so real games' side paths are covered too. ~140K cells (20% of the matrix) cover ~95% of what real games ask, at ~$4e-5 each. Reasoning output is nearly all of that; the prompts are too short to cache.

4. **d1-ultra.** Liquid's `liquid/d1-ultra` decision model, through OpenRouter's Decisions API (`data/decisions.py`). It answers a yes/no question with a probability from one forward pass and bills input tokens only, so the whole matrix costs about $0.70 per pass and takes a few minutes. Every cell is asked in two orders: object by object (the object is the shared state, its questions batched 100 at a time; `data/d1_ultra.csv`) and question by question (the question is the state, objects batched; `data/d1_ultra_q.csv`). The two reads agree on 99.3% of cells and differ on the shaky ones (is a lime "alive"?). Their mean in log-odds beats either alone on held-out games, alone (log loss 0.160 vs 0.169 object order / 0.192 question order on dev300) and combined with DeepSeek (0.113 vs 0.116). On its own it hedges more than the DeepSeek labels. But as an independent estimate it's as good as the thinking second opinions (held-out log loss 0.162 vs 0.164) and covers every cell, and the two combined beat both (0.142). Five decision models were compared as labelers on 23.6K cells; d1-ultra was best by a clear margin (calibrated log loss 0.191; jev-1.14 0.217, pplx-decider-v1.2 0.222, d1 0.260, microsoft-decision-1 0.295, pplx-decider-flash 0.323).

5. **Decision-model second opinions.** For the cells games actually ask, two more decision models: nace-ai's Drex Max and respan's Span-02 (`data/decisions.py --model ... --cells`), each read in both orders like d1-ultra (`data/drex_max.csv`, `drex_max_q.csv`, `span_02.csv`, `span_02_q.csv`, blank elsewhere; both take at most 16 questions per request). They were picked on dev games. Each candidate's P(yes), logged when it played, was scored on cells the evaluation players also asked, averaged in log-odds with the engine's own estimate. Drex Max plus Span-02 was the best pair (log loss 0.142 → 0.129 on 8.2K cells) because their mistakes differ: pplx-decider and Drex Max err alike, so that pair added less than either one alone. The labeling wording ("someone is thinking of X") beat the player wording for both. As with the thinking second opinions, the cells come from simulated games (three per object, calibrated answers with 4% flips) plus every cell asked in logged games, except on held-out targets. Two more simulation passes on the rebuilt engine caught the cells its new paths reach. That's 115,631 cells (14% of the matrix), covering 87% of what simulated games ask and 86-92% of what held-out games asked.

The logprob matrix cost about $2 to build (output tokens dominate), second opinions about $6, d1-ultra $1.05 for both orders, and the decision-model second opinions $1.64 for all four reads. Cells added in the October 2026 audit and the question round after it (325 new objects, 44 new questions: ~203K cells) have d1-ultra labels only, by choice: for an independent player (pplx-decider), d1-ultra's two reads alone predict answers as well as d1-ultra plus DeepSeek (held-out log loss 0.137 vs 0.139); most of what DeepSeek adds shows up with DeepSeek players, who agree with their own model's labels. `data/matrix.py --export-only` leaves those cells blank in `matrix.csv`, and calibration uses d1-ultra alone for them.

`tools/check_matrix.py` checks implications that must hold (mammal ⇒ animal, fits in a pocket ⇒ holdable in one hand, rodent ⇒ mammal, job ⇒ person); the current matrix has 32 violations, all genuinely odd objects (toy dinosaur, ski as "worn on your feet", shrimp as food rather than alive). People are exempt from mammal ⇒ animal: d1-ultra calls a doctor a mammal but not an animal, which is the everyday reading.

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

**The October 2026 audit.** Both lists were read end to end and checked against the matrix (object pairs the whole question set can barely tell apart, by J below; question pairs whose columns correlate above 0.85):
- **160 objects removed.** Near-duplicates people rarely think of on their own (outdoor grill/grill, cereal and soup bowl/bowl, Lego set/Lego brick, wireless and mechanical keyboard/computer keyboard, lawn, patio and camping chair/folding chair, three kinds of tape/tape), obscure accessories and parts (lens cap, lint trap, headrest, gas cap, chopstick wrapper), and "chest" (also a body part). Common twins stay (dime/nickel, wedding ring/ring, movie ticket/ticket): removed, a player thinking of one would lose.
- **15 renamed** to everyday or unambiguous names: fireplace (was fireplace mantle), milk, water, butter, honey, paint, bear, boot, clock, DVD player, power strip, hot glue gun, paperweight, desktop computer (absorbing computer tower), and muffler (car), which a player took for a scarf.
- **325 common things added**, to 2000: people, jobs and characters (doctor, teacher, firefighter, pirate, astronaut, Santa Claus, snowman, robot; king, queen and knight carry qualifiers after players took them for a playing card and a chess piece), places (zoo, farm, airport, supermarket, playground, swimming pool, city), generic animals and plants (fish, bird, insect, tree, worm) and more animals (reindeer, leopard, woolly mammoth), weather and nature (rain, wind, sand, snowflake), body parts, kitchen staples (salt, sugar, flour, ketchup), dishes, fruit and vegetables, and household things (laptop, mug, drinking glass, stove, shower, stairs, typewriter, CD).
- **8 questions removed**, each a near-copy of another across all objects: bigger than a horse (vs a car, r = 0.97), larger than a bicycle (vs a person), smaller than a baseball (vs your hand), edible (vs food or drink), does it fly (vs fly or travel through the air), served at a restaurant, used for sitting, and found in an office or school (read far more broadly by players than by labelers).
- **18 questions added**, mostly for the new categories: person, job, uniform, royalty, can it talk, a place people visit, store or business, found on a farm, used in emergencies, cooking ingredient, baby or young version, rodent, monkey or ape, blue, rings around it, and associated with Mexico / Italy / China or Japan.

In simulation the new objects play as well as the old (wins 98.1% vs 98.4%, within 20 moves 71% vs 73%, calibrated player with 4% flips).

**Question round after the audit.** Mined from the new matrix and from simulated games only (never held-out games): the pairs the question set could barely separate (nickel/quarter/dime, credit/debit card, king/queen, minivan/SUV, sunrise/sunset, bee/wasp, the planets), people that blurred together (scientist/librarian, detective/spy), missing colors, and new objects that played slowly (judge, librarian, spy, supermarket, flour, kimchi). 31 candidates were written for them and labeled with d1-ultra in both orders ($0.18), then checked one by one: which objects each says yes to, which hard pairs it separates, and its correlation with the existing questions. Five were dropped as too subjective or redundant ("is it a general name that covers many kinds" said yes to 559 objects including cheese and salad). Four were reworded: "usually thought of as male / female" pulled in job stereotypes (nurse, doctor) and became "specifically male (like a king or a bull)" / "specifically female (like a queen or a hen)"; "performs for an audience" caught instruments and became "a performer or entertainer". "Associated with China or Japan" became "East Asia (China/Japan/Korea)" so kimchi fits. 26 were added: coin value (two), borrowing money, sliding doors, the morning, honey, a pit or stone, grows on a tree, farther from the Sun than Earth, solves crimes, teaches, weddings, the United States, digging, yellow, purple, leads or governs, law or courts, buy food there, a powder, catching fish or animals, dancing, specifically male / female, a science laboratory, a performer.

The round was neutral in play: on 260 dev targets, within 20 moves stayed at 93.1% for pplx-decider and Drex Max and moved 86.5% → 84.2% for Haiku (wins 96.9% → 98.5%), all within noise; on the 200 training-split targets (mostly new objects) pplx-decider stayed at 98.5%. The new questions came up only ~0.3 times a game and players almost never contradicted them (3 of 112), so they stay. The reason they can't move the numbers is in *Evaluation*: slow games are caused by contradicted cells, not missing questions.

## The Algorithm

### Bayesian inference

At game time, the device maintains a probability distribution (posterior) over all objects, initialized to uniform. After each yes/no answer, it updates:

```
P(object | answers) ~ P(object) * product of likelihoods
```

For a "yes" answer to question q, the likelihood for object o is p = `NOISE_EPS + (1 - 2 * NOISE_EPS) * matrix[q][o] / 255`; for "no" it's 1 - p. The matrix already holds calibrated P(player says yes), so `NOISE_EPS` (0.01) is only a safety floor. Scores are kept as integer log-likelihoods.

### Calibration

A raw logprob label isn't the probability a player says yes. In ~18K logged answers from LLM-player games (`tools/calibrate.py`):
- cells labeled a clear no (p < 0.02) were contradicted 2.3% of the time, and clear yes cells 6%;
- anything in between was close to a coin flip (a label of 0.05 drew "yes" 21% of the time, 0.9 only ~70%);
- questions ranged from never contradicted ("Does it have fur or hair?") to 20-36% ("Is it found in an office or school?", read far more broadly by players than by the labeler).

The old uniform 10% noise threw away evidence on the crisp ~95% of cells and over-trusted the fuzzy ones. `calibrate.py` fits P(yes | cell, question) = lo_q + (hi_q - lo_q) * shape(cell): a monotone curve over the cell (isotonic), with per-question clear-no / clear-yes rates shrunk toward the global ones. There's one model for cells with a second opinion (clear cells contradicted 1.4% / 3.2%), one for cells without (2.3% / 5.7%), and one each for d1-ultra, Drex Max and Span-02, whose input is the log-odds mean of the model's two reads. A cell's probability averages every estimate it has in logit space, with equal weights: DeepSeek's (cells added since the audit have none), d1-ultra's, and the two decision-model second opinions where the cell has them. On 22.7K held-out dev answers from six players that label nothing (Haiku, jev, GPT-6 Luna, d1.1, Mercury, Clef), adding the second opinions cut log loss from 0.184 to 0.166, and every player gained. Doubling Drex Max's weight scored 0.165, too small a gain to justify a tuned weight. `generate_header.py` bakes it into `matrix.h`. Only training-split games are used (`eval_runs/train_*.jsonl` and the benchmark-target runs), never dev or held-out ones.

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

The matrix lives in flash (read-only, ~828KB). Game-time math is integer only: lookup tables for log-likelihoods, entropies and posterior weights are built once at boot. The firmware builds to 947KB of flash (22%) and 35KB of RAM (6%) on the RP2350-Zero, so the object list could grow several-fold. Picking the first question is the heaviest step, ~828K multiply-adds over all objects and questions.

### Storage optimization (future)

The flat matrix works at current scale but is wasteful -- questions like "Is it a dinosaur?" are 0 for nearly every object. Possible approaches:

- **Sparse encoding**: store only nonzero entries for low-entropy questions. Most questions have >90% of entries below 0.1.
- **One level of soft clustering**: split into ~20 clusters with 50-80 shared broad questions for all objects, plus 30-50 targeted questions per cluster. At inference time, the posterior determines which cluster's questions to load from flash. No hard commitment to a cluster -- if posterior mass shifts, different cluster questions get loaded. This would cut effective matrix size roughly in half while improving discrimination of similar objects.
- **4-bit quantization**: the probability values are already coarse (mostly at levels like 0.0, 0.05, 0.1, 0.2, ..., 0.95, 1.0). 16 levels would lose almost nothing and halve storage again.

Deep hierarchical clustering was considered but rejected -- hard boundaries don't recover well from ambiguous early answers. One level of soft clustering preserves the Bayesian posterior's ability to shift between clusters as evidence accumulates.

## Project Files

- `data/objects.txt` -- comma-separated list of 2000 objects
- `data/questions.txt` -- comma-separated list of 414 yes/no questions
- `data/matrix.py` -- populates the matrix from DeepSeek logprobs plus second opinions (key `DEEPSEEK_API_KEY` in `.env`), stores in `matrix.db`, exports CSVs (`--export-only` without API calls, leaving unlabeled cells blank)
- `data/matrix.csv` -- logprob labels (rows=questions, columns=objects); `data/second_opinions.csv` -- thinking-mode verdicts (blank where none)
- `data/decisions.py` -- labels every cell with d1-ultra via OpenRouter (key `OPENROUTER_API_KEY` in `.env`), in object order (`data/d1_ultra.csv`) or question order (`--order question`, `data/d1_ultra_q.csv`); with `--model nace-ai/drex-max` or `respan/span-02` and `--cells`, second opinions on chosen cells (`data/drex_max.csv`, `data/span_02.csv` and their `_q` twins)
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

`tools/eval_asker.py` plays the host-built firmware against LLM agents. Each agent sees only its secret word and the device's serial output, and answers y/n. The player prompt is the same throughout. Rounds 1-3 used DeepSeek-V4.1-Flash agents (thinking mode); since the October 2026 audit the default is Claude Haiku 5.5 at high effort (see *Players* below).

Target splits in `eval_runs/`: `train` (199), `benchmark` (100) and `train_v5` (200, mostly objects added in the audit) games are training data for calibration; `dev300` is for choosing between changes; `final300` (300 objects never used for anything) and `new200` (200 objects added in the audit, never trained on) are the honest estimates.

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

**Decision-model players.** DeepSeek players think with the whole game in context and agree closely with DeepSeek labels, which flatters the asker. `eval_asker.py --model <OpenRouter decision model>` instead asks a decision model each question on its own and answers yes if P(yes) ≥ 0.5: one consistent person. (`--sample` answers yes with probability P instead, like a random person from a crowd, but that makes every borderline cell a coin flip; 11% of sampled answers went against the model's own lean.) Decision players accept a guess only at P ≥ 0.9: right guesses all scored ≥ 0.95, while d1 accepted near-misses like "bridge" → "Golden Gate Bridge" at 0.56-0.94. They cost ~$0.005 per 200 games; DeepSeek remains the default player. Never use d1-ultra, Drex Max or Span-02 as a player, since they label the matrix.

Adding d1-ultra to the matrix helped every player on dev300 (within 20 moves: DeepSeek 94% → 97%, greedy d1 66% → 76%, greedy pplx-decider 78% → 89%). The shipped calibration also includes greedy d1 training games. That makes the engine slightly more cautious, which helps noisier players (d1 76% → 83%) and leaves DeepSeek unchanged within noise.

Final, on `final300` with the round-3 build:

| Player | Wins | Within 20 | Median / mean moves | First guess right |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash (chat) | 99.7% | 94% | 12 / 13.2 | 91% |
| perplexity/pplx-decider-v1.2 (unrelated to Liquid) | 100% | 95% | 13 / 13.6 | 72% |
| liquid/d1 | 97% | 88% | 13 / 14.4 | 63% | Remaining slow games mostly have two or three of those early (e.g. players saying an ashtray isn't "hollow or empty inside"), on cells both labelers agreed on.

**Players.** Claude Haiku 5.5 (OpenRouter, the user's own key) labeled none of the matrix, so unlike a DeepSeek player it isn't graded against its own model's labels. At its default (medium) effort it was a careless player: 87% wins on final300, and the other players sided with DeepSeek on 191 of 260 cells where the two disagreed (a tent "not related to camping", a crib "not furniture"). At high effort (`--effort high`, now the default for Claude players) it agrees with DeepSeek on 95% of shared cells, more than any other pair of players, and where the two still disagree the others side with Haiku 26 to 19. It costs ~$0.12 per 100 games. Its numbers run a little below DeepSeek's (fewer games within 20) for the honest reason that DeepSeek players agree with the DeepSeek-labeled matrix.

**After the October 2026 audit** (2000 objects, 388 questions; new cells labeled by d1-ultra alone; calibration refit with the `train_v5` Haiku games). Same targets and players before and after, on the 271 `final300` targets still in the list:

| Player, build | Wins | Within 20 | Median / mean moves | First guess right |
|---|---|---|---|---|
| Haiku 5.5, round 3 (1835 objects) | 98.2% | 86.3% | 13 / 14.6 | 72.7% |
| **Haiku 5.5, after the audit (2000)** | **98.2%** | **88.2%** | **13 / 15.0** | **76.4%** |
| pplx-decider, round 3 | 98.9% | 94.5% | 13 / 13.5 | 73.1% |
| **pplx-decider, after the audit** | **100%** | **95.2%** | **13 / 13.7** | **74.9%** |

And on `new200`, objects added in the audit and never trained on: Haiku 5.5 98% wins, 82% within 20, 73% first guess right; pplx-decider 100%, 94.5%, 79.5%. New objects are a little harder for Haiku. Two of its four losses there are telling: "tree" (the engine kept guessing oak, maple, willow and palm tree first, the generic-vs-specific problem) and "magician" (guessed "judge"; people are a new category). Accepted near-misses fell (final300, pplx: 3 to 0), largely because the audit removed the twins they landed on (dining table, throw blanket, latex glove).

**Decision-model players, October 2026.** OpenRouter now lists decision models with `/api/v1/models?output_modalities=decisions`. Every one that answers yes/no ("noul") questions was played on 260 `dev300` targets with the 388-question build (jev-1.14 is still the newest jev):

| Player | Wins | Within 20 | First guess right | Contradicts the matrix | Cost / 260 games |
|---|---|---|---|---|---|
| perplexity/pplx-decider-v1.2 | 100% | 93% | 79% | 3.7% | $0.009 |
| nace-ai/drex-max (now a labeler) | 100% | 93% | 79% | 3.3% | $0.027 |
| liquid/d1.1 (same family as the labeler) | 99% | 93% | 77% | 3.8% | $0.005 |
| typesafe/jev-1.14 | 99% | 90% | 70% | 4.5% | $0.052 |
| openai/gpt-6-luna-decisions | 100% | 88% | 65% | 5.2% | $0.076 |
| inception/mercury-decide | 98% | 88% | 75% | 4.3% | $0.007 |
| Claude Haiku 5.5, high effort (chat) | 97% | 87% | 77% | 4.2% | $0.32 |
| nace-ai/drex-v2.0 | 99% | 86% | 74% | 4.8% | $0.012 |
| respan/span-02 (now a labeler) | 95% | 86% | 67% | 5.3% | $0.005 |
| liquid/d1 | 98% | 85% | 65% | 6.2% | $0.005 |
| cloudflare/clef | 98% | 84% | 76% | 4.6% | $0.041 |
| cloudflare/clef-omni | 99% | 82% | 67% | 5.5% | $0.112 |
| cloudflare/clef-flash | 97% | 74% | 63% | 7.1% | $0.019 |
| nace-ai/drex-v1.5 | 97% | 70% | 54% | 8.3% | $0.010 |
| jaredpalmer/kev-4b | 86% | 48% | 43% | 10.4% | $0.012 |
| upstage/solar-decide | 98% | 76% | 65% | 7.0% | $0.095 |
| upstage/solar-decide-flash | 83% | 48% | 37% | 13.6% | $0.128 |
| perplexity/pplx-decider-flash-v1.2 | 49% | 35% | 51% | 9.5% | $0.009 |

The free Baseten models hit OpenRouter's 1,000-requests-a-day limit for free models after ~35 games: baseten/mammoth-1 won all 34 it finished, 97% within 20, contradicting only 1.6% of cells (promising, but too few games to rank); baseten/elephant-1 won 94%, 89% within 20. span-02 accepted 13 wrong guesses; pplx-decider-flash turned down the right one 121 times (it rarely reaches the 0.9 acceptance bar). scaledown/classify-1 hedges every answer near 0.5 and couldn't play. microsoft-decision-1 is refused on this account ("Azure BYOK keys are not supported for Decisions endpoints"). Together's tev1 wasn't tried (this project doesn't use Together).

**Where slow games come from.** Of the 50 games that took more than 20 moves on the 414-question build (pplx-decider and Drex Max, dev and training-split targets), every one had contradicted cells: 2.5 per slow game against 0.26 per fast one, and none was slow for want of a good question. Most are cells several independent players contradict the same way (a golf tee "made of wood" at 0.93, a canoe not "used by one person at a time", a turkey leg "a body part", a purse not "worn on the upper body"); a few questions are read more broadly by players than by the labeler ("is it a vegetable?" for olives and avocados, contradicted 21% of the time; "would you find it at a school?" for sweaters). Raising the engine's noise floor (`NOISE_EPS` 0.01 → 0.02 / 0.03) makes it guess later and more often right (first guess right 80% → 81% / 84% for pplx-decider, 78% → 84% / 86% for Drex Max) but doesn't move within-20 consistently (93.1% → 92.7% / 91.9%; 93.1% → 95.0% / 93.8%), so it stays at 0.01. The lever left is cell-level: second opinions on the cells games actually ask, which bought +8 to +11 points within 20 the first time (*How the matrix was built*), and none of the cells added in the audit have one.

**Decision-model second opinions, October 2026.** Drex Max and Span-02 labeled the asked cells (*How the matrix was built*, item 5), so neither plays any more. The four players that label nothing were run on the held-out targets (final300's 271 survivors plus new200) before and after. Calibration, engine and targets were the same, so only the cells changed:

| Player | Within 20 moves | First guess right | Mean moves (wins) | Wins | Contradicted cells |
|---|---|---|---|---|---|
| Claude Haiku 5.5, high effort | 84.1% → **89.0%** | 77.5% → 82.4% | 15.2 → 14.8 | 98.9% → 98.9% | 4.2% → 3.1% |
| typesafe/jev-1.14 | 86.0% → **89.6%** | 68.2% → 74.1% | 15.1 → 14.5 | 98.3% → 98.5% | 5.8% → 4.4% |
| openai/gpt-6-luna-decisions | 86.2% → **89.6%** | 66.5% → 72.6% | 15.2 → 14.7 | 99.2% → 99.2% | 5.4% → 4.6% |
| liquid/d1.1 (same family as d1-ultra) | 92.8% → **97.0%** | 69.2% → 78.3% | 14.1 → 13.6 | 99.8% → 100% | 4.3% → 3.1% |

Per target, games that moved into "within 20" against those that fell out: Haiku 50 / 27, jev 32 / 15, Luna 31 / 15, d1.1 28 / 8 (sign tests p = 0.001-0.026 for each player alone). New objects gained as much as old ones (Haiku new200 82% → 86%, Luna 83% → 87.5%, d1.1 94% → 98.5%). Runs: `eval_runs/q414_eval471_*.jsonl` (before) and `so_eval471_*.jsonl` (after).

