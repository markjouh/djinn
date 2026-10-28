// Game logic for DJINN 20-questions engine
// Separated from display code so it can be tested standalone
//
// Bayesian: every object keeps a log-likelihood score. An answer adds
// log P(answer | object), with the matrix probability softened by NOISE_EPS
// so one unexpected answer can't rule out the right object. Questions are
// picked by expected information gain (mutual information between the
// answer and the object) under the current posterior. Once the leading
// object holds GUESS_CONFIDENCE of the posterior the engine guesses; a wrong
// guess eliminates that object and uses up one move. A skipped question
// changes nothing and costs no move. Every move is kept in a history so any
// of them can be undone exactly (scores are plain sums).
//
// Game-time math is integer only, so it also runs on an RP2040 (no FPU); the
// float tables are built once by init_tables().
#pragma once
#include <math.h>
#include "matrix.h"

#define MAX_QUESTIONS 40        // moves (questions + wrong guesses) before the final guess
#ifndef NOISE_EPS
#define NOISE_EPS 0.01f         // extra safety floor; the calibrated matrix already holds P(player says yes)
#endif
#ifndef GUESS_CONFIDENCE
#define GUESS_CONFIDENCE 0.60f  // posterior share of the leader needed to guess
#endif

#define SCORE_UNIT 32           // score units per bit of evidence
#define W_ONE 4095              // posterior weight of the leading object
#define W_RANGE 416             // score gap at which weight rounds to 0 (13 bits)
#define H_STEPS 1024            // resolution of the answer-entropy table

int32_t scores[NUM_OBJECTS];    // log2 likelihood * SCORE_UNIT
bool eliminated[NUM_OBJECTS];   // wrongly guessed this game
bool asked[NUM_QUESTIONS];
uint8_t num_asked;              // moves so far: questions asked + wrong guesses

int16_t ll_yes[256], ll_no[256];  // log2 P(yes / no | cell) * SCORE_UNIT
uint16_t p_cell[256];             // P(yes | cell) * W_ONE
uint16_t h_cell[256];             // binary entropy of P(yes | cell), bits * W_ONE
uint16_t h_frac[H_STEPS + 1];     // binary entropy of i / H_STEPS, bits * W_ONE
uint16_t weight_of_gap[W_RANGE];  // W_ONE * 2^(-gap / SCORE_UNIT)

uint16_t active[NUM_OBJECTS];     // objects with nonzero posterior weight
uint16_t active_w[NUM_OBJECTS];
uint16_t num_active;

enum MoveKind : uint8_t { MOVE_ANSWER, MOVE_SKIP, MOVE_WRONG_GUESS };
struct Move {
    MoveKind kind;
    uint8_t answer;   // MOVE_ANSWER: 1 = yes, 0 = no
    uint16_t id;      // the question, or the object guessed
};
// Each question is answered or skipped at most once, and wrong guesses are capped by MAX_QUESTIONS.
#define MAX_HISTORY (NUM_QUESTIONS + MAX_QUESTIONS + 1)
Move history[MAX_HISTORY];
uint16_t num_history;

static float entropy_bits(float p) {
    if (p <= 0.0f || p >= 1.0f) return 0.0f;
    return -(p * log2f(p) + (1.0f - p) * log2f(1.0f - p));
}

void init_tables() {
    for (int v = 0; v < 256; v++) {
        float p = NOISE_EPS + (1.0f - 2.0f * NOISE_EPS) * v / 255.0f;
        ll_yes[v] = (int16_t)lroundf(SCORE_UNIT * log2f(p));
        ll_no[v] = (int16_t)lroundf(SCORE_UNIT * log2f(1.0f - p));
        p_cell[v] = (uint16_t)lroundf(W_ONE * p);
        h_cell[v] = (uint16_t)lroundf(W_ONE * entropy_bits(p));
    }
    for (int i = 0; i <= H_STEPS; i++) {
        h_frac[i] = (uint16_t)lroundf(W_ONE * entropy_bits((float)i / H_STEPS));
    }
    for (int g = 0; g < W_RANGE; g++) {
        weight_of_gap[g] = (uint16_t)lroundf(W_ONE * exp2f(-(float)g / SCORE_UNIT));
    }
}

void reset_game() {
    memset(scores, 0, sizeof(scores));
    memset(eliminated, 0, sizeof(eliminated));
    memset(asked, 0, sizeof(asked));
    num_asked = 0;
    num_history = 0;
}

uint16_t top_object() {
    int32_t best = INT32_MIN;
    uint16_t idx = 0;
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        if (!eliminated[o] && scores[o] > best) {
            best = scores[o];
            idx = o;
        }
    }
    return idx;
}

// Fill active[] with every object that still carries posterior weight;
// returns the total weight (the leader alone is W_ONE).
uint32_t collect_active() {
    int32_t best = scores[top_object()];
    uint32_t total = 0;
    num_active = 0;
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        if (eliminated[o]) continue;
        int32_t gap = best - scores[o];
        if (gap >= W_RANGE) continue;
        active[num_active] = o;
        active_w[num_active] = weight_of_gap[gap];
        total += weight_of_gap[gap];
        num_active++;
    }
    return total;
}

// Pick the question whose answer is expected to tell us the most:
// I(answer; object) = H(P(yes)) - sum_o P(o) H(P(yes | o)).
// Scaled by the total weight, which is the same for every question.
// Returns NUM_QUESTIONS if every question has been asked or skipped.
uint16_t pick_question() {
    uint32_t total = collect_active();
    uint64_t total_scaled = (uint64_t)total * W_ONE;
    uint16_t best_q = NUM_QUESTIONS;
    int64_t best_gain = INT64_MIN;

    for (uint16_t q = 0; q < NUM_QUESTIONS; q++) {
        if (asked[q]) continue;

        uint64_t yes = 0, cond = 0;
        for (uint16_t i = 0; i < num_active; i++) {
            uint8_t v = matrix_get(q, active[i]);
            yes += (uint32_t)active_w[i] * p_cell[v];
            cond += (uint32_t)active_w[i] * h_cell[v];
        }
        uint32_t frac = (uint32_t)((yes * H_STEPS + total_scaled / 2) / total_scaled);
        int64_t gain = (int64_t)h_frac[frac] * total - (int64_t)cond;

        if (gain > best_gain) {
            best_gain = gain;
            best_q = q;
        }
    }
    return best_q;
}

// Add (sign = 1) or remove (sign = -1) the evidence of an answer.
static void score_answer(uint16_t q, uint8_t answer, int8_t sign) {
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        uint8_t v = matrix_get(q, o);
        scores[o] += sign * (answer ? ll_yes[v] : ll_no[v]);
    }
}

void apply_answer(uint16_t q, uint8_t answer) {
    score_answer(q, answer, 1);
    asked[q] = true;
    num_asked++;
    history[num_history++] = {MOVE_ANSWER, answer, q};
}

// The player couldn't answer: drop the question without learning anything.
void skip_question(uint16_t q) {
    asked[q] = true;
    history[num_history++] = {MOVE_SKIP, 0, q};
}

// The player said our guess was wrong.
void reject_guess(uint16_t o) {
    eliminated[o] = true;
    num_asked++;
    history[num_history++] = {MOVE_WRONG_GUESS, 0, o};
}

// Take back the most recent answer, skip or rejected guess.
// Returns false if there is nothing to undo.
bool undo_move() {
    if (num_history == 0) return false;
    Move m = history[--num_history];
    switch (m.kind) {
        case MOVE_ANSWER:
            score_answer(m.id, m.answer, -1);
            asked[m.id] = false;
            num_asked--;
            break;
        case MOVE_SKIP:
            asked[m.id] = false;
            break;
        case MOVE_WRONG_GUESS:
            eliminated[m.id] = false;
            num_asked--;
            break;
    }
    return true;
}

// Returns true if confident enough to guess, or out of moves or questions
bool should_guess() {
    if (num_asked >= MAX_QUESTIONS) return true;
    bool open = false;
    for (uint16_t q = 0; q < NUM_QUESTIONS && !open; q++) open = !asked[q];
    if (!open) return true;
    uint32_t total = collect_active();
    return (uint64_t)W_ONE * 1000 >= (uint64_t)(GUESS_CONFIDENCE * 1000) * total;
}
