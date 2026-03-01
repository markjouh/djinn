// Game logic for DJINN 20-questions engine
// Separated from display code so it can be tested standalone
#pragma once
#include "matrix.h"

#define MAX_QUESTIONS 40
#define GUESS_THRESHOLD 3000
#define SCORE_CUTOFF 2000

int16_t scores[NUM_OBJECTS];
bool asked[NUM_QUESTIONS];
uint8_t num_asked;

void reset_game() {
    memset(scores, 0, sizeof(scores));
    memset(asked, 0, sizeof(asked));
    num_asked = 0;
}

uint16_t pick_question() {
    int16_t best_score = -32768;
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        if (scores[o] > best_score) best_score = scores[o];
    }
    int16_t cutoff = best_score - SCORE_CUTOFF;

    uint16_t best_q = 0;
    uint16_t best_diff = NUM_OBJECTS;

    for (uint16_t q = 0; q < NUM_QUESTIONS; q++) {
        if (asked[q]) continue;

        uint16_t yes_count = 0;
        uint16_t alive = 0;
        for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
            if (scores[o] < cutoff) continue;
            alive++;
            if (matrix_get(q, o) >= 128) yes_count++;
        }

        uint16_t diff = (yes_count > alive / 2)
            ? yes_count - alive / 2
            : alive / 2 - yes_count;

        if (diff < best_diff) {
            best_diff = diff;
            best_q = q;
        }
    }
    return best_q;
}

uint16_t best_guess() {
    int16_t best = -32768;
    uint16_t idx = 0;
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        if (scores[o] > best) {
            best = scores[o];
            idx = o;
        }
    }
    return idx;
}

int16_t second_best_score() {
    int16_t first = -32768, second = -32768;
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        if (scores[o] > first) {
            second = first;
            first = scores[o];
        } else if (scores[o] > second) {
            second = scores[o];
        }
    }
    return second;
}

void apply_answer(uint16_t q, uint8_t answer) {
    for (uint16_t o = 0; o < NUM_OBJECTS; o++) {
        scores[o] += matrix_score(q, o, answer);
    }
    asked[q] = true;
    num_asked++;
}

// Returns true if confident enough to guess, or out of questions
bool should_guess() {
    uint16_t top = best_guess();
    int16_t gap = scores[top] - second_best_score();
    return gap >= GUESS_THRESHOLD || num_asked >= MAX_QUESTIONS;
}
