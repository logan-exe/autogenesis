#ifndef AUTOGENESIS_STUDY_H
#define AUTOGENESIS_STUDY_H

#include "lab.h"
#include <stdio.h>

enum { FULL_FIT = 48, FULL_TEST = 64, BOOTSTRAPS = 5000, CONTRASTS = 4 };
typedef struct { double mean, low, high; } Interval;
typedef struct { double cost[POLICIES], mse[POLICIES]; } Metrics;
typedef struct {
    uint64_t seed;
    size_t search_n, fit_n, test_n;
    Rule rule;
    Candidate candidates[N_RULES];
    Episode fit[FULL_FIT * FAMILIAR];
    Episode test[FULL_TEST * FAMILIES];
    Decision decisions[FULL_TEST * FAMILIES];
    Metrics family[FAMILIES], familiar;
    Interval differences[CONTRASTS];
    size_t correct, disagreements;
    double shared, separate, preview;
} Study;

extern const char *const families[FAMILIES];
extern const char *const actions[ACTIONS];
extern const char *const policies[POLICIES];
extern const char *const transforms[3];
extern const char *const contrasts[CONTRASTS];

bool study_run(Study *study, uint64_t seed, bool quick);
bool valid_pairs(const Study *study);
void report(FILE *out, const Study *study);
void replication(FILE *out, const Study *study, bool header);
bool write_study(const char *directory, const Study *study);
bool write_figures(const char *directory, const Study *study);
FILE *open_output(const char *directory, const char *name);
bool finish_output(FILE *file);
#endif
