#ifndef AUTOGENESIS_LAB_H
#define AUTOGENESIS_LAB_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

enum { TRAIN_N = 96, TEST_N = 384, BUDGET = 1008, MAX_PARAMS = 37,
       FEATURES = 6, PREVIEW_N = 12, N_RULES = 18, NEIGHBORS = 11 };
#define SENSOR_PRICE 0.15
#define PREVIEW_PRICE 0.02

typedef enum { HINGES, SLOW, PRODUCT, CONFLICT, MISSING, NOISE, WAVE, FAMILIES } Family;
enum { FAMILIAR = WAVE };
typedef enum { SEARCH, FIT, TEST } Pool;
typedef enum { KEEP, CONTINUE, GROW, PRODUCTS, SENSOR, RULE, GROW_RULE, ACTIONS } Action;
typedef enum { RAW, SIGN, RMS } Transform;
typedef struct { double rate, decay; Transform transform; } Rule;
typedef struct { double u, v, c, y, sensor; } Sample;
typedef struct {
    Sample train[TRAIN_N], validation[TRAIN_N], test[TEST_N];
    double rate;
    double initial[2][5], growth[4][5];
} Task;
typedef struct { uint64_t state; } Rng;

uint64_t rng_next(Rng *rng);
size_t rng_below(Rng *rng, size_t limit);
void generate(Task *t, Family family, Pool pool, size_t index, uint64_t seed);

/* Hidden rows [u, v, c, bias, output] followed by linear skip coefficients. */
typedef struct {
    double w[MAX_PARAMS];
    size_t width, size;
    Action action;
} Model;
Model model_start(const Task *t);
Model model_fork(const Model *base, const Task *t, Action action);
double predict(const Model *m, const Sample *row);
double loss(const Model *m, const Sample *rows, size_t n);
void gradient(const Model *m, const Sample *rows, size_t n, double grad[MAX_PARAMS]);
void train(Model *m, const Sample *rows, size_t n, Rule rule, size_t steps);

typedef struct {
    Model model;
    double features[FEATURES], preview;
} Checkpoint;
typedef struct {
    size_t index;
    Family family;
    double features[FEATURES], preview, mse[ACTIONS];
} Episode;
typedef struct { Rule rule; double score; } Candidate;
Checkpoint prepare(const Task *t, Family family);
Model intervene(const Checkpoint *state, const Task *t, Action action, Rule rule);
Rule search_rules(size_t count, uint64_t seed, Candidate scores[N_RULES]);
Episode evaluate(const Task *t, Family family, Pool pool, size_t index, Rule rule);

typedef enum { BASELINE, FIXED, UNIFORM, LOSS_ONLY, SHUFFLED, DIRECT, DIAGNOSIS,
               PREVIEW, HINDSIGHT, POLICIES } Policy;
typedef struct Controller Controller;
typedef struct {
    Action choice[POLICIES]; /* UNIFORM has no specific choice */
    Family predicted;
    double cost[POLICIES], mse[POLICIES];
} Decision;

Controller *controller_fit(const Episode *fit, size_t n, uint64_t seed);
void controller_free(Controller *controller);
Decision decide(const Controller *controller, const double features[FEATURES], double preview);
void score(Decision *decision, const Episode *row);
#endif
