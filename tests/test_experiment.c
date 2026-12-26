#include "lab.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition) do {                                                  \
    if (!(condition)) {                                                        \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
} while (0)

static const Rule selected = {0.04, 0.8, RMS};
static const uint64_t seed = 73;

static void test_streams(void)
{
    Rng rng = {0};
    CHECK(rng_next(&rng) == UINT64_C(0xe220a8397b1dcdaf));
    CHECK(rng_next(&rng) == UINT64_C(0x6e789e6aa1b965f4));
    /* Force a zero draw. Modulo 3 must reject it, not map it to bin zero. */
    Rng reject = {UINT64_C(0x61c8864680b583eb)};
    CHECK(rng_below(&reject, 3) == UINT64_C(0xe220a8397b1dcdaf) % 3);
    CHECK(rng_next(&reject) == UINT64_C(0x6e789e6aa1b965f4));
    CHECK(rng_below(&rng, 1) == 0);

    Task t, other;
    generate(&t, SLOW, FIT, 0, seed);
    CHECK(t.rate >= 0.045 * 0.015 && t.rate <= 0.085 * 0.015);
    CHECK(t.train[0].u != t.validation[0].u);
    CHECK(t.validation[0].u != t.test[0].u);
    generate(&other, SLOW, SEARCH, 0, seed);
    CHECK(t.train[0].u != other.train[0].u);
    generate(&other, SLOW, TEST, 0, seed);
    CHECK(t.initial[0][0] != other.initial[0][0]);
    generate(&other, SLOW, FIT, 1, seed);
    CHECK(t.validation[0].v != other.validation[0].v);
    generate(&other, SLOW, FIT, 0, seed + 1);
    CHECK(t.test[0].y != other.test[0].y);
    generate(&other, SLOW, FIT, 0, seed);
    CHECK(t.initial[0][0] == other.initial[0][0]);
    CHECK(t.growth[0][1] == other.growth[0][1]);
    for (size_t i = 0; i < TRAIN_N; ++i)
        CHECK(t.train[i].y == other.train[i].y);
}

static void check_pair(const Sample *x, const Sample *y, size_t n)
{
    double balance = 0;
    for (size_t i = 0; i < n; ++i) {
        CHECK(x[i].u == y[i].u && x[i].v == y[i].v);
        CHECK(x[i].c == y[i].c && fabs(x[i].c) == 1.0);
        CHECK(x[i].y == y[i].y);
        balance += x[i].c;
    }
    CHECK(balance == 0);
    CHECK(x[0].sensor != y[0].sensor);
}

static void test_sensor_control(void)
{
    Task missing, noise;
    generate(&missing, MISSING, TEST, 2, seed);
    generate(&noise, NOISE, TEST, 2, seed);
    check_pair(missing.train, noise.train, TRAIN_N);
    check_pair(missing.validation, noise.validation, TRAIN_N);
    check_pair(missing.test, noise.test, TEST_N);
    Episode a = evaluate(&missing, MISSING, TEST, 2, selected);
    Episode b = evaluate(&noise, NOISE, TEST, 2, selected);
    for (size_t i = 0; i < FEATURES; ++i)
        CHECK(a.features[i] == b.features[i]);
    for (Action action = KEEP; action < ACTIONS; ++action)
        if (action != SENSOR) CHECK(a.mse[action] == b.mse[action]);
    CHECK(a.mse[SENSOR] != b.mse[SENSOR]);
    CHECK(a.preview != b.preview);

    /* Preview can only see the first twelve training observations. */
    for (size_t i = PREVIEW_N; i < TRAIN_N; ++i) missing.train[i].sensor = NAN;
    Checkpoint state = prepare(&missing, MISSING);
    CHECK(state.preview == a.preview);
    for (size_t i = 0; i < PREVIEW_N; ++i) {
        Sample *s = &missing.train[i];
        s->sensor = s->y - predict(&state.model, s);
    }
    CHECK(fabs(prepare(&missing, MISSING).preview - 1.0) < 1e-10);
}

static void test_conflict_prefix(void)
{
    Task t;
    generate(&t, CONFLICT, FIT, 1, seed);
    Checkpoint state = prepare(&t, CONFLICT);
    Model model = model_start(&t);
    CHECK(state.features[0] == loss(&model, t.train, TRAIN_N));
    Sample positive[TRAIN_N], negative[TRAIN_N];
    size_t np = 0, nn = 0;
    for (size_t i = 0; i < TRAIN_N; ++i) {
        if (t.train[i].c > 0) positive[np++] = t.train[i];
        else negative[nn++] = t.train[i];
    }
    CHECK(np == TRAIN_N / 2 && nn == np);
    Rule base = {t.rate, 0, RAW};
    train(&model, positive, np, base, 12);
    CHECK(state.features[1] == loss(&model, t.train, TRAIN_N));
    train(&model, negative, nn, base, 12);
    CHECK(state.features[2] == loss(&model, t.train, TRAIN_N));
    double grad[MAX_PARAMS], norm = 0;
    gradient(&model, t.train, TRAIN_N, grad);
    for (size_t j = 0; j < model.size; ++j) norm = hypot(norm, grad[j]);
    CHECK(fabs(state.features[3] - norm) < 1e-12);
}

static void test_budget_and_updates(void)
{
    Task t;
    generate(&t, PRODUCT, FIT, 0, seed);
    Checkpoint state = prepare(&t, PRODUCT);
    const size_t steps[ACTIONS] = {0, 72, 29, 59, 67, 72, 29};
    for (Action a = KEEP; a < ACTIONS; ++a) {
        Model actual = intervene(&state, &t, a, selected);
        CHECK(actual.action == a);
        CHECK(steps[a] * actual.size <= BUDGET);
        if (a != KEEP) CHECK((steps[a] + 1) * actual.size > BUDGET);
        Model expected = model_fork(&state.model, &t, a);
        Rule update = {t.rate, 0, RAW};
        if (a == RULE || a == GROW_RULE) update = selected;
        train(&expected, t.train, TRAIN_N, update, steps[a]);
        for (size_t j = 0; j < expected.size; ++j)
            CHECK(actual.w[j] == expected.w[j]);
    }
}

static void test_splits(void)
{
    Task t;
    for (Pool pool = FIT; pool <= TEST; ++pool) {
        Family family = pool == FIT ? HINGES : WAVE;
        generate(&t, family, pool, 4, seed);
        /* Poison the unused split. No score or predictor may depend on it. */
        if (pool == FIT) t.test[0].y = NAN;
        else t.validation[0].y = NAN;
        Episode row = evaluate(&t, family, pool, 4, selected);
        CHECK(row.family == family && row.index == 4);
        Checkpoint state = prepare(&t, family);
        for (Action a = KEEP; a < ACTIONS; ++a) {
            Model m = intervene(&state, &t, a, selected);
            double expected = pool == FIT ? loss(&m, t.validation, TRAIN_N)
                                          : loss(&m, t.test, TEST_N);
            CHECK(row.mse[a] == expected && isfinite(expected));
        }
    }
}

static void test_search(void)
{
    Candidate scores[N_RULES];
    Rule chosen = search_rules(2, seed, scores);
    const double rate[] = {0.01, 0.04, 0.16};
    size_t best = 0;
    for (size_t j = 0; j < N_RULES; ++j) {
        Rule rule = scores[j].rule;
        CHECK(rule.rate == rate[j / 6]);
        CHECK(rule.decay == (j % 6 < 3 ? 0.0 : 0.8));
        CHECK(rule.transform == (Transform)(j % 3));
        double total = 0;
        for (size_t i = 0; i < 2; ++i) {
            for (Family f = HINGES; f < WAVE; ++f) {
                Task t;
                generate(&t, f, SEARCH, i, seed);
                Checkpoint state = prepare(&t, f);
                Model m = intervene(&state, &t, RULE, rule);
                total += loss(&m, t.validation, TRAIN_N);
            }
        }
        CHECK(fabs(scores[j].score - total / (2 * FAMILIAR)) < 1e-12);
        if (scores[j].score < scores[best].score) best = j;
    }
    CHECK(chosen.rate == scores[best].rule.rate);
    CHECK(chosen.decay == scores[best].rule.decay);
    CHECK(chosen.transform == scores[best].rule.transform);
}

int main(void)
{
    test_streams();
    test_sensor_control();
    test_conflict_prefix();
    test_budget_and_updates();
    test_splits();
    test_search();
    puts("Experiment tests passed");
    return EXIT_SUCCESS;
}
