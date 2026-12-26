#include "study.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *const families[] = {
    "hinges", "slow", "product", "conflict", "missing", "noise", "wave"
};
const char *const actions[] = {
    "keep", "continue", "grow", "products", "sensor", "rule", "grow+rule"
};
const char *const policies[] = {
    "continue", "fixed", "uniform", "loss_only", "shuffled",
    "direct", "diagnosis", "preview", "hindsight"
};
const char *const transforms[] = {"raw", "sign", "rms"};
const char *const contrasts[] = {
    "diagnosis_minus_direct", "preview_minus_direct",
    "preview_minus_direct_pairs", "direct_minus_fixed"
};

static bool valid_episode(const Episode *e) {
    for (int j = 0; j < FEATURES; ++j)
        if (!isfinite(e->features[j])) return false;
    for (int a = 0; a < ACTIONS; ++a)
        if (!isfinite(e->mse[a]) || e->mse[a] < 0) return false;
    return isfinite(e->preview);
}

bool valid_pairs(const Study *s) {
    if (!s->test_n || s->test_n > FULL_TEST) return false;
    for (size_t i = 0; i < s->test_n; ++i) {
        const Episode *e = s->test + i * FAMILIES;
        const Decision *d = s->decisions + i * FAMILIES;
        if (e[MISSING].index != i || e[NOISE].index != i ||
            e[MISSING].family != MISSING || e[NOISE].family != NOISE ||
            d[MISSING].predicted != d[NOISE].predicted) return false;
        for (int j = 0; j < FEATURES; ++j)
            if (e[MISSING].features[j] != e[NOISE].features[j]) return false;
        for (int a = 0; a < ACTIONS; ++a)
            if (a != SENSOR && e[MISSING].mse[a] != e[NOISE].mse[a]) return false;
        for (int p = 0; p < POLICIES; ++p)
            if (p != PREVIEW && p != HINDSIGHT && p != UNIFORM &&
                d[MISSING].choice[p] != d[NOISE].choice[p]) return false;
    }
    return true;
}

static int compare(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double percentile(const double sorted[BOOTSTRAPS], double p) {
    double rank = p * (BOOTSTRAPS - 1);
    size_t j = (size_t)rank;
    return sorted[j] + (rank - j) * (sorted[j + 1] - sorted[j]);
}

/* Resample entire draws to keep correlated family outcomes in the same block. */
static Interval bootstrap(const double *blocks, size_t n, uint64_t seed) {
    Rng rng = {seed};
    double values[BOOTSTRAPS], sum = 0;
    for (size_t i = 0; i < n; ++i) sum += blocks[i];
    for (size_t b = 0; b < BOOTSTRAPS; ++b) {
        double sample = 0;
        for (size_t i = 0; i < n; ++i) sample += blocks[rng_below(&rng, n)];
        values[b] = sample / n;
    }
    qsort(values, BOOTSTRAPS, sizeof(double), compare);
    return (Interval){sum / n, percentile(values, 0.025), percentile(values, 0.975)};
}

static void aggregate(Study *s) {
    double blocks[CONTRASTS][FULL_TEST] = {{0}};
    for (size_t i = 0; i < s->test_n; ++i) {
        const Decision *d = s->decisions + i * FAMILIES;
        const Episode *e = s->test + i * FAMILIES;
        for (size_t f = 0; f < FAMILIES; ++f) {
            const double *c = d[f].cost;
            for (int p = 0; p < POLICIES; ++p) {
                s->family[f].cost[p] += c[p] / s->test_n;
                s->family[f].mse[p] += d[f].mse[p] / s->test_n;
            }
            if (f == WAVE) continue;
            s->correct += d[f].predicted == f;
            s->disagreements += d[f].choice[DIRECT] != d[f].choice[DIAGNOSIS];
            blocks[0][i] += (c[DIAGNOSIS] - c[DIRECT]) / FAMILIAR;
            blocks[1][i] += (c[PREVIEW] - c[DIRECT]) / FAMILIAR;
            if (f == MISSING || f == NOISE)
                blocks[2][i] += (c[PREVIEW] - c[DIRECT]) / 2;
            blocks[3][i] += (c[DIRECT] - c[FIXED]) / FAMILIAR;
        }
        /* Hindsight lower bound if both sensor conditions require one action. */
        double best = INFINITY;
        for (int a = 0; a < ACTIONS; ++a) {
            double mean = (e[MISSING].mse[a] + e[NOISE].mse[a]) / 2;
            best = fmin(best, mean + (a == SENSOR ? SENSOR_PRICE : 0));
        }
        s->shared += best / s->test_n;
    }
    for (int p = 0; p < POLICIES; ++p) {
        for (size_t f = 0; f < FAMILIAR; ++f) {
            s->familiar.cost[p] += s->family[f].cost[p] / FAMILIAR;
            s->familiar.mse[p] += s->family[f].mse[p] / FAMILIAR;
        }
    }
    const double *a = s->family[MISSING].cost, *b = s->family[NOISE].cost;
    s->separate = (a[HINDSIGHT] + b[HINDSIGHT]) / 2;
    s->preview = (a[PREVIEW] + b[PREVIEW]) / 2;
    for (int j = 0; j < CONTRASTS; ++j)
        s->differences[j] = bootstrap(blocks[j], s->test_n, s->seed);
}

static bool evaluate_rows(Study *s, Pool pool, const Controller *controller) {
    Task t;
    size_t nf = pool == FIT ? (size_t)FAMILIAR : (size_t)FAMILIES;
    size_t count = pool == FIT ? s->fit_n : s->test_n;
    Episode *rows = pool == FIT ? s->fit : s->test;
    for (size_t i = 0; i < count; ++i) {
        for (size_t f = 0; f < nf; ++f) {
            size_t j = i * nf + f;
            generate(&t, (Family)f, pool, i, s->seed);
            rows[j] = evaluate(&t, (Family)f, pool, i, s->rule);
            if (!valid_episode(&rows[j])) return false;
            if (pool == TEST) {
                s->decisions[j] = decide(controller, rows[j].features, rows[j].preview);
                score(&s->decisions[j], &rows[j]);
            }
        }
    }
    return true;
}

bool study_run(Study *s, uint64_t seed, bool quick) {
    memset(s, 0, sizeof *s);
    s->seed = seed;
    s->search_n = quick ? 1 : 8;
    s->fit_n = quick ? 4 : FULL_FIT;
    s->test_n = quick ? 3 : FULL_TEST;
    s->rule = search_rules(s->search_n, seed, s->candidates);
    for (int i = 0; i < N_RULES; ++i)
        if (!isfinite(s->candidates[i].score)) return false;
    if (!evaluate_rows(s, FIT, NULL)) return false;
    Controller *controller = controller_fit(s->fit, s->fit_n * FAMILIAR, seed);
    if (!controller) return false;
    bool success = evaluate_rows(s, TEST, controller);
    controller_free(controller);
    if (!success || !valid_pairs(s)) return false;
    aggregate(s);
    return true;
}
