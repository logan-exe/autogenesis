#include "lab.h"

#include <math.h>
#include <stdlib.h>

struct Controller {
    const Episode *fit;  /* Borrowed and immutable for the lifetime of this controller. */
    size_t n;
    Action fixed;
    double scale[FEATURES + 1];
    double table[FAMILIAR][ACTIONS], control[FAMILIAR][ACTIONS];
    Family shuffled[];
};

static double cost(const Episode *row, size_t action)
{
    return row->mse[action] + (action == SENSOR ? SENSOR_PRICE : 0.0);
}

static Action cheapest(const double values[ACTIONS])
{
    Action best = KEEP;
    for (size_t a = 1; a < ACTIONS; ++a)
        if (values[a] < values[best])
            best = (Action)a;
    return best;
}

static double signal_at(const Episode *row, size_t j)
{
    return j < FEATURES ? row->features[j] : row->preview;
}

Controller *controller_fit(const Episode *fit, size_t n, uint64_t seed)
{
    if (!fit || !n || n > (SIZE_MAX - sizeof(Controller)) / sizeof(Family))
        return NULL;
    Controller *c = calloc(1, sizeof *c + n * sizeof(Family));
    if (!c)
        return NULL;
    c->fit = fit;
    c->n = n;

    size_t counts[FAMILIAR] = {0};
    double mean[FEATURES + 1] = {0};
    for (size_t i = 0; i < n; ++i) {
        Family f = fit[i].family;
        if ((unsigned)f >= FAMILIAR) {
            free(c);
            return NULL;
        }
        ++counts[f];
        c->shuffled[i] = f;
        for (size_t j = 0; j <= FEATURES; ++j)
            mean[j] += signal_at(&fit[i], j);
    }
    for (size_t j = 0; j <= FEATURES; ++j)
        mean[j] /= n;

    Rng rng = {seed};
    for (size_t i = n; i > 1; --i) {
        size_t j = rng_below(&rng, i);
        Family temp = c->shuffled[i - 1];
        c->shuffled[i - 1] = c->shuffled[j];
        c->shuffled[j] = temp;
    }

    double totals[ACTIONS] = {0};
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= FEATURES; ++j) {
            double delta = signal_at(&fit[i], j) - mean[j];
            c->scale[j] += delta * delta;
        }
        for (size_t a = 0; a < ACTIONS; ++a) {
            double value = cost(&fit[i], a);
            totals[a] += value;
            c->table[fit[i].family][a] += value;
            c->control[c->shuffled[i]][a] += value;
        }
    }
    c->fixed = cheapest(totals);
    for (size_t j = 0; j <= FEATURES; ++j)
        c->scale[j] = fmax(sqrt(c->scale[j] / n), 1e-10);

    /* Shuffling preserves label frequencies. Absent families get zero votes. */
    for (size_t f = 0; f < FAMILIAR; ++f) {
        if (!counts[f])
            continue;
        for (size_t a = 0; a < ACTIONS; ++a) {
            c->table[f][a] /= counts[f];
            c->control[f][a] /= counts[f];
        }
    }
    return c;
}

void controller_free(Controller *controller)
{
    free(controller);
}

static double distance(const Controller *c, const Episode *row, const double *query, size_t dims)
{
    double sum = 0;
    for (size_t j = 0; j < dims; ++j) {
        double x = (signal_at(row, j) - query[j]) / c->scale[j];
        sum += x * x;
    }
    return sum;
}

typedef struct {
    double costs[ACTIONS];
    size_t labels[FAMILIAR], shuffled[FAMILIAR];
} Neighbors;

static Neighbors neighbors(const Controller *c, const double *query, size_t dims)
{
    /* Keep only the k smallest distances. With fewer than k rows, include all. */
    double nearest[NEIGHBORS];
    for (size_t j = 0; j < NEIGHBORS; ++j)
        nearest[j] = INFINITY;
    for (size_t i = 0; i < c->n; ++i) {
        double d = distance(c, &c->fit[i], query, dims);
        size_t j = NEIGHBORS - 1;
        if (d >= nearest[j])
            continue;
        while (j > 0 && d < nearest[j - 1]) {
            nearest[j] = nearest[j - 1];
            --j;
        }
        nearest[j] = d;
    }

    /* A second pass includes all ties, even if a pair straddles the cutoff. */
    Neighbors result = {0};
    for (size_t i = 0; i < c->n; ++i) {
        const Episode *row = &c->fit[i];
        if (distance(c, row, query, dims) > nearest[NEIGHBORS - 1])
            continue;
        ++result.labels[row->family];
        ++result.shuffled[c->shuffled[i]];
        for (size_t a = 0; a < ACTIONS; ++a)
            result.costs[a] += cost(row, a);
    }
    return result;
}

static Action via_table(const size_t votes[FAMILIAR], const double table[FAMILIAR][ACTIONS])
{
    /* Omitting the common vote denominator leaves the argmin unchanged. */
    double totals[ACTIONS] = {0};
    for (size_t f = 0; f < FAMILIAR; ++f)
        for (size_t a = 0; a < ACTIONS; ++a)
            totals[a] += votes[f] * table[f][a];
    return cheapest(totals);
}

Decision decide(const Controller *c, const double features[FEATURES], double preview)
{
    Neighbors near = neighbors(c, features, FEATURES);
    Neighbors curves = neighbors(c, features, 3);
    double query[FEATURES + 1];
    for (size_t j = 0; j < FEATURES; ++j)
        query[j] = features[j];
    query[FEATURES] = preview;
    Neighbors extra = neighbors(c, query, FEATURES + 1);

    Decision d = {0};
    d.choice[BASELINE] = CONTINUE;
    d.choice[FIXED] = c->fixed;
    d.choice[UNIFORM] = ACTIONS;
    d.choice[LOSS_ONLY] = cheapest(curves.costs);
    d.choice[DIRECT] = cheapest(near.costs);
    d.choice[DIAGNOSIS] = via_table(near.labels, c->table);
    d.choice[SHUFFLED] = via_table(near.shuffled, c->control);
    d.choice[PREVIEW] = cheapest(extra.costs);
    for (size_t f = 1; f < FAMILIAR; ++f)
        if (near.labels[f] > near.labels[d.predicted])
            d.predicted = (Family)f;
    return d;
}

void score(Decision *d, const Episode *row)
{
    double costs[ACTIONS], sum_cost = 0, sum_mse = 0;
    for (size_t a = 0; a < ACTIONS; ++a) {
        costs[a] = cost(row, a);
        sum_cost += costs[a];
        sum_mse += row->mse[a];
    }
    d->choice[HINDSIGHT] = cheapest(costs);
    d->cost[UNIFORM] = sum_cost / ACTIONS;
    d->mse[UNIFORM] = sum_mse / ACTIONS;
    for (size_t p = 0; p < POLICIES; ++p) {
        if (p == UNIFORM)
            continue;
        Action a = d->choice[p];
        d->mse[p] = row->mse[a];
        d->cost[p] = costs[a] + (p == PREVIEW ? PREVIEW_PRICE : 0.0);
    }
}
