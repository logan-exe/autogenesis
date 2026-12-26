#include "lab.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void diagnostics(Checkpoint *state, const Sample rows[TRAIN_N])
{
    double grad[MAX_PARAMS], norm2 = 0.0;
    gradient(&state->model, rows, TRAIN_N, grad);
    for (size_t i = 0; i < state->model.size; ++i)
        norm2 += grad[i] * grad[i];
    state->features[3] = sqrt(norm2);

    double uv = 0.0, cu = 0.0, cv = 0.0, hu = 0.0, hv = 0.0;
    double dot = 0.0, residual2 = 0.0, sensor2 = 0.0;
    for (size_t i = 0; i < TRAIN_N; ++i) {
        const Sample *s = &rows[i];
        double r = s->y - predict(&state->model, s);
        uv += s->u * s->v * r;
        cu += s->c * s->u * r;
        cv += s->c * s->v * r;
        hu += (fabs(s->u) - sqrt(3.0) / 2.0) * r;
        hv += (fabs(s->v) - sqrt(3.0) / 2.0) * r;
        if (i < PREVIEW_N) {
            dot += s->sensor * r;
            residual2 += r * r;
            sensor2 += s->sensor * s->sensor;
        }
    }
    state->features[4] = fmax(fabs(uv), fmax(fabs(cu), fabs(cv))) / TRAIN_N;
    state->features[5] = fmax(fabs(hu), fabs(hv)) / TRAIN_N;
    /* Never concatenate the optional reading with the blind diagnostics. */
    state->preview = dot / (sqrt(residual2) * sqrt(sensor2) + 1e-12);
}

Checkpoint prepare(const Task *t, Family family)
{
    Checkpoint state = {.model = model_start(t)};
    Rule base = {.rate = t->rate};
    state.features[0] = loss(&state.model, t->train, TRAIN_N);
    for (size_t phase = 0; phase < 2; ++phase) {
        /* Conflict presents +1 and -1 sequentially. Both are scored each time. */
        if (family == CONFLICT) {
            Sample subset[TRAIN_N];
            size_t n = 0;
            double context = phase == 0 ? 1.0 : -1.0;
            for (size_t i = 0; i < TRAIN_N; ++i)
                if (t->train[i].c == context) subset[n++] = t->train[i];
            train(&state.model, subset, n, base, 12);
        } else {
            train(&state.model, t->train, TRAIN_N, base, 12);
        }
        state.features[phase + 1] = loss(&state.model, t->train, TRAIN_N);
    }
    diagnostics(&state, t->train);
    return state;
}

Model intervene(const Checkpoint *state, const Task *t, Action action, Rule rule)
{
    Model branch = model_fork(&state->model, t, action);
    if (action == KEEP) return branch;
    if (action != RULE && action != GROW_RULE)
        rule = (Rule){.rate = t->rate};
    train(&branch, t->train, TRAIN_N, rule, BUDGET / branch.size);
    return branch;
}

Rule search_rules(size_t count, uint64_t seed, Candidate scores[N_RULES])
{
    if (!count) abort();
    const double rates[] = {0.01, 0.04, 0.16};
    const double decays[] = {0.0, 0.8};
    size_t k = 0;
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 2; ++j)
            for (Transform op = RAW; op <= RMS; ++op)
                scores[k++] = (Candidate){.rule = {rates[i], decays[j], op}};

    /* Reuse one checkpoint across the grid. Memory stays independent of count. */
    for (size_t i = 0; i < count; ++i) {
        for (Family family = HINGES; family < WAVE; ++family) {
            Task t;
            generate(&t, family, SEARCH, i, seed);
            Checkpoint state = prepare(&t, family);
            for (size_t j = 0; j < N_RULES; ++j) {
                Model branch = intervene(&state, &t, RULE, scores[j].rule);
                scores[j].score += loss(&branch, t.validation, TRAIN_N);
            }
        }
    }
    size_t best = 0;
    for (size_t i = 0; i < N_RULES; ++i) {
        scores[i].score /= (double)count * FAMILIAR;
        if (scores[i].score < scores[best].score) best = i;
    }
    return scores[best].rule;
}

Episode evaluate(const Task *t, Family family, Pool pool, size_t index, Rule rule)
{
    if (pool != FIT && pool != TEST) abort();
    Checkpoint state = prepare(t, family);
    Episode row = {.index = index, .family = family, .preview = state.preview};
    memcpy(row.features, state.features, sizeof row.features);
    const Sample *data = pool == FIT ? t->validation : t->test;
    size_t n = pool == FIT ? TRAIN_N : TEST_N;
    for (Action a = KEEP; a < ACTIONS; ++a) {
        Model branch = intervene(&state, t, a, rule);
        row.mse[a] = loss(&branch, data, n);
    }
    return row;
}
