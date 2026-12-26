#include "lab.h"

#include <math.h>
#include <stdlib.h>

/* SplitMix64. Draw each episode's child streams before consuming their values. */
static uint64_t mix(uint64_t z)
{
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

uint64_t rng_next(Rng *rng)
{
    rng->state += UINT64_C(0x9e3779b97f4a7c15);
    return mix(rng->state);
}

size_t rng_below(Rng *rng, size_t limit)
{
    if (!limit) abort();
    /* Reject the short remainder so each residue occurs equally often. */
    uint64_t remainder = (UINT64_C(0) - (uint64_t)limit) % limit;
    uint64_t x;
    do {
        x = rng_next(rng);
    } while (x < remainder);
    return (size_t)(x % limit);
}

static const double tau = 6.28318530717958647693;

static double uniform(Rng *rng)
{
    /* Exact bin midpoints in (0, 1), so Box-Muller never sees log(0). */
    return ((double)(rng_next(rng) >> 12) + 0.5) * 0x1p-52;
}

static double normal(Rng *rng)
{
    double radius = sqrt(-2.0 * log(uniform(rng)));
    return radius * cos(tau * uniform(rng));
}

typedef struct {
    Family family;
    double du, dv, amplitude;
} Target;

static void draw(Sample *rows, size_t n, Target target, Rng rng)
{
    /* A balanced context split makes both sequential tasks equally long. */
    for (size_t i = 0; i < n; ++i)
        rows[i].c = (i % 2) ? 1.0 : -1.0;
    for (size_t i = n; i > 1; --i) {
        size_t j = rng_below(&rng, i);
        double tmp = rows[j].c;
        rows[j].c = rows[i - 1].c;
        rows[i - 1].c = tmp;
    }

    for (size_t i = 0; i < n; ++i) {
        Sample *s = &rows[i];
        s->u = sqrt(3.0) * (2.0 * uniform(&rng) - 1.0);
        s->v = sqrt(3.0) * (2.0 * uniform(&rng) - 1.0);
        double signal = target.du * s->u + target.dv * s->v;
        double hidden = normal(&rng);
        double decoy = normal(&rng);
        double value;
        switch (target.family) {
        case HINGES:   value = fabs(s->u) + fabs(s->v) - sqrt(3.0); break;
        case SLOW:     value = signal; break;
        case PRODUCT:  value = s->u * s->v; break;
        case CONFLICT: value = s->c * signal; break;
        case MISSING:
        case NOISE:    value = 0.5 * signal + hidden; break;
        case WAVE:     value = sin(3.0 * signal); break;
        default:       abort();
        }
        s->y = target.amplitude * value + 0.04 * normal(&rng);
        s->sensor = target.family == MISSING ? hidden : decoy;
    }
}

void generate(Task *t, Family family, Pool pool, size_t index, uint64_t seed)
{
    /* Hold everything except the sensor fixed in the missing/noise pair. */
    Family stream = family == NOISE ? MISSING : family;
    uint64_t group = (uint64_t)pool * FAMILIES + stream;
    Rng root = {mix(mix(seed) ^ index) ^ group};
    Rng spec = {rng_next(&root)};
    Rng training = {rng_next(&root)};
    Rng validation = {rng_next(&root)};
    Rng test = {rng_next(&root)};
    Rng initial = {rng_next(&root)};
    Rng growth = {rng_next(&root)};

    double theta = tau * uniform(&spec);
    Target target = {family, cos(theta), sin(theta), 0.8 + 0.4 * uniform(&spec)};
    t->rate = 0.045 + 0.04 * uniform(&spec);
    if (family == SLOW) t->rate *= 0.015;
    draw(t->train, TRAIN_N, target, training);
    draw(t->validation, TRAIN_N, target, validation);
    draw(t->test, TEST_N, target, test);

    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 5; ++j)
            t->initial[i][j] = 0.35 * normal(&initial);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j)
            t->growth[i][j] = 0.5 * normal(&growth);
        t->growth[i][4] = 0.0;
    }
}
