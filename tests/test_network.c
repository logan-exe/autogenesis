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

/* Nonzero outgoing growth weights check that model_fork itself preserves predictions. */
static const Task fixture = {
    .initial = {{1, -0.5, 0.25, 0.5, 2}, {-1, 0.25, -0.5, -0.25, -0.5}},
    .growth = {{1, 0, 0, 0.25, 4}, {0, 1, 0, 0.5, 5},
               {0, 0, 1, -0.125, 9}, {1, 1, 0, -0.125, 7}}
};

static const Sample batch[] = {
    {1, -2, 1, 0.75, 3}, {-1, 2, -1, 0.5, -2}, {0.5, 0.25, -1, 0.25, -1}
};
enum { N = sizeof batch / sizeof batch[0] };

static Model checkpoint(void)
{
    Model m = model_start(&fixture);
    CHECK(m.size == 14 && m.width == 2);
    for (size_t k = 10; k < m.size; ++k)
        CHECK(m.w[k] == 0.0);
    m.w[10] = 0.5;
    m.w[11] = -0.25;
    m.w[12] = 0.25;
    m.w[13] = 0.75;
    return m;
}

static void test_forward(void)
{
    Model base = checkpoint();
    CHECK(predict(&base, batch) == 7.5);
    CHECK(predict(&base, batch + 1) == -1.375);
    CHECK(loss(&base, batch, 2) == (6.75 * 6.75 + 1.875 * 1.875) / 2.0);

    Model product = model_fork(&base, &fixture, PRODUCTS);
    product.w[14] = 0.125;
    product.w[15] = -0.5;
    product.w[16] = 0.25;
    CHECK(predict(&product, batch) == 6.25);

    Model sensor = model_fork(&base, &fixture, SENSOR);
    sensor.w[14] = -0.25;
    CHECK(predict(&sensor, batch) == 6.75);

    Sample masked = batch[0];
    masked.sensor = NAN;
    CHECK(predict(&product, &masked) == 6.25);
    CHECK(predict(&base, &masked) == 7.5);
}

static void test_forks(void)
{
    const size_t sizes[ACTIONS] = {14, 14, 34, 17, 15, 14, 34};
    Model base = checkpoint();
    Model original = base;
    for (Action a = KEEP; a < ACTIONS; ++a) {
        Model child = model_fork(&base, &fixture, a);
        CHECK(child.size == sizes[a] && child.action == a);
        CHECK(child.width == ((a == GROW || a == GROW_RULE) ? 6u : 2u));
        for (size_t i = 0; i < N; ++i)
            CHECK(predict(&child, batch + i) == predict(&original, batch + i));

        if (child.width == 6) {
            double grad[MAX_PARAMS];
            gradient(&child, batch, N, grad);
            for (size_t j = 2; j < 6; ++j) {
                for (size_t k = 0; k < 4; ++k) {
                    CHECK(child.w[5 * j + k] == fixture.growth[j - 2][k]);
                    CHECK(grad[5 * j + k] == 0.0);
                }
                CHECK(child.w[5 * j + 4] == 0.0);
                CHECK(grad[5 * j + 4] != 0.0);
            }
        }
        train(&child, batch, N, (Rule){0.01, 0.8, RMS}, 2);
        CHECK(loss(&child, batch, N) < loss(&base, batch, N));
        for (size_t k = 0; k < base.size; ++k)
            CHECK(base.w[k] == original.w[k]);
    }
}

static void test_gradient(void)
{
    Model base = checkpoint();
    for (Action a = KEEP; a < ACTIONS; ++a) {
        Model m = model_fork(&base, &fixture, a);
        /* Exercise both sides of each new connection, away from ReLU kinks. */
        for (size_t j = 2; j < m.width; ++j)
            m.w[5 * j + 4] = 0.125 * j;
        for (size_t k = 5 * m.width + 4; k < m.size; ++k)
            m.w[k] = -0.25;

        double grad[MAX_PARAMS];
        gradient(&m, batch, N, grad);
        const double eps = 1e-6;
        for (size_t k = 0; k < m.size; ++k) {
            double value = m.w[k];
            m.w[k] = value + eps;
            double plus = loss(&m, batch, N);
            m.w[k] = value - eps;
            double minus = loss(&m, batch, N);
            m.w[k] = value;
            double numeric = (plus - minus) / (2 * eps);
            CHECK(fabs(grad[k] - numeric) < 1e-8 + 1e-7 * fabs(numeric));
        }
    }
    Sample kink = {.u = -0.5, .y = 1.0};
    double grad[MAX_PARAMS];
    gradient(&base, &kink, 1, grad);
    CHECK(grad[13] != 0.0);
    for (size_t k = 0; k < 5; ++k)
        CHECK(grad[k] == 0.0);
}

static void test_updates(void)
{
    static const Task zeros = {0};
    const Sample large = {.u = 3, .v = -4, .y = 1};
    /* Only the linear path is active. Its gradient [-6, 8, 0, -2] is clipped to norm 2. */
    for (Transform t = RAW; t <= RMS; ++t) {
        Model m = model_start(&zeros);
        train(&m, &large, 1, (Rule){0.25, 0.0, t}, 1);
        double factor = 0.5 / sqrt(104.0);
        if (t == RMS)
            factor /= sqrt(4.0 / 14.0) + 1e-8;
        CHECK(fabs(m.w[10] - (t == SIGN ? 0.25 : 6 * factor)) < 1e-12);
        CHECK(fabs(m.w[11] + (t == SIGN ? 0.25 : 8 * factor)) < 1e-12);
        CHECK(m.w[12] == 0.0);
        CHECK(fabs(m.w[13] - (t == SIGN ? 0.25 : 2 * factor)) < 1e-12);
    }

    const Sample small = {.y = 0.5};
    Rule ema = {0.25, 0.5, RAW};
    Model combined = model_start(&zeros);
    Model split = combined;
    train(&combined, &small, 1, ema, 2);
    CHECK(combined.w[13] == 0.28125);
    train(&split, &small, 1, ema, 1);
    CHECK(split.w[13] == 0.125);
    train(&split, &small, 1, ema, 1);
    CHECK(split.w[13] == 0.21875);  /* New call resets the moment. */
}

int main(void)
{
    test_forward();
    test_forks();
    test_gradient();
    test_updates();
    puts("Network tests passed");
    return EXIT_SUCCESS;
}
