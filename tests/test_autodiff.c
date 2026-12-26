#include "autodiff.h"
#include "lab.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void test_tape(void)
{
    AdTape t = {0};
    AdId x = ad_leaf(&t, 3);
    AdId square = ad_mul(&t, x, x);
    AdId total = ad_add(&t, x, square);
    CHECK(ad_backward(&t, total));
    CHECK(t.nodes[total].value == 12 && t.nodes[x].grad == 7);
    CHECK(ad_backward(&t, square));
    CHECK(t.nodes[total].grad == 0 && t.nodes[x].grad == 6);

    for (int value = -1; value <= 1; ++value) {
        AdId z = ad_leaf(&t, value);
        CHECK(ad_backward(&t, ad_relu(&t, z)));
        CHECK(t.nodes[z].grad == (value > 0));
    }

    ad_reset(&t);
    for (size_t i = 0; i < AD_CAPACITY; ++i)
        CHECK(ad_leaf(&t, 1) == i);
    CHECK(ad_add(&t, 0, 0) == AD_INVALID);
    CHECK(t.count == AD_CAPACITY && !ad_backward(&t, 0));
    ad_reset(&t);
    CHECK(ad_mul(&t, 0, AD_INVALID) == AD_INVALID);
    CHECK(ad_leaf(&t, 1) == AD_INVALID);
    ad_reset(&t);
    CHECK(ad_leaf(&t, 2) == 0 && ad_backward(&t, 0));
    CHECK(t.nodes[0].grad == 1);
}

/* Rebuild the objective from scalar primitives without calling the model's
   forward path. A separate tape per sample keeps storage independent of batch size. */
static AdId objective(AdTape *t, const Model *m, const Sample *s, const AdId *w)
{
    AdId x[7];
    x[0] = ad_leaf(t, s->u);
    x[1] = ad_leaf(t, s->v);
    x[2] = ad_leaf(t, s->c);
    x[3] = ad_leaf(t, 1);
    size_t inputs = 4;
    if (m->action == PRODUCTS) {
        x[inputs++] = ad_mul(t, x[0], x[1]);
        x[inputs++] = ad_mul(t, x[0], x[2]);
        x[inputs++] = ad_mul(t, x[1], x[2]);
    } else if (m->action == SENSOR) {
        x[inputs++] = ad_leaf(t, s->sensor);
    }
    CHECK(5 * m->width + inputs == m->size);

    AdId prediction = ad_leaf(t, 0);
    for (size_t j = 0; j < m->width; ++j) {
        AdId z = w[3];
        for (size_t k = 0; k < 3; ++k)
            z = ad_add(t, z, ad_mul(t, w[k], x[k]));
        prediction = ad_add(t, prediction, ad_mul(t, ad_relu(t, z), w[4]));
        w += 5;
    }
    for (size_t k = 0; k < inputs; ++k)
        prediction = ad_add(t, prediction, ad_mul(t, w[k], x[k]));
    AdId error = ad_add(t, prediction, ad_leaf(t, -s->y));
    return ad_mul(t, error, error);
}

static void audit_model(Model m)
{
    /* Exercise new edges with nonzero weights, including newly grown outputs. */
    for (size_t k = 0; k < m.size; ++k)
        m.w[k] = (k % 2 ? -1.0 : 1.0) * (k + 1) / 32;
    const Sample samples[] = {{0.75, -1.5, 1, 0.5, 2}, {-0.75, 1.5, -1, -1, 0.25}};
    bool exercised[MAX_PARAMS] = {false};
    for (size_t i = 0; i < sizeof samples / sizeof samples[0]; ++i) {
        AdTape t = {0};
        AdId w[MAX_PARAMS];
        for (size_t k = 0; k < m.size; ++k)
            w[k] = ad_leaf(&t, m.w[k]);
        AdId output = objective(&t, &m, &samples[i], w);
        CHECK(ad_backward(&t, output));
        CHECK(fabs(t.nodes[output].value - loss(&m, &samples[i], 1)) < 1e-12);
        double grad[MAX_PARAMS];
        gradient(&m, &samples[i], 1, grad);
        for (size_t k = 0; k < m.size; ++k) {
            double expected = t.nodes[w[k]].grad;
            CHECK(fabs(grad[k] - expected) < 1e-12 * (1 + fabs(expected)));
            if (expected != 0)
                exercised[k] = true;
        }
    }
    for (size_t k = 0; k < m.size; ++k)
        CHECK(exercised[k]);
}

int main(void)
{
    test_tape();
    static const Task task = {0};
    Model base = model_start(&task);
    for (Action a = KEEP; a < ACTIONS; ++a)
        audit_model(model_fork(&base, &task, a));
    Model wide = model_fork(&base, &task, GROW);
    audit_model(model_fork(&wide, &task, PRODUCTS));
    audit_model(model_fork(&wide, &task, SENSOR));
    return EXIT_SUCCESS;
}
