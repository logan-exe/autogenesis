#include "lab.h"

#include <math.h>
#include <string.h>

enum {
    INPUTS = 4,                   /* u, v, context, constant */
    STRIDE = INPUTS + 1,          /* one hidden unit, including its output weight */
    INITIAL_WIDTH = 2,
    FULL_WIDTH = INITIAL_WIDTH + 4,
    MAX_SKIP = INPUTS + 3
};

_Static_assert(FULL_WIDTH * STRIDE + MAX_SKIP <= MAX_PARAMS, "model storage too small");

Model model_start(const Task *t)
{
    Model m = {.width = INITIAL_WIDTH, .size = INITIAL_WIDTH * STRIDE + INPUTS, .action = KEEP};
    memcpy(m.w, t->initial, sizeof t->initial);
    return m;
}

Model model_fork(const Model *base, const Task *t, Action action)
{
    Model child = {.width = base->width, .action = action};
    memcpy(child.w, base->w, base->width * STRIDE * sizeof(double));
    if ((action == GROW || action == GROW_RULE) && base->width == INITIAL_WIDTH) {
        /* New units change the gradient, but initially contribute zero to prediction. */
        memcpy(child.w + base->width * STRIDE, t->growth, sizeof t->growth);
        child.width = FULL_WIDTH;
        for (size_t j = base->width; j < child.width; ++j)
            child.w[j * STRIDE + INPUTS] = 0.0;
    }

    /* The linear path moves past the new units. New input coefficients start at zero. */
    size_t extra = action == PRODUCTS ? 3 : action == SENSOR ? 1 : 0;
    size_t shared = INPUTS + (action == base->action ? extra : 0);
    memcpy(child.w + child.width * STRIDE, base->w + base->width * STRIDE,
           shared * sizeof(double));
    child.size = child.width * STRIDE + INPUTS + extra;
    return child;
}

/* Only the skip path sees products or the paid sensor. Cache this row for backprop. */
static double forward(const Model *m, const Sample *row, double x[MAX_SKIP], double h[FULL_WIDTH])
{
    x[0] = row->u;
    x[1] = row->v;
    x[2] = row->c;
    x[3] = 1.0;
    if (m->action == PRODUCTS) {
        x[4] = row->u * row->v;
        x[5] = row->c * row->u;
        x[6] = row->c * row->v;
    } else if (m->action == SENSOR) {
        x[4] = row->sensor;
    }

    double hidden = 0.0;
    for (size_t j = 0; j < m->width; ++j) {
        const double *w = m->w + j * STRIDE;
        double z = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3];
        h[j] = z < 0.0 ? 0.0 : z;
        hidden += h[j] * w[INPUTS];
    }
    double linear = 0.0;
    const size_t offset = m->width * STRIDE;
    for (size_t k = 0; k < m->size - offset; ++k)
        linear += m->w[offset + k] * x[k];
    return hidden + linear;
}

double predict(const Model *m, const Sample *row)
{
    double x[MAX_SKIP], h[FULL_WIDTH];
    return forward(m, row, x, h);
}

double loss(const Model *m, const Sample *rows, size_t n)
{
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double error = predict(m, &rows[i]) - rows[i].y;
        total += error * error;
    }
    return n ? total / n : NAN;
}

void gradient(const Model *m, const Sample *rows, size_t n, double grad[MAX_PARAMS])
{
    for (size_t k = 0; k < MAX_PARAMS; ++k)
        grad[k] = 0.0;
    const double scale = n ? 2.0 / n : 0.0;
    const size_t offset = m->width * STRIDE;
    for (size_t i = 0; i < n; ++i) {
        double x[MAX_SKIP], h[FULL_WIDTH];
        double error = (forward(m, &rows[i], x, h) - rows[i].y) * scale;
        for (size_t j = 0; j < m->width; ++j) {
            if (h[j] <= 0.0)  /* ReLU derivative at the kink is zero. */
                continue;
            const size_t start = j * STRIDE;
            double back = error * m->w[start + INPUTS];
            for (size_t k = 0; k < INPUTS; ++k)
                grad[start + k] += back * x[k];
            grad[start + INPUTS] += error * h[j];
        }
        for (size_t k = 0; k < m->size - offset; ++k)
            grad[offset + k] += error * x[k];
    }
}

static double squared_norm(const double *a, size_t size)
{
    double sum = 0.0;
    for (size_t k = 0; k < size; ++k)
        sum += a[k] * a[k];
    return sum;
}

void train(Model *m, const Sample *rows, size_t n, Rule rule, size_t steps)
{
    /* A call starts a new optimizer trajectory. Clip before accumulating momentum. */
    double moment[MAX_PARAMS] = {0};
    double grad[MAX_PARAMS];
    for (size_t step = 0; step < steps; ++step) {
        gradient(m, rows, n, grad);
        double divisor = fmax(1.0, sqrt(squared_norm(grad, m->size)) / 2.0);
        for (size_t k = 0; k < m->size; ++k)
            moment[k] = rule.decay * moment[k] + (1.0 - rule.decay) * (grad[k] / divisor);

        /* RMS normalizes the whole moment vector, not each coordinate over time. */
        double rms = rule.transform == RMS ? sqrt(squared_norm(moment, m->size) / m->size) + 1e-8 : 1.0;
        for (size_t k = 0; k < m->size; ++k) {
            double direction = moment[k];
            if (rule.transform == SIGN)
                direction = (direction > 0.0) - (direction < 0.0);
            else if (rule.transform == RMS)
                direction /= rms;
            m->w[k] -= rule.rate * direction;
        }
    }
}
