#include "study.h"
#include <math.h>
#include <stdlib.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)

int main(void)
{
    Study *s = malloc(sizeof *s);
    CHECK(s && study_run(s, 42, true));
    CHECK(s->fit_n == 4 && s->test_n == 3 && valid_pairs(s));
    CHECK(s->separate <= s->shared && s->separate <= s->preview);
    CHECK(s->correct <= s->test_n * FAMILIAR);
    double dx = 0;
    for (size_t i = 0; i < s->test_n * FAMILIES; ++i) {
        const Decision *d = &s->decisions[i];
        CHECK(s->test[i].family == i % FAMILIES);
        if (s->test[i].family != WAVE)
            dx += d->cost[DIAGNOSIS] - d->cost[DIRECT];
        for (int p = 0; p < POLICIES; ++p)
            CHECK(d->cost[p] >= d->cost[HINDSIGHT] - 1e-12);
    }
    CHECK(fabs(dx / (s->test_n * FAMILIAR) - s->differences[0].mean) < 1e-12);
    for (int i = 0; i < CONTRASTS; ++i)
        CHECK(s->differences[i].low <= s->differences[i].high);
    s->test[MISSING].features[0] += 1;
    CHECK(!valid_pairs(s));
    s->test[MISSING].features[0] = s->test[NOISE].features[0];
    s->decisions[MISSING].choice[DIRECT] = ACTIONS;
    CHECK(!valid_pairs(s));
    free(s);
    return 0;
}
