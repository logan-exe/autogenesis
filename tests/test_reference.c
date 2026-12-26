/* Replay the archived Python study with no dependency on its runtime. */
#include "study.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
    exit(EXIT_FAILURE); \
} } while (0)

static double number(const char *field)
{
    CHECK(field);
    char *end;
    double value = strtod(field, &end);
    CHECK(end != field && !*end && isfinite(value));
    return value;
}

/* The archived tables contain simple unquoted, comma-separated numeric records. */
static Episode parse(char *row)
{
    Episode e = {0};
    const char *index = strtok(row, ",\r\n");
    const char *name = strtok(NULL, ",\r\n");
    CHECK(index && name);
    e.index = (size_t)number(index);
    while (e.family < FAMILIES && strcmp(families[e.family], name)) ++e.family;
    CHECK(e.family != FAMILIES);
    for (int j = 0; j < FEATURES; ++j) e.features[j] = number(strtok(NULL, ",\r\n"));
    e.preview = number(strtok(NULL, ",\r\n"));
    for (int a = 0; a < ACTIONS; ++a) e.mse[a] = number(strtok(NULL, ",\r\n"));
    return e;
}

static void replay_product(const Episode *expected)
{
    Task t = {0};
    FILE *f = fopen("tests/data/product.txt", "r");
    CHECK(f && fscanf(f, "%lf", &t.rate) == 1);
    for (int i = 0; i < 6; ++i) {
        double *w = i < 2 ? t.initial[i] : t.growth[i - 2];
        for (int k = 0; k < 5; ++k) CHECK(fscanf(f, "%lf", &w[k]) == 1);
    }
    for (int i = 0; i < TRAIN_N * 2; ++i) {
        Sample *s = i < TRAIN_N ? &t.train[i] : &t.validation[i - TRAIN_N];
        CHECK(fscanf(f, "%lf %lf %lf %lf %lf", &s->u, &s->v, &s->c, &s->y, &s->sensor) == 5);
    }
    fclose(f);
    CHECK(expected->family == PRODUCT && expected->index == 0);
    Episode e = evaluate(&t, PRODUCT, FIT, 0, (Rule){0.04, 0, RMS});
    for (int j = 0; j < FEATURES; ++j) CHECK(fabs(e.features[j] - expected->features[j]) < 1e-10);
    CHECK(fabs(e.preview - expected->preview) < 1e-10);
    for (int a = 0; a < ACTIONS; ++a) {
        printf("%s MSE difference %.3g\n", actions[a], fabs(e.mse[a] - expected->mse[a]));
        CHECK(fabs(e.mse[a] - expected->mse[a]) < 1e-10);
    }
}

int main(void)
{
    char line[2048];
    FILE *f = fopen("results/001/fit.csv", "r");
    CHECK(f && fgets(line, sizeof line, f));
    Episode fit[FULL_FIT * FAMILIAR];
    for (int i = 0; i < FULL_FIT * FAMILIAR; ++i) {
        CHECK(fgets(line, sizeof line, f));
        fit[i] = parse(line);
    }
    fclose(f);
    replay_product(&fit[PRODUCT]);
    Controller *controller = controller_fit(fit, FULL_FIT * FAMILIAR, 42);
    CHECK(controller);
    f = fopen("results/001/episodes.csv", "r");
    CHECK(f && fgets(line, sizeof line, f));
    const Policy order[] = { BASELINE, FIXED, LOSS_ONLY, DIRECT, DIAGNOSIS, SHUFFLED, PREVIEW, HINDSIGHT };
    size_t checked = 0;
    while (fgets(line, sizeof line, f)) {
        Episode e = parse(line);
        Decision d = decide(controller, e.features, e.preview);
        score(&d, &e);
        const char *predicted = strtok(NULL, ",\r\n");
        CHECK(predicted && !strcmp(predicted, families[d.predicted]));
        for (size_t i = 0; i < sizeof order / sizeof order[0]; ++i) {
            Policy p = order[i];
            const char *choice = strtok(NULL, ",\r\n");
            double cost = number(strtok(NULL, ",\r\n"));
            /* Shuffled labels use a different PRNG in the native implementation. */
            if (p == SHUFFLED) continue;
            CHECK(choice && !strcmp(choice, actions[d.choice[p]]));
            CHECK(fabs(cost - d.cost[p]) < 1e-12);
        }
        CHECK(fabs(number(strtok(NULL, ",\r\n")) - d.cost[UNIFORM]) < 1e-12);
        ++checked;
    }
    CHECK(checked == FULL_TEST * FAMILIES && !ferror(f));
    fclose(f);
    controller_free(controller);
    printf("Replayed %zu archived decisions.\n", checked);
    return 0;
}
