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

static void test_small_pool_and_prices(void)
{
    Episode row = {.family = WAVE, .mse = {3, 4, 0.1, 0.1, 0, 1, 2}};
    CHECK(controller_fit(NULL, 1, 0) == NULL);
    CHECK(controller_fit(&row, 0, 0) == NULL);
    CHECK(controller_fit(&row, 1, 0) == NULL);  /* Exclude the transfer family. */
    row.family = PRODUCT;
    Controller *c = controller_fit(&row, 1, 123);
    CHECK(c != NULL);
    Decision d = decide(c, row.features, 0);
    CHECK(d.predicted == PRODUCT);
    CHECK(d.choice[BASELINE] == CONTINUE);
    /* Sensor has lower MSE but costs more. GROW wins a tie with PRODUCTS. */
    for (size_t p = FIXED; p < HINDSIGHT; ++p)
        if (p != UNIFORM)
            CHECK(d.choice[p] == GROW);
    controller_free(c);

    Episode test = {.family = WAVE, .mse = {2, 3, 4, 5, 1, 6, 7}};
    score(&d, &test);
    CHECK(d.choice[HINDSIGHT] == SENSOR);
    CHECK(d.cost[HINDSIGHT] == 1.0 + SENSOR_PRICE);
    CHECK(d.mse[HINDSIGHT] == 1.0);
    CHECK(d.cost[BASELINE] == 3.0);
    CHECK(d.cost[DIRECT] == 4.0);
    CHECK(d.mse[UNIFORM] == 4.0);
    CHECK(fabs(d.cost[UNIFORM] - (4.0 + SENSOR_PRICE / ACTIONS)) < 1e-12);
}

static void test_ties_and_preview(void)
{
    /* All visible signals tie at the k-th neighbor. Taking only the first
       k rows would select KEEP and classify the episode as NOISE. */
    Episode fit[2 * NEIGHBORS];
    for (size_t i = 0; i < NEIGHBORS; ++i) {
        fit[i] = (Episode){.family = NOISE, .mse = {0, 2, 2, 2, 0, 2, 2}};
        fit[i + NEIGHBORS] = (Episode){
            .family = MISSING, .preview = 1, .mse = {1, 2, 2, 2, 0, 2, 2}
        };
    }
    Controller *c = controller_fit(fit, 2 * NEIGHBORS, 42);
    CHECK(c != NULL);
    Decision left = decide(c, fit[0].features, 0);
    Decision right = decide(c, fit[0].features, 1);
    CHECK(left.predicted == MISSING && right.predicted == MISSING);
    CHECK(left.choice[DIRECT] == SENSOR && left.choice[DIAGNOSIS] == SENSOR);
    for (size_t p = 0; p < PREVIEW; ++p)
        CHECK(left.choice[p] == right.choice[p]);
    CHECK(left.choice[PREVIEW] == KEEP);
    CHECK(right.choice[PREVIEW] == SENSOR);
    score(&left, &fit[0]);
    score(&right, &fit[NEIGHBORS]);
    CHECK(left.cost[PREVIEW] == PREVIEW_PRICE);
    CHECK(right.cost[PREVIEW] == SENSOR_PRICE + PREVIEW_PRICE);
    CHECK(right.mse[PREVIEW] == 0);
    CHECK(right.cost[DIRECT] == SENSOR_PRICE);
    controller_free(c);
}

static void test_scales_and_family_table(void)
{
    /* The first group is closest by loss only and by unscaled Euclidean
       distance. Scaling all six signals moves the second group closest.
       The SLOW mean favors RULE despite its nearest members favoring GROW. */
    Episode fit[4 * NEIGHBORS];
    for (size_t i = 0; i < NEIGHBORS; ++i) {
        fit[i] = (Episode){
            .family = HINGES, .features = {[5] = 0.01}, .mse = {0, 2, 2, 2, 2, 2, 2}
        };
        fit[i + NEIGHBORS] = (Episode){
            .family = SLOW, .features = {10}, .mse = {2, 2, 0, 2, 2, 2, 2}
        };
        fit[i + 2 * NEIGHBORS] = fit[i + 3 * NEIGHBORS] = (Episode){
            .family = SLOW, .features = {1000}, .mse = {2, 2, 2, 2, 2, 0, 2}
        };
    }
    Controller *c = controller_fit(fit, 4 * NEIGHBORS, 100);
    CHECK(c != NULL);
    double query[FEATURES] = {0};
    Decision d = decide(c, query, 0);
    CHECK(d.choice[LOSS_ONLY] == KEEP);
    CHECK(d.choice[FIXED] == RULE);
    CHECK(d.choice[DIRECT] == GROW);
    CHECK(d.choice[PREVIEW] == GROW);
    CHECK(d.predicted == SLOW);
    CHECK(d.choice[DIAGNOSIS] == RULE);
    controller_free(c);
}

static void test_posterior_mixture(void)
{
    /* HINGES wins the vote, but mistakes on SLOW are more expensive. */
    Episode fit[] = {
        {.family = HINGES, .mse = {0, 4, 1, 4, 4, 4, 4}},
        {.family = HINGES, .mse = {0, 4, 1, 4, 4, 4, 4}},
        {.family = SLOW,   .mse = {3, 4, 0, 4, 4, 4, 4}},
    };
    Controller *c = controller_fit(fit, 3, 1);
    CHECK(c != NULL);
    Decision d = decide(c, fit[0].features, 0);
    CHECK(d.predicted == HINGES);
    CHECK(d.choice[DIAGNOSIS] == GROW);
    CHECK(d.choice[SHUFFLED] == GROW);
    controller_free(c);
}

int main(void)
{
    test_small_pool_and_prices();
    test_ties_and_preview();
    test_scales_and_family_table();
    test_posterior_mixture();
    return EXIT_SUCCESS;
}
