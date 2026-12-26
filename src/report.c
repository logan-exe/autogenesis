#include "study.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

FILE *open_output(const char *directory, const char *name)
{
    size_t length = strlen(directory) + strlen(name) + 2;
    char *path = malloc(length);
    if (!path) return NULL;
    snprintf(path, length, "%s/%s", directory, name);
    FILE *f = fopen(path, "wx");
    if (!f) perror(path);
    free(path);
    return f;
}

bool finish_output(FILE *f)
{
    bool failed = ferror(f);
    return fclose(f) == 0 && !failed;
}

static void episodes(FILE *out, const Episode *rows, size_t n, const Decision *decisions)
{
    fputs("index,family,initial,middle,final,gradient,product_signal,hinge_signal,preview_signal", out);
    for (int a = 0; a < ACTIONS; ++a) fprintf(out, ",mse_%s", actions[a]);
    const Policy order[] = {BASELINE, FIXED, LOSS_ONLY, DIRECT, DIAGNOSIS, SHUFFLED, PREVIEW, HINDSIGHT};
    if (decisions) {
        fputs(",predicted_family", out);
        for (size_t k = 0; k < sizeof order / sizeof order[0]; ++k) {
            const char *name = policies[order[k]];
            fprintf(out, ",choice_%s,cost_%s", name, name);
        }
        fputs(",cost_uniform", out);
    }
    fputc('\n', out);
    for (size_t i = 0; i < n; ++i) {
        const Episode *e = &rows[i];
        fprintf(out, "%zu,%s", e->index, families[e->family]);
        for (int j = 0; j < FEATURES; ++j) fprintf(out, ",%.17g", e->features[j]);
        fprintf(out, ",%.17g", e->preview);
        for (int a = 0; a < ACTIONS; ++a) fprintf(out, ",%.17g", e->mse[a]);
        if (decisions) {
            const Decision *d = &decisions[i];
            fprintf(out, ",%s", families[d->predicted]);
            for (size_t k = 0; k < sizeof order / sizeof order[0]; ++k) {
                Policy p = order[k];
                fprintf(out, ",%s,%.17g", actions[d->choice[p]], d->cost[p]);
            }
            fprintf(out, ",%.17g", d->cost[UNIFORM]);
        }
        fputc('\n', out);
    }
}

static void rules(FILE *out, const Study *s)
{
    Candidate sorted[N_RULES];
    memcpy(sorted, s->candidates, sizeof sorted);
    /* Stable ordering preserves the grid's tie break. */
    for (int i = 1; i < N_RULES; ++i) {
        Candidate next = sorted[i];
        int j = i;
        while (j && sorted[j - 1].score > next.score) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = next;
    }
    fputs("rate,decay,transform,validation_mse\n", out);
    for (int i = 0; i < N_RULES; ++i) {
        Rule r = sorted[i].rule;
        fprintf(out, "%g,%g,%s,%.17g\n", r.rate, r.decay, transforms[r.transform], sorted[i].score);
    }
}

static void json(FILE *out, const Study *s)
{
    fprintf(out, "{\n  \"environment\": {\"language\": \"C17\", \"rng\": \"SplitMix64 / Box-Muller\"},\n"
            "  \"config\": {\"seed\": %" PRIu64 ", \"search\": %zu, \"fit\": %zu, \"test\": %zu, "
            "\"k\": %d, \"sensor_price\": %g, \"preview_price\": %g, \"scalar_update_budget\": %d},\n",
            s->seed, s->search_n, s->fit_n, s->test_n, NEIGHBORS, SENSOR_PRICE, PREVIEW_PRICE, BUDGET);
    fprintf(out, "  \"branch_counts\": {\"search\": %zu, \"fit\": %zu, \"test\": %zu},\n",
            s->search_n * FAMILIAR * N_RULES, s->fit_n * FAMILIAR * ACTIONS,
            s->test_n * FAMILIES * ACTIONS);
    fprintf(out, "  \"rule\": {\"rate\": %g, \"decay\": %g, \"transform\": \"%s\"},\n"
            "  \"fixed\": \"%s\", \"matched_pairs\": %zu, \"family_accuracy\": %.17g, "
            "\"disagreements\": %zu,\n",
            s->rule.rate, s->rule.decay, transforms[s->rule.transform],
            actions[s->decisions[0].choice[FIXED]], s->test_n,
            (double)s->correct / (s->test_n * FAMILIAR), s->disagreements);
    fprintf(out, "  \"pair_costs\": {\"shared_bound\": %.17g, \"separate_bound\": %.17g, "
            "\"preview\": %.17g},\n", s->shared, s->separate, s->preview);
    fputs("  \"intervals\": {\n", out);
    for (int i = 0; i < CONTRASTS; ++i) {
        Interval d = s->differences[i];
        fprintf(out, "    \"%s\": {\"mean\": %.17g, \"low\": %.17g, \"high\": %.17g}%s\n",
                contrasts[i], d.mean, d.low, d.high, i + 1 == CONTRASTS ? "" : ",");
    }
    fputs("  },\n  \"metrics\": {\n", out);
    for (int i = 0; i <= FAMILIES; ++i) {
        const Metrics *m = i ? &s->family[i - 1] : &s->familiar;
        fprintf(out, "    \"%s\": {\n", i ? families[i - 1] : "familiar");
        for (int p = 0; p < POLICIES; ++p)
            fprintf(out, "      \"%s\": {\"cost\": %.17g, \"mse\": %.17g}%s\n",
                    policies[p], m->cost[p], m->mse[p], p + 1 == POLICIES ? "" : ",");
        fprintf(out, "    }%s\n", i == FAMILIES ? "" : ",");
    }
    fputs("  }\n}\n", out);
}

void report(FILE *out, const Study *s)
{
    fprintf(out, "# Experiment 001 · C17 run\n\n"
            "Seed **%" PRIu64 "** · %zu search, %zu fit and %zu test draws per family.\n\n",
            s->seed, s->search_n, s->fit_n, s->test_n);
    if (s->test_n < FULL_TEST) fputs("**Smoke test only.** Use a full run for comparisons.\n\n", out);
    fprintf(out, "Search selected **%s** with step size %g and decay %g. "
            "The fixed policy uses **%s**. Diagnosis and direct prediction differed on "
            "**%zu of %zu** familiar cases.\n\n",
            transforms[s->rule.transform], s->rule.rate, s->rule.decay,
            actions[s->decisions[0].choice[FIXED]], s->disagreements, s->test_n * FAMILIAR);
    fputs("## Policy scores\n\nLower is better. Cost adds sensor and preview charges to MSE. "
          "Wave is held out. Hindsight uses final scores.\n\n"
          "| Policy | Familiar MSE | Familiar cost | Wave MSE | Wave cost |\n"
          "| --- | ---: | ---: | ---: | ---: |\n", out);
    for (int p = 0; p < POLICIES; ++p)
        fprintf(out, "| %s | %.5f | %.5f | %.5f | %.5f |\n", policies[p],
                s->familiar.mse[p], s->familiar.cost[p], s->family[WAVE].mse[p], s->family[WAVE].cost[p]);
    fputs("\n## Paired differences\n\nNegative values favor the first policy. "
          "Intervals resample whole test draws 5,000 times conditional on this fit.\n\n"
          "| Contrast | Mean | 95% interval |\n| --- | ---: | ---: |\n", out);
    for (int i = 0; i < CONTRASTS; ++i) {
        Interval d = s->differences[i];
        fprintf(out, "| %s | %+.5f | [%+.5f, %+.5f] |\n", contrasts[i], d.mean, d.low, d.high);
    }
    fputs("\n## Mean cost by task\n\n| Family | Fixed | Direct | Diagnosis | Preview | Hindsight |\n"
          "| --- | ---: | ---: | ---: | ---: | ---: |\n", out);
    for (int f = 0; f < FAMILIES; ++f) {
        const double *c = s->family[f].cost;
        fprintf(out, "| %s | %.5f | %.5f | %.5f | %.5f | %.5f |\n", families[f],
                c[FIXED], c[DIRECT], c[DIAGNOSIS], c[PREVIEW], c[HINDSIGHT]);
    }
    fprintf(out, "\nAll %zu pairs passed the identical-history check. Across familiar tasks "
            "family prediction accuracy was %.1f%%.\n\n"
            "On the sensor pairs, the best shared action in hindsight costs %.5f. "
            "The best separate actions cost %.5f. The paid preview costs %.5f.\n\n",
            s->test_n, 100.0 * s->correct / (s->test_n * FAMILIAR), s->shared, s->separate, s->preview);
    fputs("[Test data](episodes.csv) · [Fit data](fit.csv) · [Rule search](rules.csv) · "
          "[Summary](summary.json) · [Sensor chart](preview.svg)\n", out);
}

void replication(FILE *out, const Study *s, bool header)
{
    if (header) {
        fputs("seed,rate,decay,transform,fixed_action,fixed,direct,diagnosis,preview", out);
        for (int j = 0; j < CONTRASTS; ++j) fprintf(out, ",%s", contrasts[j]);
        fputs(",disagreements,wave_fixed,wave_direct,wave_diagnosis,wave_preview\n", out);
    }
    const double *c = s->familiar.cost, *w = s->family[WAVE].cost;
    fprintf(out, "%" PRIu64 ",%g,%g,%s,%s,%.17g,%.17g,%.17g,%.17g",
            s->seed, s->rule.rate, s->rule.decay, transforms[s->rule.transform],
            actions[s->decisions[0].choice[FIXED]], c[FIXED], c[DIRECT], c[DIAGNOSIS], c[PREVIEW]);
    for (int i = 0; i < CONTRASTS; ++i) fprintf(out, ",%.17g", s->differences[i].mean);
    fprintf(out, ",%zu,%.17g,%.17g,%.17g,%.17g\n",
            s->disagreements, w[FIXED], w[DIRECT], w[DIAGNOSIS], w[PREVIEW]);
}

bool write_study(const char *directory, const Study *s)
{
    FILE *f = open_output(directory, "rules.csv");
    if (!f) return false;
    rules(f, s);
    if (!finish_output(f)) return false;
    f = open_output(directory, "fit.csv");
    if (!f) return false;
    episodes(f, s->fit, s->fit_n * FAMILIAR, NULL);
    if (!finish_output(f)) return false;
    f = open_output(directory, "episodes.csv");
    if (!f) return false;
    episodes(f, s->test, s->test_n * FAMILIES, s->decisions);
    if (!finish_output(f)) return false;
    f = open_output(directory, "summary.json");
    if (!f) return false;
    json(f, s);
    if (!finish_output(f) || !write_figures(directory, s)) return false;
    /* Write the report last so it never links to files still being generated. */
    f = open_output(directory, "report.md");
    if (!f) return false;
    report(f, s);
    return finish_output(f);
}
