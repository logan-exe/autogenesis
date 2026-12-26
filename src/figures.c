/* README figures are reconstructed from the same run as the numerical report. */
#include "study.h"

#include <math.h>

static const char ink[] = "#0a1424", mint[] = "#61fbd5", coral[] = "#ffac85";
static const char white[] = "#f2f8fc", muted[] = "#abbad0";

static FILE *begin_svg(const char *directory, const char *name, int height, const char *title)
{
    FILE *out = open_output(directory, name);
    if (!out) return NULL;
    fprintf(out, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"%d\" "
                 "viewBox=\"0 0 1200 %d\" role=\"img\">\n"
                 "<title>%s</title>\n"
                 "<rect width=\"1200\" height=\"%d\" rx=\"18\" fill=\"%s\"/>\n",
            height, height, title, height, ink);
    return out;
}

static bool end_svg(FILE *out)
{
    fputs("</svg>\n", out);
    return finish_output(out);
}

static void label(FILE *out, int x, double y, const char *text, int size,
                  const char *color, int weight, const char *anchor, bool mono)
{
    fprintf(out, "<text x=\"%d\" y=\"%g\" text-anchor=\"%s\" fill=\"%s\" "
                 "font-size=\"%d\" font-weight=\"%d\" font-family=\"%s\" "
                 "xml:space=\"preserve\">%s</text>\n",
            x, y, anchor, color, size, weight,
            mono ? "monospace" : "Arial, Helvetica, sans-serif", text);
}

static bool surface(const char *directory, const Study *s)
{
    /* Replay the first held-out product branch at context +1. */
    Task task;
    generate(&task, PRODUCT, TEST, 0, s->seed);
    Checkpoint state = prepare(&task, PRODUCT);
    Model model = intervene(&state, &task, PRODUCTS, s->rule);

    enum { GRID = 29 };
    typedef struct { double x, y; } Point;
    Point mesh[GRID][GRID];
    double low = INFINITY, high = -INFINITY;
    for (int i = 0; i < GRID; ++i) {
        double v = -1.7 + 3.4 * i / (GRID - 1);
        for (int j = 0; j < GRID; ++j) {
            double u = -1.7 + 3.4 * j / (GRID - 1);
            Sample row = {.u = u, .v = v, .c = 1};
            double y = (u + v) * 26 - predict(&model, &row) * 32;
            if (!isfinite(y)) return false;
            mesh[i][j] = (Point){918 + (u - v) * 72, y};
            low = fmin(low, y);
            high = fmax(high, y);
        }
    }
    /* Fit the vertical projection to the available space across seeds. */
    double scale = high > low ? 247 / (high - low) : 0.0;
    for (int i = 0; i < GRID; ++i)
        for (int j = 0; j < GRID; ++j)
            mesh[i][j].y = 159 + (mesh[i][j].y - (low + high) / 2) * scale;

    FILE *out = begin_svg(directory, "surface.svg", 350,
                          "Autogenesis. A learned product surface from Experiment 001.");
    if (!out) return false;
    fputs("<defs><linearGradient id=\"tint\" x1=\"0%\" y1=\"0%\" x2=\"100%\" y2=\"100%\">"
          "<stop stop-color=\"#80acff\"/><stop offset=\"0.65\" stop-color=\"#61fbd5\"/>"
          "<stop offset=\"1\" stop-color=\"#dbffab\"/></linearGradient></defs>\n", out);
    for (int transpose = 0; transpose < 2; ++transpose) {
        for (int i = 0; i < GRID; ++i) {
            fprintf(out, "<polyline fill=\"none\" stroke=\"url(#tint)\" stroke-width=\"1.6\" "
                         "opacity=\"%s\" points=\"", i % 4 == 0 ? "1" : "0.64");
            for (int j = 0; j < GRID; ++j) {
                Point p = transpose ? mesh[j][i] : mesh[i][j];
                fprintf(out, "%s%.1f,%.1f", j ? " " : "", p.x, p.y);
            }
            fputs("\"/>\n", out);
        }
    }
    for (int i = 0; i < GRID; i += 4)
        for (int j = 0; j < GRID; j += 4)
            fprintf(out, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"2.5\" fill=\"%s\"/>\n",
                    mesh[i][j].x, mesh[i][j].y, white);

    label(out, 54, 67, "PURE C17   /   EXPERIMENT 001", 18, mint, 400, "start", true);
    label(out, 50, 163, "Autogenesis", 86, white, 700, "start", false);
    label(out, 55, 217, "When should a neural network change?", 29, muted, 400, "start", false);
    fprintf(out, "<path d=\"M56 277h40\" stroke=\"%s\" stroke-width=\"3\"/>\n", mint);
    label(out, 113, 284, "Diagnosis   /   Growth   /   Learning rules", 21, white, 400, "start", false);
    label(out, 917, 320, "PREDICTION SURFACE   &#183;   PRODUCT TASK", 16, muted, 400, "middle", true);
    return end_svg(out);
}

static bool preview(const char *directory, const Study *s)
{
    const Family groups[] = {MISSING, NOISE};
    const char *const names[] = {"Useful sensor", "Decoy sensor"};
    const char *const colors[] = {mint, coral};
    size_t used[2] = {0};
    for (size_t i = 0; i < s->test_n; ++i)
        for (size_t g = 0; g < 2; ++g)
            used[g] += s->decisions[i * FAMILIES + groups[g]].choice[PREVIEW] == SENSOR;

    char text[192];
    snprintf(text, sizeof text, "The policy chose the useful sensor in %zu of %zu cases "
             "and the decoy in %zu of %zu.", used[0], s->test_n, used[1], s->test_n);
    FILE *out = begin_svg(directory, "preview.svg", 438, text);
    if (!out) return false;
    snprintf(text, sizeof text, "What can %d sensor readings tell us?", PREVIEW_N);
    label(out, 50, 58, text, 34, white, 700, "start", false);
    label(out, 50, 95, "Each dot represents a test episode. Filled dots mark the decision "
          "to use the sensor.", 22, muted, 400, "start", false);
    for (int tick = -2; tick <= 2; ++tick) {
        double value = 0.5 * tick, y = 252 - 109 * value;
        fprintf(out, "<path d=\"M104 %gh806\" stroke=\"#34435a\" stroke-dasharray=\"4 5\"/>\n", y);
        snprintf(text, sizeof text, "%g", value);
        label(out, 83, y + 6, text, 17, muted, 400, "end", false);
    }
    for (int g = 0; g < 2; ++g) {
        int center = 161 + 122 * g;
        label(out, 960, center, names[g], 22, colors[g], 700, "start", false);
        snprintf(text, sizeof text, "%zu / %zu", used[g], s->test_n);
        label(out, 960, center + 40, text, 28, colors[g], 700, "start", true);

        /* The two observations from each matched draw share the same x coordinate. */
        for (size_t i = 0; i < s->test_n; ++i) {
            size_t k = i * FAMILIES + groups[g];
            double x = s->test_n > 1 ? 110 + 794.0 * i / (s->test_n - 1) : 507;
            double y = 252 - 109 * s->test[k].preview;
            const char *fill = s->decisions[k].choice[PREVIEW] == SENSOR ? colors[g] : ink;
            fprintf(out, "<circle cx=\"%.2f\" cy=\"%.2f\" r=\"4.1\" fill=\"%s\" "
                         "stroke=\"%s\" stroke-width=\"1.6\"/>\n", x, y, fill, colors[g]);
        }
    }
    snprintf(text, sizeof text, "%zu paired draws   /   Vertical axis shows "
             "residual&#8211;sensor cosine similarity", s->test_n);
    label(out, 110, 405, text, 19, muted, 400, "start", false);
    return end_svg(out);
}

bool write_figures(const char *directory, const Study *study)
{
    return surface(directory, study) && preview(directory, study);
}
