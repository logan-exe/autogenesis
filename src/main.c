#include "study.h"

#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define CREATE_DIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#define CREATE_DIR(path) mkdir(path, 0777)
#endif

static void usage(FILE *out)
{
    fputs("autogenesis [--out DIR] [--seed UINT64] [--quick]\n"
          "autogenesis --replicate [--out DIR]\n\n"
          "Run Experiment 001. A new output directory is required.\n"
          "  --out DIR      Default runs/pilot or runs/replications\n"
          "  --seed N       Root seed, default 42\n"
          "  --quick        Small smoke test only\n"
          "  --replicate    Full refits for seeds 101 through 108\n", out);
}

/* Parents can exist. Never reuse a run directory, even after a failed run. */
static bool new_directory(char *path)
{
    for (char *p = path + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = '\0';
        int rc = CREATE_DIR(path);
        *p = '/';
        if (rc && errno != EEXIST) return false;
    }
    return CREATE_DIR(path) == 0;
}

static bool run(const char *out, Study *s, uint64_t seed, bool quick)
{
    if (!study_run(s, seed, quick)) {
        fputs("Study failed. Check allocation, finite scores and paired histories.\n", stderr);
        return false;
    }
    if (!write_study(out, s)) {
        fprintf(stderr, "Could not finish writing %s. Discard the partial run.\n", out);
        return false;
    }
    return true;
}

static bool replicate(const char *out, Study *s)
{
    size_t length = strlen(out) + 5;
    char *child = malloc(length);
    if (!child) return false;
    FILE *f = open_output(out, "replications.csv");
    bool ok = f != NULL;
    for (unsigned seed = 101; ok && seed <= 108; ++seed) {
        snprintf(child, length, "%s/%u", out, seed);
        ok = CREATE_DIR(child) == 0 && run(child, s, seed, false);
        if (ok) {
            replication(f, s, seed == 101);
            printf("Completed seed %u\n", seed);
        }
    }
    free(child);
    return f && finish_output(f) && ok;
}

int main(int argc, char **argv)
{
    uint64_t seed = 42;
    bool quick = false, repeat = false, seeded = false;
    const char *target = NULL;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) {
            usage(stdout);
            return 0;
        }
        if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--replicate")) repeat = true;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc && !seeded) {
            const char *arg = argv[++i];
            if (!*arg || strspn(arg, "0123456789") != strlen(arg)) goto invalid;
            errno = 0;
            uintmax_t number = strtoumax(arg, NULL, 10);
            if (errno || number > UINT64_MAX) goto invalid;
            seed = (uint64_t)number;
            seeded = true;
        } else if (!strcmp(argv[i], "--out") && i + 1 < argc && !target) {
            target = argv[++i];
            if (!*target || !strncmp(target, "--", 2)) goto invalid;
        } else goto invalid;
    }
    if (repeat && (seeded || quick)) goto invalid;
    if (!target) target = repeat ? "runs/replications" : "runs/pilot";
    char *out = malloc(strlen(target) + 1);
    Study *s = malloc(sizeof *s);
    if (!out || !s) {
        free(out);
        free(s);
        fputs("Insufficient memory.\n", stderr);
        return EXIT_FAILURE;
    }
    strcpy(out, target);
#ifdef _WIN32
    for (char *p = out; *p; ++p)
        if (*p == '\\') *p = '/';
#endif
    size_t len = strlen(out);
    while (len > 1 && out[len - 1] == '/') out[--len] = '\0';
    bool ok = new_directory(out);
    if (!ok) {
        perror(out);
        fputs("Choose a fresh directory with --out.\n", stderr);
    } else {
        ok = repeat ? replicate(out, s) : run(out, s, seed, quick);
        if (ok && !repeat) report(stdout, s);
        if (ok) printf("\nSaved results in %s\n", out);
    }
    free(s);
    free(out);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;

invalid:
    usage(stderr);
    return 2;
}
