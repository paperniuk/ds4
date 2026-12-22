/* The ANE should make a prefill faster, but on some Macs it ran far slower
 * than the GPU alone (paperniuk/ds4#3: 35 tok/s instead of about 400), with
 * no evaluation failing.  So the ANE is checked against the GPU: once two
 * chunk pairs ran with it, in one prompt or over several, the next pair runs
 * on the GPU alone and the ANE is turned off for the process if the GPU was
 * faster.  After the check, an ANE pair at less than half the checked
 * rate repeats it.  DS4_ANE_GUARD=0 turns it off.
 *
 * Short pairs run at a lower rate, and comparing them with a long GPU pair
 * would blame the ANE for it.  So pairs under half the full size are not
 * timed, and the probe pair is not much longer than the ANE pair it is
 * compared with.  That is the fastest one, so a pair slowed by page-ins is
 * not held against the ANE. */
#ifndef DS4_ANE_GUARD_H
#define DS4_ANE_GUARD_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DS4_ANE_GUARD_PAIRS 2u        /* ANE pairs timed before the GPU probe */
#define DS4_ANE_GUARD_GPU_MARGIN 1.1  /* the GPU has to be this much faster */
#define DS4_ANE_GUARD_RECHECK 0.5     /* recheck below this part of the kept rate */

typedef enum {
    DS4_ANE_GUARD_IDLE = 0,  /* nothing is timed */
    DS4_ANE_GUARD_ANE,       /* a pair with the ANE */
    DS4_ANE_GUARD_GPU,       /* the probe pair on the GPU alone */
} ds4_ane_guard_kind;

typedef struct {
    double start;             /* when the timed pair started */
    uint32_t rows;            /* its rows */
    ds4_ane_guard_kind kind;
    uint32_t ane_pairs;       /* ANE pairs timed since the last check */
    double ane_tps;           /* the best of their rates */
    uint32_t ane_rows;        /* the rows of the pair that ran at it */
    double kept_tps;          /* ANE rate when the last check kept it, 0 unchecked */
} ds4_ane_guard;

static inline bool ds4_ane_guard_enabled(void) {
    const char *e = getenv("DS4_ANE_GUARD");
    return !e || strcmp(e, "0") != 0;
}

/* Starts timing a pair of rows tokens, full_rows being the largest pair.
 * True if it should run on the GPU alone. */
static inline bool ds4_ane_guard_begin(ds4_ane_guard *a, uint32_t rows, uint32_t full_rows, double now) {
    a->kind = DS4_ANE_GUARD_IDLE;
    if ((uint64_t)rows * 2u < full_rows) return false;
    const bool probe = a->kept_tps == 0 && a->ane_pairs >= DS4_ANE_GUARD_PAIRS &&
                       (uint64_t)rows * 2u <= (uint64_t)a->ane_rows * 3u;
    a->kind = probe ? DS4_ANE_GUARD_GPU : DS4_ANE_GUARD_ANE;
    a->rows = rows;
    a->start = now;
    return probe;
}

/* The pair completed on the GPU too; true when the ANE should
 * be turned off. */
static inline bool ds4_ane_guard_end(ds4_ane_guard *a, double now) {
    const ds4_ane_guard_kind kind = a->kind;
    a->kind = DS4_ANE_GUARD_IDLE;
    if (kind == DS4_ANE_GUARD_IDLE || now <= a->start) return false;
    const double tps = a->rows / (now - a->start);
    if (kind == DS4_ANE_GUARD_ANE) {
        if (a->kept_tps > 0) {
            if (tps >= DS4_ANE_GUARD_RECHECK * a->kept_tps) return false;
            a->kept_tps = 0;
        }
        a->ane_pairs++;
        if (tps > a->ane_tps) {
            a->ane_tps = tps;
            a->ane_rows = a->rows;
        }
        return false;
    }
    const double ane = a->ane_tps;
    a->ane_pairs = 0;
    a->ane_tps = 0;
    a->ane_rows = 0;
    if (tps > DS4_ANE_GUARD_GPU_MARGIN * ane) {
        fprintf(stderr, "ds4: the Neural Engine made the prefill slower (%.0f tok/s with it, %.0f without); "
                        "the GPU runs it alone from now on\n", ane, tps);
        return true;
    }
    fprintf(stderr, "ds4: Neural Engine prefill check: %.0f tok/s with it, %.0f without\n", ane, tps);
    a->kept_tps = ane;
    return false;
}

#endif
