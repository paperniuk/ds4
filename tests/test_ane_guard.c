/* The Neural Engine speed check, on a fake clock. */
#undef NDEBUG
#include <assert.h>
#include "../ds4_ane_guard.h"

enum { FULL = 4096 };

static double clock_s;

/* Runs one pair at the given rates; true if the guard turned the ANE off. */
static bool pair(ds4_ane_guard *a, uint32_t rows, double ane_tps, double gpu_tps, bool *gpu) {
    *gpu = ds4_ane_guard_begin(a, rows, FULL, clock_s);
    clock_s += rows / (*gpu ? gpu_tps : ane_tps);
    const bool off = ds4_ane_guard_end(a, clock_s);
    clock_s += 100;  /* idle time between pairs and prompts does not count */
    return off;
}

/* An 11.7K-token prompt is three pairs, the last one not quite full. */
static void test_slow_ane_is_off_within_a_12k_prompt(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    assert(!pair(&a, 4096, 50, 380, &gpu) && !gpu);
    assert(!pair(&a, 4096, 50, 380, &gpu) && !gpu);
    assert(pair(&a, 3520, 50, 380, &gpu) && gpu);
}

static void test_fast_ane_is_checked_once(void) {
    ds4_ane_guard a = {0};
    int probes = 0;
    for (int i = 0; i < 20; i++) {
        bool gpu;
        assert(!pair(&a, 4096, 510, 390, &gpu));
        probes += gpu;
    }
    assert(probes == 1);
}

static void test_short_pairs_are_not_timed(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    for (int i = 0; i < 10; i++) assert(!pair(&a, 1100, 200, 380, &gpu) && !gpu);
    assert(a.ane_pairs == 0);
}

/* Agent turns: every prompt has one long pair and a short rest. */
static void test_slow_ane_is_off_over_several_prompts(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    assert(!pair(&a, 4096, 50, 380, &gpu) && !gpu);
    assert(!pair(&a, 1094, 50, 380, &gpu) && !gpu);
    assert(!pair(&a, 2048, 50, 380, &gpu) && !gpu);
    assert(pair(&a, 3060, 50, 380, &gpu) && gpu);
}

/* Half-size pairs run slower; a full GPU pair is no fair comparison. */
static void test_probe_is_not_much_longer_than_the_ane_pairs(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    assert(!pair(&a, 2048, 300, 280, &gpu) && !gpu);
    assert(!pair(&a, 2048, 300, 280, &gpu) && !gpu);
    assert(!pair(&a, 4096, 420, 390, &gpu) && !gpu);
    assert(!pair(&a, 4096, 420, 390, &gpu) && gpu);
}

static void test_one_slow_pair_does_not_count_against_the_ane(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    assert(!pair(&a, 4096, 60, 390, &gpu) && !gpu);
    assert(!pair(&a, 4096, 510, 390, &gpu) && !gpu);
    assert(!pair(&a, 4096, 510, 390, &gpu) && gpu);
}

static void test_ane_that_slows_down_later_is_checked_again(void) {
    ds4_ane_guard a = {0};
    bool gpu;
    for (int i = 0; i < 5; i++) assert(!pair(&a, 4096, 510, 390, &gpu));
    assert(!pair(&a, 4096, 50, 390, &gpu) && !gpu);
    assert(!pair(&a, 4096, 50, 390, &gpu) && !gpu);
    assert(pair(&a, 4096, 50, 390, &gpu) && gpu);
}

/* A pair that failed is never ended; the next one starts afresh. */
static void test_unfinished_pair_is_dropped(void) {
    ds4_ane_guard a = {0};
    assert(!ds4_ane_guard_begin(&a, 4096, FULL, 0));
    assert(!ds4_ane_guard_begin(&a, 1024, FULL, 1));
    assert(!ds4_ane_guard_end(&a, 1000));
    assert(a.ane_pairs == 0);
}

int main(void) {
    test_slow_ane_is_off_within_a_12k_prompt();
    test_fast_ane_is_checked_once();
    test_short_pairs_are_not_timed();
    test_slow_ane_is_off_over_several_prompts();
    test_probe_is_not_much_longer_than_the_ane_pairs();
    test_one_slow_pair_does_not_count_against_the_ane();
    test_ane_that_slows_down_later_is_checked_again();
    test_unfinished_pair_is_dropped();
    puts("ANE guard tests: ok");
    return 0;
}
