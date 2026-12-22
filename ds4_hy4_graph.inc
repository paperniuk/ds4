/* Hy4 Flash Metal graph. SwiGLU, weight projections and expert down/reduce
 * use the same DS4 quantized primitives as the Qwen graph. */
#include <assert.h>

#include "ds4_hy4_metal.h"
#include "ds4_hy4_ane.inc"

/* Per-token scratch for the configured Hy4 prefill chunk. Each expert can
 * appear once per token, so the MoE lists need one entry per token per expert. */
#define HY4_PIPE_ROWS(X) \
    X(token_ids, 1, int32_t) \
    X(engram_valid, 1, int32_t) \
    X(streams, 4 * HY4_DIM, float) \
    X(post, 4, float) \
    X(norm, HY4_DIM, float) \
    X(branch, HY4_DIM, float) \
    X(shared, HY4_DIM, float) \
    X(engram, HY4_ENGRAM_LAYERS * HY4_LATENT, float)

#define HY4_SCRATCH_ROWS(X) \
    HY4_PIPE_ROWS(X) \
    X(flat_norm, 4 * HY4_DIM, float) \
    X(mix, 8, float) \
    X(qa, 1024, float) \
    X(q, 64 * 256, float) \
    X(kv, HY4_KV, float) \
    X(absorbed, 64 * 512, float) \
    X(attended, 64 * 512, float) \
    X(gate, 64 * 256, float) \
    X(ff_up, 13824, float) \
    X(ff_mid, 13824, float) \
    X(index_q, 16 * 128, float) \
    X(index_k, 128, float) \
    X(pool_v, 128, float) \
    X(pool_gate, 128, float) \
    X(index_w, 16, float) \
    X(selected, HY4_HIST_GROUPS, int32_t) \
    X(router, HY4_EXPERTS, float) \
    X(experts, HY4_ACTIVE, int32_t) \
    X(expert_lists, HY4_EXPERTS, int32_t) \
    X(expert_probs, HY4_ACTIVE, float) \
    X(latent, HY4_LATENT, float) \
    X(expert_mid, HY4_ACTIVE * HY4_LATENT, float) \
    X(expert_down, HY4_ACTIVE * HY4_LATENT, float)

typedef struct {
    ds4_gpu_tensor *kv, *pool, *pending;
} hy4_cache;

typedef struct {
    ds4_gpu_tensor *indices[HY4_DFLY_LAYERS];
    ds4_gpu_tensor *hidden, *states, *embed, *context, *context_embed, *context_hidden, *logits, *top;
    float *target_logits;
    uint32_t pos, row;
    uint32_t probes, pause;
    double single_sec, verify_sec_per_token;
} hy4_draft_graph;

static void hy4_draft_reset(hy4_draft_graph *d) {
    if (!d) return;
    d->pos = d->row = d->probes = d->pause = 0;
    d->single_sec = d->verify_sec_per_token = 0;
}

#define HY4_FIELD(name, columns, type) ds4_gpu_tensor *name;
typedef struct {
    HY4_PIPE_ROWS(HY4_FIELD)
    ds4_gpu_tensor *engram_layer[HY4_ENGRAM_LAYERS];
    ds4_gpu_tensor *saved_cache;
    int set;
} hy4_pipe;

typedef struct {
    hy4_cache layer[HY4_LAYERS];
    ds4_gpu_tensor *scores, *attention_partials, *logits, *expert_counts;
    ds4_gpu_tensor *engram_layer[HY4_ENGRAM_LAYERS];
    HY4_SCRATCH_ROWS(HY4_FIELD)
#undef HY4_FIELD
    float *engram_staging;
    uint32_t cap, ctx, ring, pending_ring;
    /* Oldest valid positions, accounting for speculative writes and loads. */
    uint32_t raw_first, pending_first;
    bool decode_attention;
    hy4_draft_graph *draft;
    hy4_pipe *pipe;
} ds4_hy4_graph;

static void hy4_cache_note_write(ds4_hy4_graph *g, uint32_t pos, uint32_t end) {
    g->raw_first = hy4_ring_after_write(g->raw_first, pos, end, g->ring);
    if (g->scores)
        g->pending_first = hy4_ring_after_write(g->pending_first, pos, end, g->pending_ring);
}

static uint32_t hy4_prefill_cap(uint32_t ctx, uint32_t requested) {
    uint32_t cap = requested ? requested : HY4_PREFILL;
    if (cap > HY4_PREFILL_MAX) cap = HY4_PREFILL_MAX;
    return cap < ctx ? cap : ctx;
}

static uint64_t hy4_index_score_bytes(uint32_t ctx, uint32_t cap) {
    return ctx > 2048 ? (uint64_t)cap * (ctx / 4) * sizeof(float) : 0;
}

static bool hy4_use_decode_attention(void) {
    const char *enabled = getenv("DS4_HY4_DECODE_ATTN");
    return !enabled || strcmp(enabled, "0") != 0;
}

// Each partition carries 512 value sums, a softmax maximum and denominator.
// Sparse layers have 32 heads and up to 2048 keys; windowed layers have 64 and up to 512.
static uint64_t hy4_attention_partial_bytes(uint32_t ctx, bool decode_attention) {
    const uint32_t sparse_keys = ctx < 2048 ? ctx : 2048;
    const uint32_t window_keys = ctx < HY4_WINDOW ? ctx : HY4_WINDOW;
    uint32_t partitions = ctx >= 512 ? 32 * ((sparse_keys + 31) / 32) : 0;
    if (ctx >= 128 && decode_attention) {
        const uint32_t window_partitions = 64 * ((window_keys + 31) / 32);
        if (window_partitions > partitions) partitions = window_partitions;
    }
    return (uint64_t)partitions * 514 * sizeof(float);
}

static ds4_context_memory hy4_context_memory(uint32_t ctx, uint32_t requested) {
    ds4_context_memory m = {0};
    if (!ctx || ctx > HY4_CONTEXT) return m;
    m.prefill_cap = hy4_prefill_cap(ctx, requested);
    m.raw_cap = hy4_raw_ring_capacity(ctx, m.prefill_cap);
    m.comp_cap = ctx / 4;
    const uint64_t cap = m.prefill_cap;
    m.raw_bytes = (uint64_t)30 * m.raw_cap * HY4_KV * sizeof(uint16_t);
    m.compressed_bytes = (uint64_t)12 * ctx * HY4_KV * sizeof(uint16_t);
    if (ctx > 2048) {
        m.compressed_bytes += (uint64_t)12 * (ctx / 4) * 128 * sizeof(uint16_t);
        m.compressed_bytes += (uint64_t)12 * hy4_pending_ring_capacity(ctx, m.prefill_cap) * 256 * sizeof(float);
    }
    m.scratch_bytes += hy4_index_score_bytes(ctx, m.prefill_cap);
#define HY4_PRICE(name, columns, type) m.scratch_bytes += cap * (columns) * sizeof(type);
    HY4_SCRATCH_ROWS(HY4_PRICE)
#undef HY4_PRICE
    m.scratch_bytes += (cap * HY4_ENGRAM_LAYERS * HY4_LATENT + HY4_VOCAB) * sizeof(float) + HY4_EXPERTS * sizeof(int32_t);
    m.scratch_bytes += hy4_attention_partial_bytes(ctx, hy4_use_decode_attention());
    m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
    return m;
}

static void hy4_pipe_free(hy4_pipe *p) {
    if (!p) return;
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) ds4_gpu_tensor_free(p->engram_layer[i]);
#define HY4_FREE(name, columns, type) ds4_gpu_tensor_free(p->name);
    HY4_PIPE_ROWS(HY4_FREE)
#undef HY4_FREE
    ds4_gpu_tensor_free(p->saved_cache);
    free(p);
}

static void hy4_graph_free(ds4_hy4_graph *g) {
    if (!g) return;
    hy4_draft_graph *d = g->draft;
    if (d) {
        for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) ds4_gpu_tensor_free(d->indices[i]);
        ds4_gpu_tensor_free(d->context_embed);
        ds4_gpu_tensor_free(d->context_hidden);
        ds4_gpu_tensor_free(d->context);
        ds4_gpu_tensor_free(d->states);
        ds4_gpu_tensor_free(d->hidden);
        ds4_gpu_tensor_free(d->embed);
        ds4_gpu_tensor_free(d->logits);
        ds4_gpu_tensor_free(d->top);
        free(d->target_logits);
        free(d);
    }
    for (unsigned i = 0; i < HY4_LAYERS; i++) {
        ds4_gpu_tensor_free(g->layer[i].kv);
        ds4_gpu_tensor_free(g->layer[i].pool);
        ds4_gpu_tensor_free(g->layer[i].pending);
    }
    ds4_gpu_tensor_free(g->scores);
    ds4_gpu_tensor_free(g->attention_partials);
    ds4_gpu_tensor_free(g->logits);
    ds4_gpu_tensor_free(g->expert_counts);
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) ds4_gpu_tensor_free(g->engram_layer[i]);
#define HY4_FREE(name, columns, type) ds4_gpu_tensor_free(g->name);
    HY4_SCRATCH_ROWS(HY4_FREE)
#undef HY4_FREE
    free(g->engram_staging);
    hy4_pipe_free(g->pipe);
    free(g);
}

static bool hy4_draft_alloc(ds4_hy4_graph *g) {
    const uint64_t row = HY4_DIM * sizeof(float);
    const uint32_t rows = g->cap < HY4_DFLY_ROWS ? g->cap : HY4_DFLY_ROWS;
    hy4_draft_graph *d = g->draft = xcalloc(1, sizeof(*d));
    d->hidden = ds4_gpu_tensor_alloc(rows * row);
    d->states = ds4_gpu_tensor_alloc(rows * row);
    d->embed = ds4_gpu_tensor_alloc(rows * row);
    d->logits = ds4_gpu_tensor_alloc((uint64_t)rows * HY4_VOCAB * sizeof(float));
    d->top = ds4_gpu_tensor_alloc(sizeof(int32_t));
    d->context = ds4_gpu_tensor_alloc(2 * row);
    if (d->context) {
        d->context_embed = ds4_gpu_tensor_view(d->context, 0, row);
        d->context_hidden = ds4_gpu_tensor_view(d->context, row, row);
    }
    if (!d->hidden || !d->states || !d->embed || !d->logits || !d->top ||
        !d->context_embed || !d->context_hidden) return false;
    d->target_logits = xmalloc((size_t)rows * HY4_VOCAB * sizeof(float));
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) {
        d->indices[i] = ds4_gpu_tensor_alloc((uint64_t)rows * HY4_HIST_GROUPS * sizeof(int32_t));
        if (!d->indices[i]) return false;
    }
    return true;
}

static ds4_hy4_graph *hy4_graph_alloc(uint32_t ctx, uint32_t requested, bool draft) {
    if (!ctx || ctx > HY4_CONTEXT) return NULL;
    const ds4_context_memory plan = hy4_context_memory(ctx, requested);
    ds4_hy4_graph *g = xcalloc(1, sizeof(*g));
    g->ctx = ctx;
    g->cap = plan.prefill_cap;
    g->ring = plan.raw_cap;
    g->pending_ring = hy4_pending_ring_capacity(ctx, g->cap);
    for (unsigned i = 0; i < HY4_LAYERS; i++) {
        hy4_cache *c = &g->layer[i];
        const bool sparse = hy4_sparse(i);
        c->kv = ds4_gpu_tensor_alloc((uint64_t)(sparse ? ctx : g->ring) * HY4_KV * sizeof(uint16_t));
        if (!c->kv) goto fail;
        if (sparse && ctx > 2048) {
            c->pool = ds4_gpu_tensor_alloc((uint64_t)(ctx / 4) * 128 * sizeof(uint16_t));
            c->pending = ds4_gpu_tensor_alloc((uint64_t)g->pending_ring * 256 * sizeof(float));
            if (!c->pool || !c->pending) goto fail;
        }
    }
    const uint64_t score_bytes = hy4_index_score_bytes(ctx, g->cap);
    if (score_bytes) {
        g->scores = ds4_gpu_tensor_alloc(score_bytes);
        if (!g->scores) goto fail;
    }
    g->decode_attention = hy4_use_decode_attention();
    const uint64_t attention_bytes = hy4_attention_partial_bytes(ctx, g->decode_attention);
    if (attention_bytes) {
        g->attention_partials = ds4_gpu_tensor_alloc(attention_bytes);
        if (!g->attention_partials) goto fail;
    }
    g->logits = ds4_gpu_tensor_alloc((uint64_t)HY4_VOCAB * sizeof(float));
    g->expert_counts = ds4_gpu_tensor_alloc(HY4_EXPERTS * sizeof(int32_t));
    if (!g->logits || !g->expert_counts) goto fail;
#define HY4_ALLOC(name, columns, type) \
    g->name = ds4_gpu_tensor_alloc((uint64_t)g->cap * (columns) * sizeof(type)); \
    if (!g->name) goto fail;
    HY4_SCRATCH_ROWS(HY4_ALLOC)
#undef HY4_ALLOC
    const uint64_t table_bytes = (uint64_t)g->cap * HY4_LATENT * sizeof(float);
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) {
        g->engram_layer[i] = ds4_gpu_tensor_view(g->engram, i * table_bytes, table_bytes);
        if (!g->engram_layer[i]) goto fail;
    }
    g->engram_staging = xmalloc(ds4_gpu_tensor_bytes(g->engram));
    if (draft && !hy4_draft_alloc(g)) goto fail;
    return g;
fail:
    hy4_graph_free(g);
    return NULL;
}

#undef HY4_SCRATCH_ROWS

#define HY4_T(t) { (t), 0, ds4_gpu_tensor_bytes(t) }
#define HY4_W(w) { NULL, (w)->abs_offset, (w)->bytes }
#define HY4_OP(name, a, x, y, z, threads, ...) \
    ds4_gpu_hy4_dispatch("kernel_hy4_" name, &(a), m->map, m->size, \
                         (const ds4_hy4_binding[]){__VA_ARGS__}, \
                         sizeof((const ds4_hy4_binding[]){__VA_ARGS__}) / sizeof(ds4_hy4_binding), \
                         (x), (y), (z), (threads))

static bool hy4_verify_enabled(uint32_t n, const char *name) {
    if (n < 2 || n > 8) return false;
    const char *enabled = getenv(name);
    return !enabled || strcmp(enabled, "0") != 0;
}

static bool hy4_mm(const ds4_model *m, ds4_gpu_tensor *out, const ds4_tensor *w,
                   const ds4_gpu_tensor *in, uint32_t n) {
    if (n == 1 && w->type == DS4_TENSOR_Q6_K && w->dim[1] >= 3072 &&
        w->dim[1] % 16 == 0 && ds4_gpu_hy4_use_wide_q6()) {
        const ds4_hy4_args a = {.width = w->dim[0]};
        const bool wide = w->dim[1] >= 65536;
        return ds4_gpu_hy4_dispatch(wide ? "kernel_hy4_q6_r8" : "kernel_hy4_q6_r4", &a,
                                    m->map, m->size, (const ds4_hy4_binding[]){HY4_T(in), HY4_W(w), HY4_T(out)},
                                    3, w->dim[1] / (wide ? 16 : 8), 1, 1, 64);
    }
    if (n == 1 && w->type == DS4_TENSOR_F32 && w->dim[1] >= 128 &&
        getenv("DS4_HY4_TILED_F32") == NULL) {
        const uint32_t rows = w->dim[1];
        return ds4_gpu_qwen4_multi_gemv_tensor(in, 1, w->dim[0], 1, &out,
                                              m->map, m->size, &w->abs_offset, &w->type, &rows);
    }
    if ((w->type == DS4_TENSOR_F32 || w->type == DS4_TENSOR_F16) && w->dim[0] % 4 == 0 &&
        hy4_verify_enabled(n, "DS4_HY4_VERIFY_F32") && getenv("DS4_HY4_TILED_F32") == NULL) {
        const ds4_hy4_args a = {.rows = n, .width = w->dim[0], .groups = w->dim[1], .type = w->type,
                                .row_bytes = w->bytes / w->dim[1]};
        const bool narrow = a.groups < 64;
        return ds4_gpu_hy4_dispatch_rows("kernel_hy4_float_mv_rows", &a, m->map, m->size,
                       (const ds4_hy4_binding[]){HY4_T(in), HY4_W(w), HY4_T(out)}, 3,
                       narrow ? a.groups : (a.groups + 3) / 4, 1, narrow ? 256 : 128);
    }
    if (w->type == DS4_TENSOR_Q8_0)
        return ds4_gpu_qwen4_matmul_q8_0_tensor(out, m->map, m->size, w->abs_offset,
                                                 w->dim[0], w->dim[1], in, n);
    if (w->type == DS4_TENSOR_F32 || w->type == DS4_TENSOR_F16)
        return ds4_gpu_qwen4_dense_mm_tensor(out, in, m->map, m->size, w->abs_offset,
                                             w->type, n, w->dim[0], w->dim[1]);
    return ds4_gpu_matmul_quant_tensor(out, m->map, m->size, w->abs_offset,
                                       w->type, w->dim[0], w->dim[1], in, n);
}

static bool hy4_project(const ds4_model *m, const hy4_ane_op *ane, hy4_ane_projection id,
                        ds4_gpu_tensor *out, const ds4_tensor *w, const ds4_gpu_tensor *in, uint32_t n) {
    return hy4_ane_has(ane, id) ? hy4_ane_join(ane, id, out, n, w->dim[1]) : hy4_mm(m, out, w, in, n);
}

/* Consume the input now, while its scratch still belongs to this chunk.
 * For an ANE projection the output stays on the surface until the join. */
static bool hy4_project_deferred(const ds4_model *m, const hy4_ane_op *ane, hy4_ane_projection id,
                                  ds4_gpu_tensor *out, const ds4_tensor *w, const ds4_gpu_tensor *in, uint32_t n) {
    return hy4_ane_has(ane, id) ? hy4_ane_submit(ane, in, n, &id, 1) : hy4_mm(m, out, w, in, n);
}

/* Prefill MLA head projections. Other weight formats retain the row dot. */
static bool hy4_head_mm(const ds4_model *m, ds4_gpu_tensor *out, const ds4_tensor *w,
                        const ds4_gpu_tensor *in, uint32_t heads, uint32_t n) {
    const uint32_t out_dim = w->dim[1];
    const ds4_hy4_args a = {.rows = n, .width = w->dim[0], .heads = heads, .type = w->type,
                           .row_bytes = w->bytes / (heads * out_dim)};
    const bool head_shape =
        (a.width == 192 && out_dim == 512 && a.type == DS4_TENSOR_Q8_0) ||
        (a.width == 512 && out_dim == 256 && (a.type == DS4_TENSOR_Q8_0 || a.type == DS4_TENSOR_Q6_K));
    const char *head_mv = getenv("DS4_HY4_DECODE_HEAD_MV");
    if (n == 1 && head_shape && (!head_mv || strcmp(head_mv, "0") != 0)) {
        return HY4_OP("head_mv", a, out_dim / 16, heads, 1, 128, HY4_T(in), HY4_W(w), HY4_T(out));
    }
    if (n > 1) {
        const char *row_mm = getenv("DS4_HY4_ROW_HEAD_MM");
        if (!row_mm || strcmp(row_mm, "1") != 0) {
            if (head_shape && hy4_verify_enabled(n, "DS4_HY4_VERIFY_HEAD"))
                return ds4_gpu_hy4_dispatch_rows("kernel_hy4_head_mv_rows", &a, m->map, m->size,
                             (const ds4_hy4_binding[]){HY4_T(in), HY4_W(w), HY4_T(out)},
                             3, out_dim / 16, heads, 128);
            if (w->type == DS4_TENSOR_Q8_0)
                return HY4_OP("head_mm_batch_q8_0", a, out_dim / 32, heads, (n + 31) / 32, 128,
                              HY4_T(in), HY4_W(w), HY4_T(out));
            if (w->type == DS4_TENSOR_Q6_K)
                return HY4_OP("head_mm_batch_q6_k", a, out_dim / 32, heads, (n + 31) / 32, 128,
                              HY4_T(in), HY4_W(w), HY4_T(out));
        }
    }
    return HY4_OP("head_mm", a, out_dim / 4, heads, n, 128, HY4_T(in), HY4_W(w), HY4_T(out));
}

static bool hy4_norm(const ds4_model *m, ds4_gpu_tensor *out, const ds4_tensor *w,
                     const ds4_gpu_tensor *in, uint32_t n) {
    return ds4_gpu_rms_norm_weight_rows_tensor(out, in, m->map, m->size, w->abs_offset,
                                                w->dim[0], n, 1e-5f);
}

static bool hy4_hc(ds4_hy4_graph *g, const ds4_model *m, const hy4_hc_weights *h,
                   const ds4_gpu_tensor *streams, uint32_t n) {
    const ds4_hy4_args a = {.rows = n, .width = h->fn->dim[1], .groups = 16};
    const bool verify = hy4_verify_enabled(n, "DS4_HY4_VERIFY_F32");
    if ((n == 1 || verify) && h->fn->type == DS4_TENSOR_F32 && getenv("DS4_HY4_UNFUSED_IHC") == NULL) {
        const bool partial = verify ?
            ds4_gpu_hy4_dispatch_rows("kernel_hy4_hc_partial_rows", &a, m->map, m->size,
                       (const ds4_hy4_binding[]){HY4_T(streams), HY4_W(h->fn), HY4_T(g->flat_norm)},
                       3, a.groups, 1, a.width * 32) :
            HY4_OP("hc_partial", a, a.groups, n, 1, a.width * 32,
                   HY4_T(streams), HY4_W(h->fn), HY4_T(g->flat_norm));
        return partial && HY4_OP("hc_finish", a, HY4_DIM / 256, n, 1, 256,
                      HY4_T(streams), HY4_T(g->flat_norm), HY4_W(h->scale), HY4_W(h->base),
                      HY4_T(g->norm), HY4_T(g->post));
    }
    return ds4_gpu_rms_norm_plain_rows_tensor(g->flat_norm, streams, 4 * HY4_DIM, n, 1e-5f) &&
           hy4_mm(m, g->mix, h->fn, g->flat_norm, n) &&
           HY4_OP("hc_mix", a, HY4_DIM / 256, n, 1, 256, HY4_T(streams), HY4_T(g->mix),
                  HY4_W(h->scale), HY4_W(h->base), HY4_T(g->norm), HY4_T(g->post));
}

static bool hy4_hc_add(ds4_hy4_graph *g, const ds4_model *m, uint32_t n) {
    const ds4_hy4_args a = {.rows = n};
    return HY4_OP("hc_add", a, 4 * HY4_DIM / 256, n, 1, 256,
                  HY4_T(g->streams), HY4_T(g->branch), HY4_T(g->post));
}

static float hy4_fp8(uint8_t u) {
    const unsigned exponent = (u >> 3) & 15, mantissa = u & 7;
    const float x = exponent ? ldexpf((float)(8 + mantissa), (int)exponent - 10)
                             : ldexpf((float)mantissa, -9);
    return u & 128 ? -x : x;
}

typedef struct {
    const ds4_hy4_model *model;
    const int *history;
    const float *norm[HY4_ENGRAM_LAYERS];
    float fp8[256];
    float *out;
    uint32_t pos, stride, rows;
    atomic_bool failed;
} hy4_ngram_job;

static uint32_t hy4_mapped_token(const ds4_hy4_model *h, const int *history, uint32_t pos) {
    const int id = history[pos];
    if (id < 0 || id >= HY4_VOCAB || h->token_map[id] == UINT32_MAX) return h->mapped_pad;
    return h->token_map[id];
}

static bool hy4_read_row(const ds4_hy4_model *h, uint64_t index, uint8_t *raw) {
    const uint64_t offset = h->table_offset + index * h->row_bytes;
    size_t done = 0;
    while (done < h->row_bytes) {
        const ssize_t n = pread(h->fd, raw + done, h->row_bytes - done, (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

static void hy4_ngram_rows(void *ctx, uint64_t first, uint64_t end) {
    hy4_ngram_job *job = ctx;
    const ds4_hy4_model *h = job->model;
    for (uint64_t i = first; i < end; i++) {
        const uint32_t layer = i / (job->rows * HY4_ENGRAM_HEADS);
        const uint32_t row = (i / HY4_ENGRAM_HEADS) % job->rows;
        const uint32_t pos = job->pos + row;
        const uint32_t head = i % HY4_ENGRAM_HEADS;
        const uint32_t col = layer * HY4_ENGRAM_HEADS + head;
        float *out = job->out + (layer * job->stride + row) * HY4_LATENT + head * HY4_ENGRAM_DIM;
        if (h->token_map[job->history[pos]] == UINT32_MAX) {
            memset(out, 0, HY4_ENGRAM_DIM * sizeof(float));
            continue;
        }
        const uint64_t *mult = h->multiplier + layer * 3;
        uint64_t hash = (uint64_t)hy4_mapped_token(h, job->history, pos) * mult[0];
        hash ^= (uint64_t)(pos >= 1 ? hy4_mapped_token(h, job->history, pos - 1) : h->mapped_pad) * mult[1];
        if (head >= 8)
            hash ^= (uint64_t)(pos >= 2 ? hy4_mapped_token(h, job->history, pos - 2) : h->mapped_pad) * mult[2];

        uint8_t raw[HY4_ENGRAM_DIM];
        if (!hy4_read_row(h, h->offsets[col] + hash % h->primes[col], raw)) {
            atomic_store(&job->failed, true);
            return;
        }
        const float *weight = job->norm[layer] + head * HY4_ENGRAM_DIM;
        float norm = 0;
        for (uint32_t d = 0; d < HY4_ENGRAM_DIM; d++) {
            float value;
            if (h->table_type == DS4_TENSOR_F8_E4M3) {
                if ((raw[d] & 127) == 127) {
                    atomic_store(&job->failed, true);
                    return;
                }
                value = job->fp8[raw[d]];
            } else {
                const uint8_t *b = raw + (d / 32) * 18;
                const uint32_t segment = d % 32;
                const uint8_t q = b[2 + segment % 16];
                const uint16_t scale = (uint16_t)b[0] | (uint16_t)b[1] << 8;
                value = f16_to_f32(scale) * ((segment < 16 ? q & 15 : q >> 4) - 8);
            }
            out[d] = value;
            norm += value * value;
        }
        const float inv = 1.0f / sqrtf(norm / HY4_ENGRAM_DIM + 1.1920929e-7f);
        for (uint32_t d = 0; d < HY4_ENGRAM_DIM; d++) out[d] *= inv * weight[d];
    }
}

static bool hy4_engram_stage(ds4_hy4_graph *g, const ds4_model *m, const ds4_hy4_model *h,
                             const int *history, uint32_t pos, uint32_t n) {
    hy4_ngram_job job = {.model = h, .history = history, .pos = pos, .stride = g->cap, .rows = n,
                         .out = g->engram_staging};
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) {
        const ds4_tensor *norm = h->layer[i * 10 + 1].engram_norm;
        job.norm[i] = (const float *)(m->map + norm->abs_offset);
    }
    if (h->table_type == DS4_TENSOR_F8_E4M3)
        for (unsigned i = 0; i < 256; i++) job.fp8[i] = hy4_fp8((uint8_t)i);
    atomic_init(&job.failed, false);
    ds4_parallel_for_min_rows((uint64_t)n * HY4_ENGRAM_LAYERS * HY4_ENGRAM_HEADS,
                              hy4_ngram_rows, &job, HY4_ENGRAM_HEADS);
    if (atomic_load(&job.failed)) return false;
    const uint64_t stride = (uint64_t)g->cap * HY4_LATENT;
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++)
        if (!ds4_gpu_tensor_write(g->engram_layer[i], 0, g->engram_staging + i * stride,
                                  (uint64_t)n * HY4_LATENT * sizeof(float))) return false;

    /* Forward submits GPU commands after staging. engram_valid is a shared
     * tensor sized for g->cap, and the caller has already bounded n. */
    int32_t *valid = ds4_gpu_tensor_contents(g->engram_valid);
    if (!valid) return false;
    for (uint32_t i = 0; i < n; i++) valid[i] = h->token_map[history[pos+i]] != UINT32_MAX;
    return true;
}

static bool hy4_engram_apply(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                             uint32_t layer, uint32_t n) {
    const ds4_hy4_args a = {.rows = n};
    return hy4_mm(m, g->gate, l->engram_kv, g->engram_layer[layer / 10], n) &&
           HY4_OP("engram", a, 4, n, 1, 32, HY4_T(g->streams), HY4_T(g->gate),
                  HY4_W(l->engram_bias), HY4_W(l->engram_gate), HY4_W(l->engram_gamma),
                  HY4_W(l->engram_scale), HY4_T(g->engram_valid));
}

static bool hy4_index(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                      hy4_cache *c, uint32_t pos, uint32_t n, const hy4_ane_op *ane) {
    if (!c->pool) return true;
    ds4_hy4_args a = {.rows = n, .pos = pos, .capacity = g->pending_ring, .theta = 1e7f};
    if (!hy4_project(m, ane, HY4_ANE_INDEX_K, g->index_k, l->index_k, g->norm, n) ||
        !hy4_norm(m, g->index_k, l->index_norm, g->index_k, n) ||
        !hy4_mm(m, g->pool_v, l->pool_v, g->index_k, n) ||
        !hy4_mm(m, g->pool_gate, l->pool_gate, g->index_k, n) ||
        !HY4_OP("pool_stage", a, 1, n, 1, 128, HY4_T(g->pool_v), HY4_T(g->pool_gate), HY4_T(c->pending)))
        return false;
    const uint32_t complete = (pos + n) / 4 - pos / 4;
    if (complete && !HY4_OP("pool", a, complete, 1, 1, 32,
                             HY4_T(c->pending), HY4_W(l->ape), HY4_W(l->pool_norm), HY4_T(c->pool))) return false;
    if (pos + n <= 2048) return true;

    a.groups = (pos + n - 1) / 4;
    a.heads = 16;
    a.width = 128;
    return hy4_project(m, ane, HY4_ANE_INDEX_Q, g->index_q, l->index_q, g->qa, n) &&
           HY4_OP("rope", a, 16, n, 1, 32, HY4_T(g->index_q)) &&
           hy4_project(m, ane, HY4_ANE_INDEX_W, g->index_w, l->index_w, g->norm, n) &&
           HY4_OP("scores", a, a.groups, n, 1, 32, HY4_T(c->pool), HY4_T(g->index_q),
                  HY4_T(g->index_w), HY4_T(g->scores)) &&
           ds4_gpu_indexer_topk_tensor(g->selected, g->scores, a.groups, n, HY4_HIST_GROUPS);
}

static bool hy4_attention_front(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                                uint32_t layer, uint32_t pos, uint32_t n, const hy4_ane_op *ane) {
    const bool pool = g->layer[layer].pool != NULL;
    const hy4_ane_projection ids[] = {HY4_ANE_QA, HY4_ANE_KV, HY4_ANE_GATE, HY4_ANE_INDEX_K, HY4_ANE_INDEX_W};
    return (!l->engram_kv || hy4_engram_apply(g, m, l, layer, n)) &&
           hy4_hc(g, m, &l->attn_hc, g->streams, n) &&
           hy4_norm(m, g->norm, l->attn_norm, g->norm, n) &&
           hy4_ane_submit(ane, g->norm, n, ids, !pool ? 3 : pos + n <= 2048 ? 4 : 5);
}

static bool hy4_attention_queries(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                                  uint32_t pos, uint32_t n, const hy4_ane_op *ane) {
    const hy4_ane_projection ids[] = {HY4_ANE_QB, HY4_ANE_INDEX_Q};
    return hy4_project(m, ane, HY4_ANE_QA, g->qa, l->qa, g->norm, n) &&
           hy4_norm(m, g->qa, l->qa_norm, g->qa, n) &&
           hy4_ane_submit(ane, g->qa, n, ids, pos + n > 2048 ? 2 : 1);
}

static bool hy4_attention(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                          uint32_t layer, uint32_t pos, uint32_t n, const hy4_ane_op *ane) {
    const bool sparse = hy4_sparse(layer);
    const uint32_t heads = sparse ? 32 : 64;
    hy4_cache *c = &g->layer[layer];
    ds4_hy4_args a = {.rows = n, .pos = pos, .heads = heads, .width = 256,
                       .capacity = sparse ? g->ctx : g->ring, .theta = sparse ? 1e7f : 1e4f};
    if (!hy4_project(m, ane, HY4_ANE_QB, g->q, l->qb, g->qa, n) ||
        !hy4_project(m, ane, HY4_ANE_KV, g->kv, l->kv, g->norm, n) ||
        !HY4_OP("rope", a, heads, n, 1, 32, HY4_T(g->q)) ||
        !HY4_OP("store", a, n, 1, 1, 32, HY4_T(g->kv), HY4_W(l->kv_norm), HY4_T(c->kv)) ||
        (sparse && !hy4_index(g, m, l, c, pos, n, ane))) return false;
    a.width = 192;
    if (!hy4_head_mm(m, g->absorbed, l->kb, g->q, heads, n))
        return false;
    a.type = sparse;
    const bool tiled_decode = n == 1 && pos >= 127 && g->decode_attention;
    if (tiled_decode || (sparse && n == 1 && pos >= 511)) {
        const uint32_t count = sparse ? (pos < 2048 ? pos + 1 : 2045 + pos % 4) :
                                        (pos < HY4_WINDOW ? pos + 1 : HY4_WINDOW);
        ds4_hy4_args split = a;
        split.groups = (count + 31) / 32;
        const char *partial = tiled_decode ? "kernel_hy4_attention_decode_partial" :
                                             "kernel_hy4_attention_partial";
        if (!ds4_gpu_hy4_dispatch(partial, &split, m->map, m->size,
                   (const ds4_hy4_binding[]){HY4_T(g->absorbed), HY4_T(g->q), HY4_T(c->kv),
                       HY4_T(g->selected), HY4_W(l->sink), HY4_T(g->attention_partials)},
                   6, split.groups, heads / 4, 1, 128) ||
            !HY4_OP("attention_merge", split, heads, 1, 1, 128,
                    HY4_T(g->attention_partials), HY4_T(g->attended))) return false;
    } else if (!HY4_OP("attention", a, heads, n, 1, 128, HY4_T(g->absorbed), HY4_T(g->q), HY4_T(c->kv),
                       HY4_T(g->selected), HY4_W(l->sink), HY4_T(g->attended))) return false;
    if (!hy4_head_mm(m, g->q, l->vb, g->attended, heads, n))
        return false;
    a.width = heads * 256;
    return hy4_project(m, ane, HY4_ANE_GATE, g->gate, l->attn_gate, g->norm, n) &&
           HY4_OP("gate", a, (n * a.width + 255) / 256, 1, 1, 256, HY4_T(g->q), HY4_T(g->gate)) &&
           hy4_project_deferred(m, ane, HY4_ANE_ATTN_OUT, g->branch, l->attn_out, g->q, n);
}

static bool hy4_ffn(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                    uint32_t n, const hy4_ane_op *ane) {
    const hy4_ane_projection ids[] = {HY4_ANE_LATENT_IN, HY4_ANE_SHARED};
    if ((hy4_ane_has(ane, HY4_ANE_ATTN_OUT) && !hy4_ane_join(ane, HY4_ANE_ATTN_OUT, g->branch, n, HY4_DIM)) ||
        !hy4_norm(m, g->branch, l->attn_post, g->branch, n) || !hy4_hc_add(g, m, n) ||
        !hy4_hc(g, m, &l->ffn_hc, g->streams, n) || !hy4_norm(m, g->norm, l->ffn_norm, g->norm, n) ||
        !hy4_ane_submit(ane, g->norm, n, ids, 2)) return false;

    const hy4_ffn_weights *f = &l->ffn;
    if (!hy4_ane_has(ane, HY4_ANE_SHARED) &&
        (!hy4_mm(m, g->gate, f->gate, g->norm, n) || !hy4_mm(m, g->ff_up, f->up, g->norm, n) ||
         !ds4_gpu_swiglu_tensor(g->ff_mid, g->gate, g->ff_up, f->gate->dim[1] * n, 0, 1) ||
         !hy4_mm(m, g->shared, f->down, g->ff_mid, n))) return false;

    if (!l->router) return true;
    const hy4_ffn_weights *e = &l->experts;
    const char *mid_r4 = getenv("DS4_HY4_DECODE_EXPERT_MID_R4");
    const ds4_hy4_args a = {.rows = n, .type = e->gate->type,
                             .row_bytes = e->gate->bytes / (HY4_EXPERTS * HY4_LATENT)};
    if (!hy4_mm(m, g->router, l->router, g->norm, n) ||
        !HY4_OP("router", a, n, 1, 1, 32, HY4_T(g->router), HY4_W(l->router_bias),
                 HY4_T(g->experts), HY4_T(g->expert_probs)) ||
        !hy4_project(m, ane, HY4_ANE_LATENT_IN, g->latent, l->latent_in, g->norm, n)) return false;
    const bool scalar = getenv("DS4_HY4_SCALAR_EXPERTS") != NULL;
    const bool tiled = n >= 32 && !scalar;
    const bool codebook = !scalar && getenv("DS4_HY4_GENERIC_DECODE") == NULL;
    const bool down_iq2 = e->down->type == DS4_TENSOR_IQ2_XXS && codebook &&
                          getenv("DS4_HY4_GENERIC_EXPERT_DOWN") == NULL;
    const char *down_reduce = getenv("DS4_HY4_DECODE_EXPERT_DOWN_REDUCE");
    const bool fused_down = down_iq2 && n == 1 && (!down_reduce || strcmp(down_reduce, "0") != 0);
    const ds4_hy4_args down = {.rows = n, .row_bytes = e->down->bytes / (HY4_EXPERTS * HY4_LATENT)};
    const bool experts_ok = tiled ?
        ds4_gpu_hy4_expert_prefill(g->expert_mid, g->expert_down, g->latent, g->experts,
                                    g->expert_lists, g->expert_counts, m->map, m->size,
                                    e->gate->abs_offset, e->up->abs_offset, e->down->abs_offset,
                                    e->gate->type, e->down->type, n) :
        (n == 1 && e->gate->type == DS4_TENSOR_IQ2_XXS && codebook &&
             (!mid_r4 || strcmp(mid_r4, "0") != 0) ?
            HY4_OP("expert_mid_iq2_xxs_r4", a, HY4_LATENT / 16, HY4_ACTIVE, 1, 128,
                     HY4_T(g->latent), HY4_T(g->experts), HY4_W(e->gate), HY4_W(e->up), HY4_T(g->expert_mid)) :
         e->gate->type == DS4_TENSOR_IQ2_XXS && codebook ?
            ds4_gpu_hy4_expert_mid(g->expert_mid, g->latent, g->experts, m->map, m->size,
                                   e->gate->abs_offset, e->up->abs_offset, n) :
            HY4_OP("expert_mid", a, HY4_LATENT / 8, HY4_ACTIVE, n, 256,
                     HY4_T(g->latent), HY4_T(g->experts), HY4_W(e->gate), HY4_W(e->up), HY4_T(g->expert_mid))) &&
        (fused_down ?
            HY4_OP("expert_down_reduce_iq2_xxs", down, HY4_LATENT / 4, 1, 1, 256,
                   HY4_T(g->expert_mid), HY4_T(g->experts), HY4_W(e->down),
                   HY4_T(g->expert_probs), HY4_T(g->latent)) :
         down_iq2 ?
            HY4_OP("expert_down_iq2_xxs", down, HY4_LATENT / 8, HY4_ACTIVE, n, 128,
                   HY4_T(g->expert_mid), HY4_T(g->experts), HY4_W(e->down), HY4_T(g->expert_down)) :
            ds4_gpu_qwen4_moe_down_tensor(g->expert_down, g->expert_mid, g->experts,
                                     m->map, m->size, e->down->abs_offset, e->down->type,
                                     HY4_EXPERTS, n, HY4_ACTIVE, HY4_LATENT, HY4_LATENT, 0, UINT32_MAX));
    return experts_ok &&
           (fused_down || ds4_gpu_qwen4_moe_reduce_tensor(g->latent, g->expert_down, g->expert_probs,
                                           NULL, NULL, NULL, NULL, n, HY4_ACTIVE, HY4_ACTIVE, HY4_LATENT, 0)) &&
           hy4_project_deferred(m, ane, HY4_ANE_LATENT_OUT, g->branch, l->latent_out, g->latent, n);
}

static bool hy4_ffn_finish(ds4_hy4_graph *g, const ds4_model *m, const hy4_layer_weights *l,
                           uint32_t n, const hy4_ane_op *ane) {
    if (l->router &&
        ((hy4_ane_has(ane, HY4_ANE_SHARED) && !hy4_ane_join(ane, HY4_ANE_SHARED, g->shared, n, HY4_DIM)) ||
         (hy4_ane_has(ane, HY4_ANE_LATENT_OUT) && !hy4_ane_join(ane, HY4_ANE_LATENT_OUT, g->branch, n, HY4_DIM)) ||
         !ds4_gpu_add_tensor(g->branch, g->branch, g->shared, n * HY4_DIM))) return false;
    return hy4_norm(m, g->branch, l->ffn_post, l->router ? g->branch : g->shared, n) && hy4_hc_add(g, m, n);
}

static bool hy4_stage(ds4_hy4_graph *g, const ds4_model *m, const ds4_hy4_model *h,
                       const int *history, uint32_t pos, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        if (history[pos+i] < 0 || history[pos+i] >= HY4_VOCAB) return false;
    return hy4_engram_stage(g, m, h, history, pos, n) &&
           ds4_gpu_tensor_write(g->token_ids, 0, history + pos, (uint64_t)n * sizeof(int));
}

static bool hy4_embed(ds4_hy4_graph *g, const ds4_model *m, const ds4_hy4_model *h, uint32_t n) {
    const ds4_hy4_args a = {.rows = n};
    return ds4_gpu_embed_tokens_quant_tensor(g->norm, g->token_ids, m->map, m->size,
                                              h->embedding->abs_offset, h->embedding->type,
                                              HY4_VOCAB, n, HY4_DIM) &&
           HY4_OP("repeat", a, 4 * HY4_DIM / 256, n, 1, 256, HY4_T(g->norm), HY4_T(g->streams));
}

static bool hy4_draft_capture(ds4_hy4_graph *g, const ds4_hy4_model *h, uint32_t layer,
                              uint32_t end, uint32_t n, uint32_t output_rows, uint32_t *source) {
    if (!g->draft || *source >= HY4_DFLY_LAYERS || h->draft->target[*source] != layer) return true;
    const uint32_t i = (*source)++;
    const uint64_t stride = HY4_HIST_GROUPS * sizeof(int32_t);
    return !output_rows || end <= 2048 ||
           ds4_gpu_tensor_copy(g->draft->indices[i], 0, g->selected,
                               (n - output_rows) * stride, output_rows * stride);
}

static bool hy4_logits(ds4_hy4_graph *g, const ds4_model *m, const ds4_hy4_model *h,
                        uint32_t n, uint32_t output_rows, ds4_gpu_tensor *output) {
    const uint64_t stride = 4 * HY4_DIM * sizeof(float);
    ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->streams, (n - output_rows) * stride, output_rows * stride);
    bool ok = last && hy4_hc(g, m, &h->head, last, output_rows) &&
              hy4_norm(m, g->norm, h->norm, g->norm, output_rows);
    if (ok && g->draft)
        ok = ds4_gpu_tensor_copy(g->draft->hidden, 0, g->norm, 0, output_rows * HY4_DIM * sizeof(float));
    ok = ok && hy4_mm(m, output, h->output, g->norm, output_rows);
    ds4_gpu_tensor_free(last);
    return ok;
}

static bool hy4_forward_rows(ds4_hy4_graph *g, const ds4_engine *engine, const int *history,
                             uint32_t pos, uint32_t n, uint32_t output_rows, float *logits) {
    const ds4_model *m = &engine->model;
    const ds4_hy4_model *h = engine->hy4;
    if (!n || n > g->cap || pos > g->ctx || n > g->ctx - pos || output_rows > n ||
        (output_rows > 1 && (!g->draft || output_rows > HY4_DFLY_ROWS))) return false;
    assert(hy4_cache_can_resume(pos, g->raw_first, g->pending_first));
    if (g->draft) g->draft->pos = 0;
    if (!hy4_stage(g, m, h, history, pos, n) || !ds4_gpu_begin_commands()) return false;
    bool ok = hy4_embed(g, m, h, n);
    uint32_t source = 0;
    for (uint32_t i = 0; ok && i < HY4_LAYERS; i++) {
        const hy4_layer_weights *l = &h->layer[i];
        ok = hy4_attention_front(g, m, l, i, pos, n, NULL) &&
             hy4_attention_queries(g, m, l, pos, n, NULL) &&
             hy4_attention(g, m, l, i, pos, n, NULL) &&
             hy4_draft_capture(g, h, i, pos + n, n, output_rows, &source) &&
             hy4_ffn(g, m, l, n, NULL) && hy4_ffn_finish(g, m, l, n, NULL);
    }
    ds4_gpu_tensor *output = output_rows > 1 ? g->draft->logits : g->logits;
    if (ok && output_rows) ok = hy4_logits(g, m, h, n, output_rows, output);
    const bool finished = ds4_gpu_end_commands();
    ok = ok && finished &&
         (!output_rows || ds4_gpu_tensor_read(output, 0, logits, (uint64_t)output_rows * HY4_VOCAB * sizeof(float)));
    if (ok) hy4_cache_note_write(g, pos, pos + n);
    if (ok && output_rows && g->draft) {
        g->draft->pos = pos + n;
        g->draft->row = output_rows - 1;
    }
    return ok;
}

static bool hy4_forward(ds4_hy4_graph *g, const ds4_engine *engine, const int *history,
                        uint32_t pos, uint32_t n, float *logits) {
    return hy4_forward_rows(g, engine, history, pos, n, logits ? 1 : 0, logits);
}

static bool hy4_pipe_alloc(ds4_hy4_graph *g) {
    if (g->pipe) return true;
    hy4_pipe *p = calloc(1, sizeof(*p));
    if (!p) return false;
#define HY4_ALLOC(name, columns, type) \
    p->name = ds4_gpu_tensor_alloc((uint64_t)g->cap * (columns) * sizeof(type)); \
    if (!p->name) goto fail;
    HY4_PIPE_ROWS(HY4_ALLOC)
#undef HY4_ALLOC
    const uint64_t table_bytes = (uint64_t)g->cap * HY4_LATENT * sizeof(float);
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) {
        p->engram_layer[i] = ds4_gpu_tensor_view(p->engram, i * table_bytes, table_bytes);
        if (!p->engram_layer[i]) goto fail;
    }
    const uint64_t saved_kv = (uint64_t)(HY4_WINDOW - 1) * HY4_KV * sizeof(uint16_t);
    const uint64_t saved_pending = 3 * 256 * sizeof(float);
    uint64_t bytes = 0;
    for (unsigned i = 0; i < HY4_LAYERS; i++)
        bytes += hy4_sparse(i) ? (g->layer[i].pending ? saved_pending : 0) : saved_kv;
    p->saved_cache = ds4_gpu_tensor_alloc(bytes);
    if (!p->saved_cache) goto fail;
    for (unsigned i = 0; i < HY4_LAYERS; i++) {
        hy4_cache *c = &g->layer[i];
        (void)ds4_gpu_tensor_keep_resident(c->kv);
        if (c->pool) (void)ds4_gpu_tensor_keep_resident(c->pool);
        if (c->pending) (void)ds4_gpu_tensor_keep_resident(c->pending);
    }
    g->pipe = p;
    return true;
fail:
    hy4_pipe_free(p);
    return false;
}

/* The graph owns chunk A's live scratch on entry and exit. Only values
 * crossing phases are swapped, so both chunks reuse the large work buffers. */
static bool hy4_pipe_enter(ds4_hy4_graph *g, int set) {
    hy4_pipe *p = g->pipe;
    if (!ds4_gpu_ane_use_set(set)) return false;
    if (p->set == set) return true;
#define HY4_SWAP(name, columns, type) { ds4_gpu_tensor *t = g->name; g->name = p->name; p->name = t; }
    HY4_PIPE_ROWS(HY4_SWAP)
#undef HY4_SWAP
    for (unsigned i = 0; i < HY4_ENGRAM_LAYERS; i++) {
        ds4_gpu_tensor *t = g->engram_layer[i];
        g->engram_layer[i] = p->engram_layer[i];
        p->engram_layer[i] = t;
    }
    p->set = set;
    return true;
}
#undef HY4_PIPE_ROWS

static bool hy4_pipe_copy_ring(ds4_gpu_tensor *backup, uint64_t *offset, ds4_gpu_tensor *cache,
                               uint32_t start, uint32_t rows, uint32_t ring, uint64_t stride,
                               bool save) {
    while (rows) {
        const uint32_t slot = start % ring, count = rows < ring - slot ? rows : ring - slot;
        const uint64_t bytes = count * stride, cache_offset = slot * stride;
        const bool ok = save ? ds4_gpu_tensor_copy(backup, *offset, cache, cache_offset, bytes) :
                               ds4_gpu_tensor_copy(cache, cache_offset, backup, *offset, bytes);
        if (!ok) return false;
        *offset += bytes;
        start += count;
        rows -= count;
    }
    return true;
}

/* Replay rewrites sparse KV and completed index groups. Save any rows
 * overwritten by the pair that its replay would read from before pos. */
static bool hy4_pipe_cache(ds4_hy4_graph *g, uint32_t pos, uint32_t rows, bool save) {
    const uint32_t live = pos - hy4_window_start(pos);
    const uint32_t kv_rows = hy4_ane_ring_overlap(live, g->ring, rows);
    const uint32_t open = g->scores ? pos % 4 : 0;
    const uint32_t pending_rows = hy4_ane_ring_overlap(open, g->pending_ring, rows);
    if (!kv_rows && !pending_rows) return true;
    if (!ds4_gpu_begin_commands()) return false;
    uint64_t offset = 0;
    bool ok = true;
    for (unsigned i = 0; ok && i < HY4_LAYERS; i++) {
        hy4_cache *c = &g->layer[i];
        if (!hy4_sparse(i))
            ok = hy4_pipe_copy_ring(g->pipe->saved_cache, &offset, c->kv, pos - live, kv_rows,
                                    g->ring, HY4_KV * sizeof(uint16_t), save);
        else if (pending_rows)
            ok = hy4_pipe_copy_ring(g->pipe->saved_cache, &offset, c->pending, pos - open, pending_rows,
                                    g->pending_ring, 256 * sizeof(float), save);
    }
    return ds4_gpu_end_commands() && ok;
}

static bool hy4_forward_pair_once(ds4_hy4_graph *g, const ds4_engine *e, const int *history,
                                 uint32_t pos, uint32_t na, uint32_t nb, float *logits) {
    const ds4_model *m = &e->model;
    const ds4_hy4_model *h = e->hy4;
    const uint32_t b = pos + na;
    if (g->draft) g->draft->pos = 0;
    bool ok = hy4_stage(g, m, h, history, pos, na) &&
              hy4_pipe_enter(g, 1) && hy4_stage(g, m, h, history, b, nb);
    if (ok && ds4_gpu_begin_commands()) {
        ok = hy4_embed(g, m, h, nb) && hy4_pipe_enter(g, 0) && hy4_embed(g, m, h, na);
        uint32_t source = 0;
        for (uint32_t i = 0; ok && i < HY4_LAYERS; i++) {
            const hy4_layer_weights *l = &h->layer[i];
            const hy4_ane_op *ane = h->ane->layer[i];
            /* Like the Qwen pairs, A starts this layer while B still has
             * its previous layer's experts to run. A then writes and reads
             * this layer's KV before B touches it. */
            ok = hy4_pipe_enter(g, 0) && hy4_attention_front(g, m, l, i, pos, na, ane);
            if (ok && i)
                ok = hy4_pipe_enter(g, 1) && hy4_ffn(g, m, &h->layer[i-1], nb, h->ane->layer[i-1]);
            ok = ok && hy4_pipe_enter(g, 0) && hy4_attention_queries(g, m, l, pos, na, ane);
            if (ok && i)
                ok = hy4_pipe_enter(g, 1) && hy4_ffn_finish(g, m, &h->layer[i-1], nb, h->ane->layer[i-1]);
            ok = ok && hy4_pipe_enter(g, 1) && hy4_attention_front(g, m, l, i, b, nb, ane) &&
                 hy4_pipe_enter(g, 0) && hy4_attention(g, m, l, i, pos, na, ane) &&
                 hy4_pipe_enter(g, 1) && hy4_attention_queries(g, m, l, b, nb, ane) &&
                 hy4_pipe_enter(g, 0) && hy4_ffn(g, m, l, na, ane) &&
                 hy4_pipe_enter(g, 1) && hy4_attention(g, m, l, i, b, nb, ane) &&
                 hy4_draft_capture(g, h, i, b + nb, nb, logits ? 1 : 0, &source) &&
                 hy4_pipe_enter(g, 0) && hy4_ffn_finish(g, m, l, na, ane);
        }
        const uint32_t last = HY4_LAYERS - 1;
        ok = ok && hy4_pipe_enter(g, 1) && hy4_ffn(g, m, &h->layer[last], nb, h->ane->layer[last]) &&
             hy4_ffn_finish(g, m, &h->layer[last], nb, h->ane->layer[last]) &&
             (!logits || hy4_logits(g, m, h, nb, 1, g->logits));
        ok = ds4_gpu_end_commands() && ok;
    } else {
        ok = false;
    }
    return hy4_pipe_enter(g, 0) && ok;
}

static bool hy4_forward_pair_ane(ds4_hy4_graph *g, const ds4_engine *e, const int *history,
                                 uint32_t pos, uint32_t na, uint32_t nb, float *logits) {
    ds4_hy4_model *h = e->hy4;
    assert(hy4_cache_can_resume(pos, g->raw_first, g->pending_first));
    const bool saved = hy4_pipe_alloc(g) && hy4_pipe_cache(g, pos, na + nb, true);
    if (saved) {
        const bool ok = hy4_forward_pair_once(g, e, history, pos, na, nb, logits);
        if (ds4_gpu_ane_settle() && ok) {
            if (logits && !ds4_gpu_tensor_read(g->logits, 0, logits, HY4_VOCAB * sizeof(float))) return false;
            hy4_cache_note_write(g, pos, pos + na + nb);
            if (logits && g->draft) {
                g->draft->pos = pos + na + nb;
                g->draft->row = 0;
            }
            return true;
        }
    }
    if (!ds4_gpu_ane_failed())
        fprintf(stderr, "ds4: Hy4 ANE prefill failed; the GPU runs the prefill alone from now on\n");
    hy4_ane_close(h);
    const bool restored = !saved || hy4_pipe_cache(g, pos, na + nb, false);
    hy4_pipe_free(g->pipe);
    g->pipe = NULL;
    return restored && hy4_forward(g, e, history, pos, na, NULL) &&
           hy4_forward(g, e, history, pos + na, nb, logits);
}

static ds4_ane_guard g_hy4_ane_guard;

/* The pair under the same ANE speed check as the Qwen pairs.  Both ways of
 * running it wait for the GPU. */
static bool hy4_forward_pair(ds4_hy4_graph *g, const ds4_engine *e, const int *history,
                             uint32_t pos, uint32_t na, uint32_t nb, uint32_t full_rows, float *logits) {
    const bool guard = ds4_ane_guard_enabled();
    const bool gpu_alone = guard && ds4_ane_guard_begin(&g_hy4_ane_guard, na + nb, full_rows, now_sec());
    const bool ok = gpu_alone ?
        hy4_forward(g, e, history, pos, na, NULL) && hy4_forward(g, e, history, pos + na, nb, logits) :
        hy4_forward_pair_ane(g, e, history, pos, na, nb, logits);
    if (guard && ok && ds4_ane_guard_end(&g_hy4_ane_guard, now_sec())) {
        hy4_ane_close(e->hy4);
        hy4_pipe_free(g->pipe);
        g->pipe = NULL;
    }
    return ok;
}

static bool hy4_draft_embed(ds4_hy4_graph *g, const ds4_engine *e, ds4_gpu_tensor *out,
                            const int *ids, uint32_t n) {
    const ds4_tensor *w = e->hy4->embedding;
    return ds4_gpu_tensor_write(g->token_ids, 0, ids, (uint64_t)n * sizeof(*ids)) &&
           ds4_gpu_embed_tokens_quant_tensor(out, g->token_ids, e->model.map, e->model.size,
                                              w->abs_offset, w->type, HY4_VOCAB, n, HY4_DIM);
}

static bool hy4_draft_layer(ds4_hy4_graph *g, const ds4_engine *e,
                            uint32_t i, uint32_t pos, uint32_t n) {
    const ds4_model *m = &e->mtp_model;
    const hy4_dfly_weights *w = e->hy4->draft;
    const hy4_layer_weights *l = &w->layer[i];
    hy4_draft_graph *d = g->draft;
    ds4_gpu_tensor *cache = g->layer[w->target[i]].kv;
    ds4_hy4_args a = {.rows = n, .pos = pos, .heads = 32, .width = 256,
                       .capacity = g->ctx, .theta = 1e7f};
    /* The proposals write only future sparse KV rows. The target fills all
     * rows it commits before reading them. The selected history belongs to
     * the last committed target position and is reused by every draft row. */
    if (!hy4_norm(m, g->norm, l->attn_norm, d->states, n) ||
        !hy4_mm(m, g->qa, l->qa, g->norm, n) || !hy4_norm(m, g->qa, l->qa_norm, g->qa, n) ||
        !hy4_mm(m, g->q, l->qb, g->qa, n) || !hy4_mm(m, g->kv, l->kv, g->norm, n) ||
        !HY4_OP("rope", a, 32, n, 1, 32, HY4_T(g->q)) ||
        !HY4_OP("store", a, n, 1, 1, 32, HY4_T(g->kv), HY4_W(l->kv_norm), HY4_T(cache)))
        return false;
    a.width = 192;
    a.type = DS4_TENSOR_F16;
    a.row_bytes = 192 * sizeof(uint16_t);
    if (!HY4_OP("head_mm", a, 128, 32, n, 128, HY4_T(g->q), HY4_T(w->keys[i]), HY4_T(g->absorbed)))
        return false;
    a.type = 2;
    a.groups = d->row;
    if (!HY4_OP("attention", a, 32, n, 1, 128, HY4_T(g->absorbed), HY4_T(g->q), HY4_T(cache),
                 HY4_T(d->indices[i]), HY4_W(l->sink), HY4_T(g->attended))) return false;
    a.width = 512;
    a.type = l->vb->type;
    a.groups = 192 + 256;
    a.row_bytes = l->vb->bytes / l->vb->dim[1];
    ds4_tensor vb = *l->vb;
    vb.abs_offset += 192 * a.row_bytes;
    vb.bytes -= 192 * a.row_bytes;
    if (!HY4_OP("head_mm", a, 64, 32, n, 128, HY4_T(g->attended), HY4_W(&vb), HY4_T(g->q)))
        return false;
    a.width = 32 * 256;
    return hy4_mm(m, g->gate, l->attn_gate, g->norm, n) &&
           HY4_OP("gate", a, n * a.width / 256, 1, 1, 256, HY4_T(g->q), HY4_T(g->gate)) &&
           hy4_mm(m, g->branch, l->attn_out, g->q, n) &&
           hy4_norm(m, g->branch, l->attn_post, g->branch, n) &&
           ds4_gpu_add_tensor(d->states, d->states, g->branch, n * HY4_DIM) &&
           hy4_norm(m, g->norm, l->ffn_norm, d->states, n) &&
           hy4_mm(m, g->gate, l->ffn.gate, g->norm, n) &&
           hy4_mm(m, g->ff_up, l->ffn.up, g->norm, n) &&
           ds4_gpu_swiglu_tensor(g->ff_mid, g->gate, g->ff_up, n * HY4_DFLY_FF, 0, 1) &&
           hy4_mm(m, g->branch, l->ffn.down, g->ff_mid, n) &&
           ds4_gpu_add_tensor(d->states, d->states, g->branch, n * HY4_DIM);
}

static bool hy4_draft_propose(ds4_hy4_graph *g, const ds4_engine *e,
                              uint32_t pos, int *ids, uint32_t n) {
    const ds4_model *m = &e->mtp_model;
    const hy4_dfly_weights *w = e->hy4->draft;
    hy4_draft_graph *d = g->draft;
    const uint64_t stride = HY4_DIM * sizeof(float);
    const ds4_hy4_args a = {.rows = n};
    for (uint32_t i = 1; i < n; i++) ids[i] = (int)w->mask;
    ds4_gpu_tensor *hidden = ds4_gpu_tensor_view(d->hidden, d->row * stride, stride);
    if (!hidden || !ds4_gpu_begin_commands()) {
        ds4_gpu_tensor_free(hidden);
        return false;
    }
    bool ok = hy4_draft_embed(g, e, d->states, ids, n) &&
              hy4_norm(m, d->context_embed, w->enorm, d->states, 1) &&
              hy4_norm(m, d->context_hidden, w->hnorm, hidden, 1) &&
              hy4_mm(m, g->branch, w->fuse, d->context, 1) &&
              HY4_OP("draft_fusion", a, HY4_DIM / 256, 1, 1, 256,
                      HY4_T(d->states), HY4_T(g->branch), HY4_W(w->gate));
    for (uint32_t i = 0; ok && i < HY4_DFLY_LAYERS; i++) ok = hy4_draft_layer(g, e, i, pos, n);
    ok = ok && hy4_norm(m, d->embed, w->norm, d->states, n);
    const bool finished = ds4_gpu_end_commands();
    ds4_gpu_tensor_free(hidden);
    if (!ok || !finished) return false;

    // Hidden correction is autoregressive over the proposals.
    for (uint32_t i = 1; i < n; i++) {
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(d->embed, i * stride, stride);
        if (!row || !ds4_gpu_begin_commands()) {
            ds4_gpu_tensor_free(row);
            return false;
        }
        ok = hy4_draft_embed(g, e, g->branch, ids + i - 1, 1) &&
             hy4_norm(m, d->context_hidden, w->embed_norm, g->branch, 1) &&
             hy4_norm(m, d->context_embed, w->hidden_norm, row, 1) &&
             hy4_mm(m, g->gate, w->correction.gate, d->context, 1) &&
             hy4_mm(m, g->ff_up, w->correction.up, d->context, 1) &&
             ds4_gpu_swiglu_tensor(g->ff_mid, g->gate, g->ff_up, HY4_DIM, 0, 1) &&
             hy4_mm(m, g->branch, w->correction.down, g->ff_mid, 1) &&
             ds4_gpu_add_tensor(g->norm, row, g->branch, HY4_DIM) &&
             hy4_mm(&e->model, g->logits, e->hy4->output, g->norm, 1) &&
             ds4_gpu_qwen4_argmax_tensor(d->top, g->flat_norm, g->logits, HY4_VOCAB);
        const bool complete = ds4_gpu_end_commands();
        ds4_gpu_tensor_free(row);
        if (!ok || !complete || !ds4_gpu_tensor_read(d->top, 0, ids + i, sizeof(*ids)))
            return false;
        if (ids[i] < 0 || ids[i] >= HY4_VOCAB) return false;
    }
    return true;
}

#undef HY4_OP
#undef HY4_W
#undef HY4_T
