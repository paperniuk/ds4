/* DFlash2 draft weights for the Qwen trunk.
 * Included by ds4.c before the MTP sidecar attach.  DS4_QWEN_DFLASH names
 * the checkpoint directory (config.json + model.safetensors).  The BF16
 * projections become Q8_0 and the norms and convolution kernels F32, mapped
 * right after the MTP block inside its reservation so the Metal model views
 * cover them like any other weight. */
#ifndef DS4_QWEN4_DFLASH_LOAD_H
#define DS4_QWEN4_DFLASH_LOAD_H

#define QWEN4_DFL_LAYERS 5u
#define QWEN4_DFL_HD 128u
#define QWEN4_DFL_ROWS 8u
#define QWEN4_DFL_WIN 2048u
#define QWEN4_DFL_TOPK 16u
#define QWEN4_DFL_RANK 256u
#define QWEN4_DFL_MASK_TOKEN 248077
#define QWEN4_DFL_NTARGET 5u
#define QWEN4_DFL_EPS 1e-6f

typedef struct {
    uint32_t hidden, ff, q_heads, kv_heads, q_dim, kv_dim, qkv, dyn;
    uint32_t vocab, target_layers[QWEN4_DFL_NTARGET];
    float theta;
    bool causal;
} qwen4_dfl_shape;

typedef struct {
    ds4_tensor in_norm, post_norm;     /* F32 [E] */
    ds4_tensor attn_base, mlp_base;    /* F32 [2][2][E] */
    ds4_tensor attn_dyn, mlp_dyn;      /* Q8_0 E -> four coefficients per channel group */
    ds4_tensor qkv, kv;                /* Q8_0 fused q|k|v; kv: its k|v rows */
    ds4_tensor q_norm, k_norm;         /* F32 [128] */
    ds4_tensor o;                      /* Q8_0 query width -> E */
    ds4_tensor gate, up, down;         /* Q8_0 */
} qwen4_dfl_layer;

typedef struct {
    const ds4_model *model;
    qwen4_dfl_shape shape;
    uint64_t map_offset, map_bytes;
    qwen4_dfl_layer layer[QWEN4_DFL_LAYERS];
    ds4_tensor fc;                     /* Q8_0 5E -> E */
    ds4_tensor hidden_norm, norm;      /* F32 [E] */
    ds4_tensor sel;                    /* Q8_0 E -> 256 */
    ds4_tensor head;                   /* Q8_0 copy of the target head's first head_rows rows */
    uint32_t head_rows;                /* 0: the draft scores the full target head */
    const uint16_t *pred_cb, *succ_cb; /* BF16 [V][256], host-readable */
} qwen4_dfl_weights;

static qwen4_dfl_weights g_qwen4_dfl;

static const char *qwen4_dfl_json_ws(const char *p) {
    while (isspace((unsigned char)*p)) p++;
    return p;
}

static const char *qwen4_dfl_json_string_end(const char *p) {
    if (*p++ != '"') return NULL;
    while (*p && *p != '"') {
        if (*p++ == '\\' && *p) p++;
    }
    return *p ? p + 1 : NULL;
}

/* Skip a value so lookups stay inside the requested object. */
static const char *qwen4_dfl_json_end(const char *p, unsigned depth) {
    if (depth > 32u) return NULL;
    p = qwen4_dfl_json_ws(p);
    if (*p == '"') return qwen4_dfl_json_string_end(p);
    if (*p == '{' || *p == '[') {
        const bool object = *p == '{';
        const char close = object ? '}' : ']';
        p = qwen4_dfl_json_ws(p + 1);
        if (*p == close) return p + 1;
        for (;;) {
            if (object) {
                p = qwen4_dfl_json_string_end(p);
                if (!p || *(p = qwen4_dfl_json_ws(p)) != ':') return NULL;
                p++;
            }
            p = qwen4_dfl_json_end(p, depth + 1u);
            if (!p) return NULL;
            p = qwen4_dfl_json_ws(p);
            if (*p == close) return p + 1;
            if (*p != ',') return NULL;
            p = qwen4_dfl_json_ws(p + 1);
        }
    }
    const char *start = p;
    while (*p && !strchr(" \r\n\t,]}", *p)) p++;
    return p != start ? p : NULL;
}

static bool qwen4_dfl_json_eq(const char *p, const char *value) {
    const char *end = p ? qwen4_dfl_json_end(p, 0) : NULL;
    return end && (size_t)(end - p) == strlen(value) && !memcmp(p, value, (size_t)(end - p));
}

static const char *qwen4_dfl_json_field(const char *key_end) {
    if (!key_end) return NULL;
    const char *p = qwen4_dfl_json_ws(key_end);
    return *p == ':' ? qwen4_dfl_json_ws(p + 1) : NULL;
}

static const char *qwen4_dfl_json_find(const char *obj, const char *key) {
    if (!obj || *obj != '{') return NULL;
    const size_t n = strlen(key);
    const char *p = qwen4_dfl_json_ws(obj + 1);
    while (*p == '"') {
        const char *end = qwen4_dfl_json_string_end(p);
        const char *value = qwen4_dfl_json_field(end);
        if (!value) return NULL;
        if ((size_t)(end - p) == n + 2u && !memcmp(p + 1, key, n)) return value;
        end = qwen4_dfl_json_end(value, 0);
        if (!end || *(p = qwen4_dfl_json_ws(end)) != ',') return NULL;
        p = qwen4_dfl_json_ws(p + 1);
    }
    return NULL;
}

static bool qwen4_dfl_json_u64(const char *p, const char **end, uint64_t *value) {
    if (!p || !isdigit((unsigned char)*p)) return false;
    char *q;
    errno = 0;
    *value = strtoull(p, &q, 10);
    if (errno || (*q && !strchr(" \r\n\t,]}", *q))) return false;
    *end = q;
    return true;
}

static bool qwen4_dfl_json_dims(const char *p, uint64_t *dims, uint32_t max, uint32_t *ndim) {
    *ndim = 0;
    if (!p || *p != '[') return false;
    do {
        p = qwen4_dfl_json_ws(p + 1);
        if (*ndim == max || !qwen4_dfl_json_u64(p, &p, &dims[*ndim])) return false;
        (*ndim)++;
        p = qwen4_dfl_json_ws(p);
    } while (*p == ',');
    return *p == ']';
}

typedef struct {
    uint64_t dims[3], off, bytes;
    uint32_t ndim;
} qwen4_dfl_st_tensor;

/* A checkpoint contains 15 tensors per layer and six shared tensors. */
static bool qwen4_dfl_st_header_valid(const char *json, const char *end) {
    if (*json != '{') return false;
    unsigned tensors = 0;
    const char *p = json;
    do {
        const char *key = qwen4_dfl_json_ws(p + 1);
        const char *key_end = qwen4_dfl_json_string_end(key);
        const char *value = qwen4_dfl_json_field(key_end);
        if (!value || *value != '{') return false;
        if ((size_t)(key_end - key) != sizeof("\"__metadata__\"") - 1u ||
            memcmp(key, "\"__metadata__\"", sizeof("\"__metadata__\"") - 1u)) tensors++;
        p = qwen4_dfl_json_end(value, 0);
        if (!p) return false;
        p = qwen4_dfl_json_ws(p);
    } while (*p == ',');
    return *p == '}' && qwen4_dfl_json_ws(p + 1) == end && tensors == 15u * QWEN4_DFL_LAYERS + 6u;
}

static bool qwen4_dfl_st_find(const char *json, const char *name, qwen4_dfl_st_tensor *t) {
    const char *obj = qwen4_dfl_json_find(json, name);
    uint64_t offsets[2];
    uint32_t n;
    if (!qwen4_dfl_json_eq(qwen4_dfl_json_find(obj, "dtype"), "\"BF16\"") ||
        !qwen4_dfl_json_dims(qwen4_dfl_json_find(obj, "shape"), t->dims, 3u, &t->ndim) ||
        !qwen4_dfl_json_dims(qwen4_dfl_json_find(obj, "data_offsets"), offsets, 2u, &n) ||
        n != 2 || offsets[1] < offsets[0] || offsets[0] % 2u) return false;
    t->off = offsets[0];
    t->bytes = offsets[1] - offsets[0];
    return true;
}

static bool qwen4_dfl_shape_read(const char *json, qwen4_dfl_shape *s) {
    qwen4_dfl_st_tensor fc, q, k, gate, dyn, cb;
    if (!qwen4_dfl_st_find(json, "fc.weight", &fc) || fc.ndim != 2 ||
        !qwen4_dfl_st_find(json, "layers.0.self_attn.q_proj.weight", &q) || q.ndim != 2 ||
        !qwen4_dfl_st_find(json, "layers.0.self_attn.k_proj.weight", &k) || k.ndim != 2 ||
        !qwen4_dfl_st_find(json, "layers.0.mlp.gate_proj.weight", &gate) || gate.ndim != 2 ||
        !qwen4_dfl_st_find(json, "layers.0.attention_conv.kernel_projection.weight", &dyn) || dyn.ndim != 2 ||
        !qwen4_dfl_st_find(json, "candidate_selector.predecessor_codebook", &cb) || cb.ndim != 2) return false;
    const uint64_t E = fc.dims[0], q_dim = q.dims[0], kv_dim = k.dims[0];
    if (!((E == 2560u && q_dim == 32u * QWEN4_DFL_HD && kv_dim == 8u * QWEN4_DFL_HD) ||
          (E == 2048u && q_dim == 16u * QWEN4_DFL_HD && kv_dim == 2u * QWEN4_DFL_HD)) ||
        gate.dims[0] != 3u * E || dyn.dims[0] != 4u * (E / 16u) || cb.dims[0] != 248320u) return false;
    *s = (qwen4_dfl_shape){ .hidden = E, .ff = gate.dims[0], .q_heads = q_dim / QWEN4_DFL_HD,
        .kv_heads = kv_dim / QWEN4_DFL_HD, .q_dim = q_dim, .kv_dim = kv_dim,
        .qkv = q_dim + 2u * kv_dim, .dyn = dyn.dims[0], .vocab = cb.dims[0] };
    return true;
}

static bool qwen4_dfl_config_error(const char *key) {
    fprintf(stderr, "ds4: DFlash2 config.json: unsupported or missing %s\n", key);
    return false;
}

static double qwen4_dfl_json_num(const char *p) {
    if (!p || (*p != '-' && !isdigit((unsigned char)*p))) return -DBL_MAX;
    char *end;
    errno = 0;
    const double value = strtod(p, &end);
    return !errno && end == qwen4_dfl_json_end(p, 0) ? value : -DBL_MAX;
}

static bool qwen4_dfl_config_rope(const char *json, qwen4_dfl_shape *s) {
    const char *theta = qwen4_dfl_json_find(json, "rope_theta");
    double value = theta ? qwen4_dfl_json_num(theta) : 0.0;
    const char *const keys[] = { "rope_parameters", "rope_scaling" };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const char *rope = qwen4_dfl_json_find(json, keys[i]);
        if (!rope || qwen4_dfl_json_eq(rope, "null")) continue;
        const char *type = qwen4_dfl_json_find(rope, "rope_type");
        const char *partial = qwen4_dfl_json_find(rope, "partial_rotary_factor");
        const char *fope = qwen4_dfl_json_find(rope, "use_fope");
        if (*rope != '{' || (type && !qwen4_dfl_json_eq(type, "\"default\"")) ||
            (partial && qwen4_dfl_json_num(partial) != 1.0) ||
            (fope && !qwen4_dfl_json_eq(fope, "false"))) return qwen4_dfl_config_error(keys[i]);
        const char *nested = qwen4_dfl_json_find(rope, "rope_theta");
        if (nested) {
            const double v = qwen4_dfl_json_num(nested);
            if ((theta && value != v) || !(v > 0.0 && v <= FLT_MAX)) return qwen4_dfl_config_error("rope_theta");
            theta = nested;
            value = v;
        }
    }
    if (!(value >= FLT_MIN && value <= FLT_MAX)) return qwen4_dfl_config_error("rope_theta");
    s->theta = (float)value;
    return true;
}

static bool qwen4_dfl_config_read(const char *json, qwen4_dfl_shape *s, uint32_t trunk) {
    const char *dfl = qwen4_dfl_json_find(json, "dflash_config");
    const struct { const char *key; uint32_t value; } sizes[] = {
        { "hidden_size", s->hidden }, { "intermediate_size", s->ff }, { "head_dim", QWEN4_DFL_HD },
        { "num_attention_heads", s->q_heads }, { "num_key_value_heads", s->kv_heads },
        { "num_hidden_layers", QWEN4_DFL_LAYERS }, { "sliding_window", QWEN4_DFL_WIN }, { "vocab_size", s->vocab },
    }, draft_sizes[] = {
        { "block_size", QWEN4_DFL_ROWS }, { "mask_token_id", QWEN4_DFL_MASK_TOKEN },
        { "conv_kernel_size", 2u }, { "conv_group_size", 16u },
        { "selector_rank", QWEN4_DFL_RANK }, { "selector_top_k", QWEN4_DFL_TOPK },
    };
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        if (qwen4_dfl_json_num(qwen4_dfl_json_find(json, sizes[i].key)) != sizes[i].value)
            return qwen4_dfl_config_error(sizes[i].key);
    }
    for (size_t i = 0; i < sizeof(draft_sizes) / sizeof(draft_sizes[0]); i++) {
        if (qwen4_dfl_json_num(qwen4_dfl_json_find(dfl, draft_sizes[i].key)) != draft_sizes[i].value)
            return qwen4_dfl_config_error(draft_sizes[i].key);
    }

    const char *layers = qwen4_dfl_json_find(json, "layer_types");
    if (!layers || *layers != '[') return qwen4_dfl_config_error("layer_types");
    for (uint32_t i = 0; i < QWEN4_DFL_LAYERS; i++) {
        layers = qwen4_dfl_json_ws(layers + 1);
        if (!qwen4_dfl_json_eq(layers, "\"sliding_attention\"")) return qwen4_dfl_config_error("layer_types");
        layers = qwen4_dfl_json_ws(layers + sizeof("\"sliding_attention\"") - 1u);
        if (*layers != (i + 1u == QWEN4_DFL_LAYERS ? ']' : ',')) return qwen4_dfl_config_error("layer_types");
    }

    const struct { const char *key, *value; } neutral[] = {
        { "attention_mode", "\"gqa\"" }, { "final_logit_softcapping", "null" },
        { "projector_type", "null" }, { "attention_sink_bias", "false" }, { "attention_value_scale", "null" },
        { "target_hidden_reduction", s->hidden == 2048u ? "\"next_layer_mix\"" : "\"stream_mean\"" },
    }, model_options[] = {
        { "model_type", "\"qwen3\"" }, { "hidden_act", "\"silu\"" }, { "attention_bias", "false" },
        { "use_gemma_norm", "false" }, { "has_embed_tokens", "false" }, { "use_sliding_window", "true" },
        { "rope_is_neox_style", "true" }, { "is_neox_style", "true" }, { "attention_sink_bias", "false" },
    };
    for (size_t i = 0; i < sizeof(neutral) / sizeof(neutral[0]); i++) {
        const char *p = qwen4_dfl_json_find(dfl, neutral[i].key);
        if (p && !qwen4_dfl_json_eq(p, neutral[i].value)) return qwen4_dfl_config_error(neutral[i].key);
    }
    for (size_t i = 0; i < sizeof(model_options) / sizeof(model_options[0]); i++) {
        const char *p = qwen4_dfl_json_find(json, model_options[i].key);
        if (p && !qwen4_dfl_json_eq(p, model_options[i].value)) return qwen4_dfl_config_error(model_options[i].key);
    }
    const char *mult = qwen4_dfl_json_find(dfl, "output_multiplier");
    if (mult && qwen4_dfl_json_num(mult) != 1.0) return qwen4_dfl_config_error("output_multiplier");
    const char *partial = qwen4_dfl_json_find(json, "partial_rotary_factor");
    if (partial && qwen4_dfl_json_num(partial) != 1.0) return qwen4_dfl_config_error("partial_rotary_factor");
    const char *eps = qwen4_dfl_json_find(json, "rms_norm_eps");
    const double epsilon = eps ? qwen4_dfl_json_num(eps) : QWEN4_DFL_EPS;
    if (!(epsilon > 0.0 && epsilon <= FLT_MAX) || (float)epsilon != QWEN4_DFL_EPS)
        return qwen4_dfl_config_error("rms_norm_eps");
    const char *causal = qwen4_dfl_json_find(json, "is_causal");
    s->causal = qwen4_dfl_json_eq(causal, "true");
    if ((causal && !s->causal && !qwen4_dfl_json_eq(causal, "false")) || (s->causal && s->q_heads == 32u))
        return qwen4_dfl_config_error("is_causal");

    uint64_t ids[QWEN4_DFL_NTARGET];
    uint32_t n;
    if (!qwen4_dfl_json_dims(qwen4_dfl_json_find(dfl, "target_layer_ids"), ids, QWEN4_DFL_NTARGET, &n) ||
        n != QWEN4_DFL_NTARGET) return qwen4_dfl_config_error("target_layer_ids");
    /* The 35B capture needs the following trunk layer's mixer input. */
    const uint32_t limit = s->hidden == 2048u && trunk ? trunk - 1u : trunk;
    for (uint32_t i = 0; i < n; i++) {
        if (ids[i] >= limit) {
            fprintf(stderr, "ds4: DFlash2 target layer %" PRIu64 " must be below %u\n", ids[i], limit);
            return false;
        }
        for (uint32_t j = 0; j < i; j++)
            if (ids[j] == ids[i]) return qwen4_dfl_config_error("duplicate target_layer_ids");
        s->target_layers[i] = (uint32_t)ids[i];
    }
    return qwen4_dfl_config_rope(json, s);
}

static bool qwen4_dfl_load_config(const char *dir, qwen4_dfl_shape *s, uint32_t trunk) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE *fp = fopen(path, "rb");
    struct stat st;
    if (!fp || fstat(fileno(fp), &st) || st.st_size <= 0 || st.st_size > 1024 * 1024) {
        fprintf(stderr, "ds4: DFlash2 cannot read config %s\n", path);
        if (fp) fclose(fp);
        return false;
    }
    const size_t size = (size_t)st.st_size;
    char *json = xmalloc(size + 1u);
    const bool read_ok = fread(json, 1, size, fp) == size;
    fclose(fp);
    json[size] = '\0';
    const char *obj = read_ok ? qwen4_dfl_json_ws(json) : json + size;
    const char *end = read_ok ? qwen4_dfl_json_end(obj, 0) : NULL;
    const bool ok = end && *obj == '{' && qwen4_dfl_json_ws(end) == json + size
        ? qwen4_dfl_config_read(obj, s, trunk) : qwen4_dfl_config_error("JSON object");
    free(json);
    return ok;
}

typedef struct {
    const uint8_t *map;     /* safetensors file */
    uint64_t data, data_bytes;
    const qwen4_dfl_shape *shape;
    const char *json;
    uint8_t *out;           /* destination region */
    uint64_t used, room;
    uint64_t base;          /* model offset of out */
    ds4_model *m;
    bool ok;
} qwen4_dfl_builder;

static void qwen4_dfl_tensor(qwen4_dfl_builder *b, ds4_tensor *t, const char *name, uint32_t type,
                             uint64_t cols, uint64_t rows, uint64_t bytes) {
    memset(t, 0, sizeof(*t));
    t->name.ptr = name;
    t->name.len = strlen(name);
    t->ndim = rows > 1 ? 2 : 1;
    t->dim[0] = cols;
    t->dim[1] = rows;
    t->type = type;
    t->elements = cols * rows;
    t->bytes = bytes;
    t->abs_offset = b->base + b->used;
    t->rel_offset = t->abs_offset - b->m->tensor_data_pos;
}

static uint8_t *qwen4_dfl_take(qwen4_dfl_builder *b, uint64_t bytes) {
    const uint64_t at = align_up(b->used, 256u);
    if (at + bytes > b->room) { b->ok = false; return NULL; }
    b->used = at;
    return b->out + at;
}

static const uint16_t *qwen4_dfl_src(qwen4_dfl_builder *b, const char *name,
                                     uint32_t ndim, const uint64_t *dims) {
    qwen4_dfl_st_tensor t;
    uint64_t bytes = sizeof(uint16_t);
    for (uint32_t i = 0; i < ndim; i++) bytes *= dims[i];
    if (!qwen4_dfl_st_find(b->json, name, &t) || t.ndim != ndim ||
        memcmp(t.dims, dims, ndim * sizeof(*dims)) || t.bytes != bytes ||
        t.off > b->data_bytes || t.bytes > b->data_bytes - t.off) {
        fprintf(stderr, "ds4: DFlash2 tensor %s is missing or has an invalid BF16 shape or data range\n", name);
        b->ok = false;
        return NULL;
    }
    return (const uint16_t *)(b->map + b->data + t.off);
}

/* Q8_0 rows of one or more stacked BF16 [rows][cols] sources. */
static void qwen4_dfl_q8(qwen4_dfl_builder *b, ds4_tensor *t, const char *label, uint64_t cols,
                         const char *const *names, const uint64_t *rows, int n) {
    if (!b->ok) return;
    uint64_t total = 0;
    for (int i = 0; i < n; i++) total += rows[i];
    const uint64_t row_bytes = cols / 32u * 34u;
    uint8_t *dst = qwen4_dfl_take(b, total * row_bytes);
    if (!dst) return;
    qwen4_dfl_tensor(b, t, label, DS4_TENSOR_Q8_0, cols, total, total * row_bytes);
    uint64_t r0 = 0;
    for (int i = 0; i < n && b->ok; i++) {
        const uint16_t *src = qwen4_dfl_src(b, names[i], 2, (uint64_t[]){ rows[i], cols });
        if (!src) return;
        qwen4_hc_q8_ctx ctx = { .src = src, .dst = dst + r0 * row_bytes, .row_len = cols };
        ds4_parallel_for_min_rows(rows[i], qwen4_hc_q8_rows, &ctx, 64);
        r0 += rows[i];
    }
    b->used += total * row_bytes;
}

static void qwen4_dfl_f32(qwen4_dfl_builder *b, ds4_tensor *t, const char *label, const char *name,
                           uint64_t width, bool conv) {
    if (!b->ok) return;
    const uint64_t n = conv ? 4u * width : width;
    const uint16_t *src = conv ? qwen4_dfl_src(b, name, 3, (uint64_t[]){ 2u, 2u, width })
                               : qwen4_dfl_src(b, name, 1, &width);
    float *dst = (float *)qwen4_dfl_take(b, n * sizeof(float));
    if (!src || !dst) return;
    qwen4_dfl_tensor(b, t, label, DS4_TENSOR_F32, n, 1, n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t bits = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &bits, sizeof(float));
    }
    b->used += n * sizeof(float);
}

static const uint16_t *qwen4_dfl_bf16_copy(qwen4_dfl_builder *b, const char *name, uint64_t rows) {
    if (!b->ok) return NULL;
    const uint64_t elements = rows * QWEN4_DFL_RANK;
    const uint16_t *src = qwen4_dfl_src(b, name, 2, (uint64_t[]){ rows, QWEN4_DFL_RANK });
    uint8_t *dst = qwen4_dfl_take(b, elements * 2u);
    if (!src || !dst) return NULL;
    memcpy(dst, src, (size_t)(elements * 2u));
    b->used += elements * 2u;
    return (const uint16_t *)dst;
}

static uint64_t qwen4_dfl_bytes(const qwen4_dfl_shape *s) {
    const uint64_t E = s->hidden, q8 = 34u, blk = 32u;
    uint64_t per_layer = (2u * s->dyn * E + s->qkv * E + E * s->q_dim +
                          2u * s->ff * E + E * s->ff) / blk * q8;
    per_layer += (2u * E + 8u * E + 2u * QWEN4_DFL_HD) * sizeof(float) + 16u * 256u;
    uint64_t total = per_layer * QWEN4_DFL_LAYERS;
    total += (E * QWEN4_DFL_NTARGET * E + QWEN4_DFL_RANK * E) / blk * q8 + 2u * E * sizeof(float);
    total += 2ull * s->vocab * QWEN4_DFL_RANK * 2u + 16u * 256u;
    return total;
}

static void qwen4_dfl_q8_one(qwen4_dfl_builder *b, ds4_tensor *t, const char *label, uint64_t cols,
                             const char *name, uint64_t rows) {
    const char *s[1] = { name };
    const uint64_t r[1] = { rows };
    qwen4_dfl_q8(b, t, label, cols, s, r, 1);
}

static void qwen4_dfl_build_layer(qwen4_dfl_builder *b, uint32_t l) {
    static char labels[QWEN4_DFL_LAYERS][14][24];
    static const char *const parts[14] = {
        "in_norm", "post_norm", "attn_base", "mlp_base", "attn_dyn", "mlp_dyn", "qkv", "kv",
        "q_norm", "k_norm", "o", "gate", "up", "down" };
    for (int i = 0; i < 14; i++) snprintf(labels[l][i], sizeof(labels[l][i]), "dfl.%u.%s", l, parts[i]);
    qwen4_dfl_layer *L = &g_qwen4_dfl.layer[l];
    const qwen4_dfl_shape *s = b->shape;
    const uint64_t E = s->hidden, row = E / 32u * 34u;
    char n[3][96];
#define DFL_NAME(i_, fmt_) snprintf(n[i_], sizeof(n[i_]), "layers.%u." fmt_, l)
    DFL_NAME(0, "input_layernorm.weight");          qwen4_dfl_f32(b, &L->in_norm, labels[l][0], n[0], E, false);
    DFL_NAME(0, "post_attention_layernorm.weight"); qwen4_dfl_f32(b, &L->post_norm, labels[l][1], n[0], E, false);
    DFL_NAME(0, "attention_conv.base_kernel");      qwen4_dfl_f32(b, &L->attn_base, labels[l][2], n[0], E, true);
    DFL_NAME(0, "mlp_conv.base_kernel");            qwen4_dfl_f32(b, &L->mlp_base, labels[l][3], n[0], E, true);
    DFL_NAME(0, "attention_conv.kernel_projection.weight");
    qwen4_dfl_q8_one(b, &L->attn_dyn, labels[l][4], E, n[0], s->dyn);
    DFL_NAME(0, "mlp_conv.kernel_projection.weight");
    qwen4_dfl_q8_one(b, &L->mlp_dyn, labels[l][5], E, n[0], s->dyn);
    DFL_NAME(0, "self_attn.q_proj.weight");
    DFL_NAME(1, "self_attn.k_proj.weight");
    DFL_NAME(2, "self_attn.v_proj.weight");
    {
        const char *s3[3] = { n[0], n[1], n[2] };
        const uint64_t r3[3] = { s->q_dim, s->kv_dim, s->kv_dim };
        qwen4_dfl_q8(b, &L->qkv, labels[l][6], E, s3, r3, 3);
    }
    /* the context writers' K|V rows: a view of the fused rows */
    L->kv = L->qkv;
    L->kv.name.ptr = labels[l][7];
    L->kv.name.len = strlen(labels[l][7]);
    L->kv.dim[1] = 2u * s->kv_dim;
    L->kv.elements = L->kv.dim[0] * L->kv.dim[1];
    L->kv.bytes = L->kv.dim[1] * row;
    L->kv.abs_offset += (uint64_t)s->q_dim * row;
    L->kv.rel_offset += (uint64_t)s->q_dim * row;
    DFL_NAME(0, "self_attn.q_norm.weight"); qwen4_dfl_f32(b, &L->q_norm, labels[l][8], n[0], QWEN4_DFL_HD, false);
    DFL_NAME(0, "self_attn.k_norm.weight"); qwen4_dfl_f32(b, &L->k_norm, labels[l][9], n[0], QWEN4_DFL_HD, false);
    DFL_NAME(0, "self_attn.o_proj.weight"); qwen4_dfl_q8_one(b, &L->o, labels[l][10], s->q_dim, n[0], E);
    DFL_NAME(0, "mlp.gate_proj.weight");    qwen4_dfl_q8_one(b, &L->gate, labels[l][11], E, n[0], s->ff);
    DFL_NAME(0, "mlp.up_proj.weight");      qwen4_dfl_q8_one(b, &L->up, labels[l][12], E, n[0], s->ff);
    DFL_NAME(0, "mlp.down_proj.weight");    qwen4_dfl_q8_one(b, &L->down, labels[l][13], s->ff, n[0], E);
#undef DFL_NAME
}

/* DS4_QWEN4_DFL_VOCAB: the draft scores the first N vocabulary ids only
 * (the tokenizer numbers tokens in merge order, so low ids are the frequent
 * ones), through a Q8_0 copy of those rows of the target's output head that
 * the batched kernel reads once for all eight rows.  0 keeps the full head
 * (exact candidates, slower).  Default 81920: the 32768 most frequent ids
 * lose ~10% of the accepted drafts on non-English text. */
static uint32_t qwen4_dfl_head_rows(uint64_t vocab) {
    const char *env = getenv("DS4_QWEN4_DFL_VOCAB");
    uint64_t n = env && env[0] ? strtoull(env, NULL, 10) : 81920u;
    if (n >= vocab) n = 0;
    return (uint32_t)(n / 32u * 32u);
}

typedef struct {
    const ds4_model *m;
    const ds4_tensor *src;
    uint8_t *dst;
    uint64_t cols;
} qwen4_dfl_head_ctx;

static void qwen4_dfl_head_q8_rows(void *vctx, uint64_t r0, uint64_t r1) {
    const qwen4_dfl_head_ctx *c = vctx;
    const uint64_t blocks = c->cols / 32u;
    const uint64_t src_row = c->src->bytes / c->src->dim[1];
    float *row = malloc((size_t)c->cols * sizeof(float));
    if (!row) return;
    for (uint64_t r = r0; r < r1; r++) {
        uint8_t *q = c->dst + r * blocks * 34u;
        if (!ds4_dequant_row(c->src->type, (const uint8_t *)c->m->map + c->src->abs_offset + r * src_row, row, c->cols)) {
            memset(q, 0, blocks * 34u);
            continue;
        }
        const float *x = row;
        for (uint64_t b = 0; b < blocks; b++, x += 32, q += 34) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
            const uint16_t dh = f32_to_f16(amax / 127.0f);
            const float d = f16_to_f32(dh);
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            memcpy(q, &dh, sizeof(dh));
            for (int i = 0; i < 32; i++) {
                const int iv = (int)lrintf(x[i] * id);
                q[2 + i] = (uint8_t)(int8_t)(iv > 127 ? 127 : iv < -127 ? -127 : iv);
            }
        }
    }
    free(row);
}

static void qwen4_dfl_build_head(qwen4_dfl_builder *b, uint32_t rows) {
    if (!b->ok || !rows) return;
    const ds4_tensor *src = model_find_tensor(b->m, "output.weight");
    const uint64_t cols = b->shape->hidden, row_bytes = cols / 32u * 34u;
    if (!src || src->ndim < 2 || src->dim[0] != cols || src->dim[1] < rows || (src->bytes % src->dim[1]) != 0) {
        fprintf(stderr, "ds4: DFlash2: the target output head does not match the draft\n");
        b->ok = false;
        return;
    }
    uint8_t *dst = qwen4_dfl_take(b, rows * row_bytes);
    if (!dst) return;
    qwen4_dfl_tensor(b, &g_qwen4_dfl.head, "dfl.head", DS4_TENSOR_Q8_0, cols, rows, rows * row_bytes);
    qwen4_dfl_head_ctx ctx = { .m = b->m, .src = src, .dst = dst, .cols = cols };
    ds4_parallel_for_min_rows(rows, qwen4_dfl_head_q8_rows, &ctx, 256);
    b->used += rows * row_bytes;
    g_qwen4_dfl.head_rows = rows;
}

static uint64_t qwen4_dfl_map_weights(ds4_model *m, uint8_t *at, uint64_t room, const char *dir,
                                      const uint8_t *map, uint64_t size, const char *json, uint64_t data,
                                      const qwen4_dfl_shape *s) {
    const uint64_t E = s->hidden;
    const uint32_t head_rows = qwen4_dfl_head_rows(s->vocab);
    const uint64_t need = align_up(qwen4_dfl_bytes(s) + head_rows * (E / 32u * 34u) + 256u,
                                   (uint64_t)sysconf(_SC_PAGESIZE));
    if (need > room ||
        mmap(at, (size_t)need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) {
        fprintf(stderr, "ds4: DFlash2 draft %s does not fit (%.2f GiB needed)\n", dir,
                (double)need / (1024.0 * 1024.0 * 1024.0));
        return 0;
    }
    const double t0 = now_sec();
    qwen4_dfl_builder b = { .map = map, .data = data, .data_bytes = size - data, .shape = s,
                            .json = json, .out = at, .room = need,
                            .base = (uint64_t)(at - m->map), .m = m, .ok = true };
    for (uint32_t l = 0; l < QWEN4_DFL_LAYERS && b.ok; l++) qwen4_dfl_build_layer(&b, l);
    qwen4_dfl_q8_one(&b, &g_qwen4_dfl.fc, "dfl.fc", QWEN4_DFL_NTARGET * E, "fc.weight", E);
    qwen4_dfl_f32(&b, &g_qwen4_dfl.hidden_norm, "dfl.hidden_norm", "hidden_norm.weight", E, false);
    qwen4_dfl_f32(&b, &g_qwen4_dfl.norm, "dfl.norm", "norm.weight", E, false);
    qwen4_dfl_q8_one(&b, &g_qwen4_dfl.sel, "dfl.sel", E, "candidate_selector.hidden_projection.weight",
                     QWEN4_DFL_RANK);
    g_qwen4_dfl.pred_cb = qwen4_dfl_bf16_copy(&b, "candidate_selector.predecessor_codebook", s->vocab);
    g_qwen4_dfl.succ_cb = qwen4_dfl_bf16_copy(&b, "candidate_selector.successor_codebook", s->vocab);
    qwen4_dfl_build_head(&b, head_rows);
    if (!b.ok) {
        /* The caller releases the unused tail of the reservation. */
        memset(&g_qwen4_dfl, 0, sizeof(g_qwen4_dfl));
        return 0;
    }
    if (mprotect(at, (size_t)need, PROT_READ)) ds4_die_errno("cannot protect the DFlash2 draft", dir);
    g_qwen4_dfl.shape = *s;
    g_qwen4_dfl.model = m;
    g_qwen4_dfl.map_offset = b.base;
    g_qwen4_dfl.map_bytes = need;
    fprintf(stderr, "ds4: DFlash2 draft from %s (%u query heads, %u KV heads, %.0f MiB, %.2f s)\n", dir,
            s->q_heads, s->kv_heads, (double)b.used / (1024.0 * 1024.0), now_sec() - t0);
    return need;
}

/* Maps the draft at `at` (inside the MTP reservation, `room` bytes free);
 * returns the bytes used, or 0 when DS4_QWEN_DFLASH is unset or unusable. */
static uint64_t model_map_qwen_dflash(ds4_model *m, uint8_t *at, uint64_t room, uint32_t trunk) {
    const char *dir = getenv("DS4_QWEN_DFLASH");
    if (!dir || !dir[0]) return 0;
    char path[4096];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 16) {
        fprintf(stderr, "ds4: DFlash2 cannot read %s\n", path);
        if (fd >= 0) close(fd);
        return 0;
    }
    const size_t size = (size_t)st.st_size;
    const uint8_t *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        fprintf(stderr, "ds4: DFlash2 cannot map %s: %s\n", path, strerror(errno));
        return 0;
    }
    uint64_t hlen;
    memcpy(&hlen, map, sizeof(hlen));
    if (!hlen || hlen > size - 8u || hlen > 100u * 1024u * 1024u || hlen % 2u) {
        fprintf(stderr, "ds4: DFlash2 invalid safetensors header length in %s\n", path);
        munmap((void *)map, size);
        return 0;
    }
    char *json = xmalloc((size_t)hlen + 1u);
    memcpy(json, map + 8, (size_t)hlen);
    json[hlen] = '\0';
    qwen4_dfl_shape shape;
    uint64_t used = 0;
    uint32_t target_hidden = 0;
    if (!qwen4_dfl_st_header_valid(json, json + hlen)) {
        fprintf(stderr, "ds4: DFlash2 invalid safetensors header or tensor count in %s\n", path);
    } else if (!qwen4_dfl_shape_read(json, &shape)) {
        fprintf(stderr, "ds4: DFlash2 unsupported tensor dimensions in %s\n", path);
    } else if (!model_get_u32(m, "qwen4exp.embedding_length", &target_hidden) || target_hidden != shape.hidden) {
        fprintf(stderr, "ds4: DFlash2 hidden width %u does not match target width %u\n", shape.hidden, target_hidden);
    } else if (qwen4_dfl_load_config(dir, &shape, trunk)) {
        used = qwen4_dfl_map_weights(m, at, room, dir, map, size, json, 8u + hlen, &shape);
    }
    free(json);
    munmap((void *)map, size);
    return used;
}

#endif
