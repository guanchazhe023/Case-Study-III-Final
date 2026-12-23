/* Compiled max-plus instructions for the Fast operator DAG.
 * Dependencies are strictly earlier registers, with register zero at t=0.
 * No live network state. Only dependency-ordered, isolated transfers can
 * use a measured duration from the current Cell routing frame.
 */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* Fast equivalent of the earliest-free CTA queue. The initial assignment
 * is by worker number, including zero-length tasks. Keep the exact order
 * of binary64 additions and the smaller-worker tie break of the source. */
static int cta_before(uint32_t a, uint32_t b, const double *load) {
    return load[a] < load[b] || (load[a] == load[b] && a < b);
}

int astermind_cta_schedule_v1(const double *work, size_t length, uint32_t workers,
                              double *load, uint32_t *assigned, uint32_t *heap) {
    if (!workers || length > UINT32_MAX) return 0;
    for (size_t i = 0; i < length; ++i) {
        if (!isfinite(work[i]) || work[i] < 0) return 0;
        uint32_t id = (i < workers) ? (uint32_t)i : heap[0];
        load[id] += work[i];
        assigned[id]++;
        if (i < workers) {
            size_t j = i;
            while (j && cta_before(id, heap[(j-1)/2], load)) {
                heap[j] = heap[(j-1)/2];
                j = (j-1)/2;
            }
            heap[j] = id;
        } else {
            size_t j = 0;
            while (2*j+1 < workers) {
                size_t child = 2*j+1;
                if (child+1 < workers && cta_before(heap[child+1], heap[child], load))
                    child++;
                if (!cta_before(heap[child], id, load)) break;
                heap[j] = heap[child];
                j = child;
            }
            heap[j] = id;
        }
    }
    return 1;
}

/* Match the uniform seeded routing iterator, including rejection sampling
 * and ordered removal. SHA256 is supplied by the host OpenSSL library. */
typedef unsigned char *(*digest_fn)(const unsigned char *, size_t, unsigned char *);

/* Optional OpenSSL EVP functions from the same library as Python. Keep
 * these opaque so building the simulator needs no development headers. */
typedef struct evp_md_ctx_st digest_context;
typedef struct evp_md_st digest_method;
typedef struct engine_st digest_engine;
typedef struct {
    digest_context *(*create)(void);
    void (*release)(digest_context *);
    const digest_method *(*method)(void);
    int (*init)(digest_context *, const digest_method *, digest_engine *);
    int (*update)(digest_context *, const void *, size_t);
    int (*copy)(digest_context *, const digest_context *);
    int (*final)(digest_context *, unsigned char *, unsigned int *);
} digest_api;

static size_t decimal(unsigned char *dst, uint32_t value) {
    unsigned char tmp[10];
    size_t count = 0;
    do {
        tmp[count++] = '0' + value % 10;
        value /= 10;
    } while (value);
    for (size_t i = 0; i < count; ++i) dst[i] = tmp[count-i-1];
    return count;
}

/* Encode one contiguous run of full native KV blocks. The parent of each
 * block remains its predecessor's SHA-256, including across turn changes.
 * No key, token, digest or allocator state survives this function. */
int astermind_token_blocks_v1(const unsigned char *label, size_t length,
                              uint32_t first, uint32_t width, uint32_t count,
                              const unsigned char *parent, unsigned char *output,
                              size_t output_size, unsigned char *scratch,
                              size_t capacity, digest_fn digest) {
    if (!label || !parent || !output || !scratch || !digest || !width || !count ||
        length > 65536 || width > 65536 || (uint64_t)count * 32 > output_size ||
        (uint64_t)width * count + first > UINT32_MAX ||
        32 + (uint64_t)width * (length + 18) > capacity) return 0;
    for (uint32_t block = 0; block < count; ++block) {
        memcpy(scratch, parent, 32);
        unsigned char *pos = scratch + 32;
        for (uint32_t row = 0; row < width; ++row) {
            size_t bytes = length + decimal(pos + 8 + length, first++);
            uint64_t encoded = bytes;
            for (int i = 7; i >= 0; --i) {
                pos[i] = (unsigned char)encoded;
                encoded >>= 8;
            }
            memcpy(pos + 8, label, length);
            pos += bytes + 8;
        }
        if (!digest(scratch, (size_t)(pos - scratch), output)) return 0;
        parent = output;
        output += 32;
    }
    return 1;
}

static int histogram(const unsigned char *prefix, size_t length, uint32_t tokens,
                     uint32_t experts, uint32_t k, uint32_t *counts, digest_fn digest,
                     const digest_api *api, digest_context *base, digest_context *tmp,
                     uint32_t *filled_at) {
    if (!prefix || length > 1024 || !counts || !k || k > experts || experts > 4096)
        return 0;
    unsigned char input[1046], hash[32];
    uint32_t ids[4096];
    uint32_t active = 0;
    memcpy(input, prefix, length);
    input[length++] = ':';
    if (api && (!api->init(base, api->method(), NULL) ||
                !api->update(base, input, length))) return 0;
    for (uint32_t row = 0; row < tokens; ++row) {
        for (uint32_t i = 0; i < experts; ++i) ids[i] = i;
        size_t end = length + decimal(input+length, row);
        input[end++] = ':';
        uint32_t counter = 0;
        for (uint32_t n = experts; n > experts-k; --n) {
            uint64_t value;
            /* 2^64 mod n, without representing 2^64 as a uint64_t. */
            const uint64_t rejected = (UINT64_MAX % n + 1) % n;
            do {
                if (counter == UINT32_MAX) return 0;
                const size_t size = end + decimal(input+end, counter++);
                if (api) {
                    if (!api->copy(tmp, base) ||
                        !api->update(tmp, input+length, size-length) ||
                        !api->final(tmp, hash, NULL)) return 0;
                } else if (!digest(input, size, hash)) return 0;
                value = 0;
                for (int b = 0; b < 8; ++b) value = (value << 8) | hash[b];
            } while (value > UINT64_MAX - rejected);
            const size_t slot = value % n;
            if (++counts[ids[slot]] == 1 && filled_at && ++active == experts) {
                *filled_at = row + 1;
                return 1;
            }
            memmove(ids+slot, ids+slot+1, (n-slot-1)*sizeof(*ids));
        }
    }
    return 1;
}

int astermind_uniform_histogram_v1(const unsigned char *prefix, size_t length,
                                  uint32_t tokens, uint32_t experts, uint32_t k,
                                  uint32_t *counts, digest_fn digest) {
    return digest && histogram(prefix, length, tokens, experts, k, counts, digest, NULL, NULL, NULL, NULL);
}

/* Only the constant part of one routing invocation is shared. Row,
 * counter, rejection and removal order are identical to the scalar path. */
int astermind_uniform_histogram_v2(const unsigned char *prefix, size_t length,
                                  uint32_t tokens, uint32_t experts, uint32_t k,
                                  uint32_t *counts, const digest_api *api) {
    if (!api || !api->create || !api->release || !api->method || !api->init ||
        !api->update || !api->copy || !api->final) return 0;
    digest_context *base = api->create(), *tmp = api->create();
    int ok = base && tmp && histogram(prefix, length, tokens, experts, k, counts, NULL, api, base, tmp, NULL);
    api->release(tmp);
    api->release(base);
    return ok;
}

/* An unsharded activation-only service has no use for multiplicities.
 * Stop after the last distinct expert is actually drawn. No repeated
 * sampling after a prefix miss and no assumption about saturation. */
uint32_t astermind_uniform_occupancy_v1(const unsigned char *prefix, size_t length,
                                      uint32_t tokens, uint32_t experts, uint32_t k,
                                      uint32_t *counts, const digest_api *api) {
    if (!api || !api->create || !api->release || !api->method || !api->init ||
        !api->update || !api->copy || !api->final) return 0;
    uint32_t rows = tokens;
    digest_context *base = api->create(), *tmp = api->create();
    int ok = base && tmp && histogram(prefix, length, tokens, experts, k, counts, NULL, api, base, tmp, &rows);
    api->release(tmp);
    api->release(base);
    return ok ? rows : 0;
}

/* Negative means retry with the unbounded Python clock. Never round the
 * attosecond clock through binary64 (which loses ticks after ~9 ms). */
int64_t astermind_tick_dag_v1(const int32_t *code, size_t length,
                              const int64_t *cost, size_t count, int64_t *ends) {
    int64_t finish = 0;
    ends[0] = 0;
    for (size_t i = 0; i < length; ++i, code += 3) {
        const int32_t op = code[0];
        const uint32_t a = (uint32_t)code[1], b = (uint32_t)code[2];
        if (a > i || b > i || op < -1 || (op >= 0 && (size_t)op >= count))
            return -1;
        const int64_t price = op == -1 ? 0 : cost[op];
        const int64_t start = ends[a] > ends[b] ? ends[a] : ends[b];
        if (price < 0 || price > INT64_MAX - start)
            return -1;
        ends[i + 1] = start + price;
        if (ends[i + 1] > finish) finish = ends[i + 1];
    }
    return finish;
}

double astermind_dag_v1(const int32_t *code, size_t length,
                        const double *cost, size_t count, double *ends) {
    double finish = 0.;
    ends[0] = 0.;
    for (size_t i = 0; i < length; ++i, code += 3) {
        const int32_t op = code[0];
        const uint32_t a = (uint32_t)code[1], b = (uint32_t)code[2];
        if (a > i || b > i || op < -1 || (op >= 0 && (size_t)op >= count))
            return -1.;
        const double price = op == -1 ? 0. : cost[op];
        const double end = (ends[a] > ends[b] ? ends[a] : ends[b]) + price;
        if (price < 0. || !isfinite(end))
            return -1.;
        ends[i + 1] = end;
        if (end > finish) finish = end;
    }
    return finish;
}
