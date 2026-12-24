/* Compiled max-plus instructions for the Fast operator DAG.
 * Dependencies are strictly earlier registers, with register zero at t=0.
 * No live network state. Only dependency-ordered, isolated transfers can
 * use a measured duration from the current Cell routing frame.
 */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef unsigned char *(*digest_fn)(const unsigned char *, size_t, unsigned char *);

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
