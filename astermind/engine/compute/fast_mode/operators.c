/* Compiled max-plus instructions for the Fast operator DAG.
 * Dependencies are strictly earlier registers, with register zero at t=0.
 * This kernel has no network state. Callers exclude all live ISL programs.
 */
#include <stddef.h>
#include <stdint.h>
#include <math.h>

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
