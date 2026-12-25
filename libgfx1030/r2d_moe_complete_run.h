#pragma once

#include <cstdint>
#include <string_view>

/* Exact specialization for the measured B2/L15, complete 128-column output tiles within 256-row trellis runs. Every
 * block contains all eight live weight waves. The 128-row-run LDS
 * predecessor sharing branch is inactive on the measured run256 form. */
inline constexpr bool r2d_moe_complete_run(std::string_view target, int ncls,
        int64_t n, int64_t k, int64_t n_odd, int64_t k_odd, int64_t m,
        int64_t t, int64_t parts, int64_t experts, int64_t top_k, bool sorted,
        bool skip_tail, int64_t a_group, uint32_t weight_dtype) {
    if (target != "gfx1030" || ncls != 2 || n != n_odd || k != k_odd ||
        experts < 78 || experts > 96 || top_k != 6 || !skip_tail ||
        a_group != 128 || weight_dtype != 0x4230f026u || t != 12288)
        return false;
    return (!sorted && parts == 2 && n == 4608 && k == 5120 && m == 2048) ||
           (sorted && parts == 1 && n == 5120 && k == 2304 && m == 12288);
}
