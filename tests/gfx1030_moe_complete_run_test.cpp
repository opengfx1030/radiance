#include "rad_test.h"
#include "../libgfx1030/r2d_moe_complete_run.h"

TEST(complete_run_selector_and_tile_boundaries) {
    constexpr uint32_t dtype = 0x4230f026u; // B2/L15, run256
    int selected = 0;
    for (int n : {4608, 5120})
    for (int k : {2304, 5120})
    for (int m : {512, 1024, 2048, 12288})
    for (int e = 1; e <= 128; ++e)
    for (bool sorted : {false, true})
    for (bool skip : {false, true})
    for (int parts : {1, 2, 4})
    for (int odd : {0, 128}) {
        const bool gate = !sorted && n == 4608 && k == 5120 && m == 2048 && parts == 2;
        const bool down = sorted && n == 5120 && k == 2304 && m == 12288 && parts == 1;
        const bool expected = e >= 78 && e <= 96 && skip && odd == 0 && (gate || down);
        CHECK_EQ(r2d_moe_complete_run("gfx1030", 2, n, k, n + odd, k, m, 12288,
                                      parts, e, 6, sorted, skip, 128, dtype), expected);
        if (!expected) continue;
        ++selected;

        // Every output block stays within its part and its 256-row trellis run.
        const int fc = n / parts, ft = fc / 16;
        const uint64_t inv = parts == 1 ? 0 : (uint64_t(1) << 32) / ft + 1;
        CHECK_EQ(fc % 256, 0);
        for (int bx = 0; bx < n / 128; ++bx) {
            const int ty0 = bx * 8;
            const int part = inv ? (uint64_t(ty0) * inv) >> 32 : 0;
            const int tin0 = ty0 - part * ft;
            CHECK(part >= 0 && part < parts);
            CHECK(tin0 >= 0 && tin0 % 8 == 0 && tin0 + 8 <= ft);
            CHECK(tin0 % 16 + 8 <= 16);
            for (int wave = 0; wave < 8; ++wave)
                CHECK((tin0 + wave) * 16 < fc);
        }
        // Reject unsupported devices, classes, weight formats, and routing dimensions.
        CHECK(!r2d_moe_complete_run("gfx1031", 2, n, k, n, k, m, 12288, parts, e, 6, sorted, skip, 128, dtype));
        CHECK(!r2d_moe_complete_run("gfx1030", 4, n, k, n, k, m, 12288, parts, e, 6, sorted, skip, 128, dtype));
        CHECK(!r2d_moe_complete_run("gfx1030", 2, n, k, n, k, m, 12287, parts, e, 6, sorted, skip, 128, dtype));
        CHECK(!r2d_moe_complete_run("gfx1030", 2, n, k, n, k, m, 12288, parts, e, 5, sorted, skip, 128, dtype));
        CHECK(!r2d_moe_complete_run("gfx1030", 2, n, k, n, k, m, 12288, parts, e, 6, sorted, skip, 256, dtype));
        CHECK(!r2d_moe_complete_run("gfx1030", 2, n, k, n, k, m, 12288, parts, e, 6, sorted, skip, 128, 0x42310036u));
    }
    CHECK_EQ(selected, 38);
}

RAD_TEST_MAIN()
