// tests/oracles/metrology/metrological_compilation_arena_twin.cpp
// Independent C++23 oracle for Pillar X (Metrological Compilation Arena).
// Must match demos/year2_wave3_pillars/metrological_compilation_arena.sio byte-for-byte.

#include <cstdint>
#include <iostream>

int main() {
    constexpr int64_t c_r = 3, c_h = 4, u_cal = 20, u_r = 10, u_h = 10;
    constexpr int64_t point_est = c_r * 100 + c_h * 175;
    constexpr int64_t var_r = u_cal * u_cal + u_r * u_r;
    constexpr int64_t var_h = u_cal * u_cal + u_h * u_h;
    constexpr int64_t var_omitted = c_r * c_r * var_r + c_h * c_h * var_h;
    constexpr int64_t cov_cross = 2 * c_r * c_h * u_cal * u_cal;
    constexpr int64_t var_full = var_omitted + cov_cross;
    constexpr int64_t margin_sq = 125 * 125;

    constexpr int64_t omitted_accepts = (var_omitted <= margin_sq) ? 1 : 0;
    constexpr int64_t sounio_accepts = (var_full <= margin_sq) ? 1 : 0;
    constexpr int64_t gate_flipped = (omitted_accepts == 1 && sounio_accepts == 0) ? 1 : 0;

    constexpr int64_t self_diff_var = 0;
    constexpr int64_t ind_diff_var = 2 * 10 * 10;
    constexpr int64_t interval_self_hw = 20;
    constexpr int64_t u_stat = 5;
    constexpr int64_t gum1_stat_var = 0;
    constexpr int64_t exact_stat_var = 2 * u_stat * u_stat * u_stat * u_stat;
    constexpr int64_t aliased_seed_var = 0;
    constexpr int64_t aliased_collapses = (aliased_seed_var == 0 && ind_diff_var == 200) ? 1 : 0;

    std::cout << "PBPK_POINT_EST=" << point_est << "\n";
    std::cout << "PBPK_VAR_OMITTED=" << var_omitted << "\n";
    std::cout << "PBPK_COV_CROSS=" << cov_cross << "\n";
    std::cout << "PBPK_VAR_FULL=" << var_full << "\n";
    std::cout << "PBPK_MARGIN_SQ=" << margin_sq << "\n";
    std::cout << "OMITTED_ACCEPTS=" << omitted_accepts << "\n";
    std::cout << "SOUNIO_ACCEPTS=" << sounio_accepts << "\n";
    std::cout << "GATE_FLIPPED_BY_COVARIANCE=" << gate_flipped << "\n";
    std::cout << "SELF_DIFF_VAR=" << self_diff_var << "\n";
    std::cout << "IND_DIFF_VAR=" << ind_diff_var << "\n";
    std::cout << "INTERVAL_SELF_HALF_WIDTH=" << interval_self_hw << "\n";
    std::cout << "GUM1_STATIONARY_VAR=" << gum1_stat_var << "\n";
    std::cout << "EXACT_STATIONARY_VAR=" << exact_stat_var << "\n";
    std::cout << "ALIASED_SEED_VAR=" << aliased_seed_var << "\n";
    std::cout << "ALIASED_COLLAPSES=" << aliased_collapses << "\n";

    if (point_est == 1000 && var_omitted == 12500 && cov_cross == 9600 &&
        var_full == 22100 && gate_flipped == 1 && exact_stat_var == 1250) {
        std::cout << "METROLOGICAL_ARENA PASS\n";
        return 0;
    }
    std::cout << "METROLOGICAL_ARENA FAIL\n";
    return 1;
}
