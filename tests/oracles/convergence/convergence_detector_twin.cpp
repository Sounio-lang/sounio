// tests/oracles/convergence/convergence_detector_twin.cpp
// Independent C++23 oracle for Pillar V (Executable Convergence Detector).
// Must match tools/convergence/convergence_detector.sio output byte-for-byte.

#include <array>
#include <cstdint>
#include <iostream>

namespace {

constexpr int64_t ROLE_DETECTOR = 0;
constexpr int64_t ROLE_PROVER = 1;
constexpr int64_t ROLE_LLM_REVIEW_ONLY = 2;

constexpr int64_t TIER_GARDEN = 0;
constexpr int64_t TIER_HYPOTHESIS = 1;
constexpr int64_t TIER_WITNESSED_ISO = 2;

int64_t promote_tier(int64_t role, int64_t has_witness, int64_t claimed) {
    if (claimed == TIER_GARDEN) return TIER_GARDEN;
    if (role == ROLE_PROVER && has_witness == 1 && claimed == TIER_WITNESSED_ISO) {
        return TIER_WITNESSED_ISO;
    }
    return TIER_HYPOTHESIS;
}

int32_t cd_sigma(int32_t a, int32_t b, int32_t bits) {
    if (a == 0 || b == 0) return 1;
    if (bits <= 1) return -1;
    const int32_t half = 1 << (bits - 1);
    const int32_t a_hi = (a >= half) ? 1 : 0;
    const int32_t b_hi = (b >= half) ? 1 : 0;
    const int32_t a_lo = a & (half - 1);
    const int32_t b_lo = b & (half - 1);
    if (a_hi == 0 && b_hi == 0) return cd_sigma(a_lo, b_lo, bits - 1);
    if (a_hi == 0 && b_hi == 1) return cd_sigma(b_lo, a_lo, bits - 1);
    if (a_hi == 1 && b_hi == 0) {
        if (b_lo == 0) return cd_sigma(a_lo, 0, bits - 1);
        return -cd_sigma(a_lo, b_lo, bits - 1);
    }
    if (b_lo == 0) return -cd_sigma(0, a_lo, bits - 1);
    return cd_sigma(b_lo, a_lo, bits - 1);
}

int32_t zd_edge_pred(int32_t i, int32_t j, int32_t bits) {
    const int32_t dim = 1 << bits;
    if (i < 1 || j <= i || j >= dim) return 0;
    const int32_t ell = i ^ j;
    for (int32_t k = 1; k < dim; ++k) {
        if (k != i && k != j && k != ell) {
            const int32_t p = cd_sigma(i, k, bits) * cd_sigma(j, k, bits) *
                              cd_sigma(i, k ^ ell, bits) * cd_sigma(j, k ^ ell, bits);
            if (p == 1) return 1;
        }
    }
    return 0;
}

std::size_t eidx(int32_t n, int32_t i, int32_t j) {
    return static_cast<std::size_t>(i * n + j);
}

int32_t gf2_incidence_rank16(const std::array<int32_t, 256>& adj) {
    std::array<int64_t, 16> rows{};
    int32_t col = 0;
    for (int32_t i = 1; i < 16; ++i) {
        for (int32_t j = i + 1; j < 16; ++j) {
            if (adj[eidx(16, i, j)] == 1) {
                if (col < 62) {
                    const int64_t bit = int64_t{1} << col;
                    rows[static_cast<std::size_t>(i)] ^= bit;
                    rows[static_cast<std::size_t>(j)] ^= bit;
                }
                ++col;
            }
        }
    }
    int32_t rank = 0;
    for (int32_t c = 0; c < col && c < 62 && rank < 16; ++c) {
        const int64_t mask = int64_t{1} << c;
        int32_t pivot = -1;
        for (int32_t r = rank; r < 16; ++r) {
            if ((rows[static_cast<std::size_t>(r)] & mask) != 0) {
                pivot = r;
                break;
            }
        }
        if (pivot >= 0) {
            std::swap(rows[static_cast<std::size_t>(rank)],
                      rows[static_cast<std::size_t>(pivot)]);
            for (int32_t r2 = 0; r2 < 16; ++r2) {
                if (r2 != rank && (rows[static_cast<std::size_t>(r2)] & mask) != 0) {
                    rows[static_cast<std::size_t>(r2)] ^= rows[static_cast<std::size_t>(rank)];
                }
            }
            ++rank;
        }
    }
    return rank;
}

std::array<int32_t, 8> graph16_stats(const std::array<int32_t, 256>& adj) {
    int32_t active = 0, isolated = 0, edges = 0, min_deg = 999, max_deg = 0;
    for (int32_t v = 1; v < 16; ++v) {
        int32_t deg = 0;
        for (int32_t u = 1; u < 16; ++u) {
            if (adj[eidx(16, v, u)] == 1) {
                ++deg;
                if (u > v) ++edges;
            }
        }
        if (deg == 0) {
            ++isolated;
        } else {
            ++active;
            if (deg < min_deg) min_deg = deg;
            if (deg > max_deg) max_deg = deg;
        }
    }
    if (active == 0) min_deg = 0;
    int32_t triangles = 0;
    for (int32_t i = 1; i < 16; ++i) {
        for (int32_t j = i + 1; j < 16; ++j) {
            if (adj[eidx(16, i, j)] == 1) {
                for (int32_t k = j + 1; k < 16; ++k) {
                    if (adj[eidx(16, j, k)] == 1 && adj[eidx(16, i, k)] == 1) ++triangles;
                }
            }
        }
    }
    int32_t c4_twice = 0;
    for (int32_t a = 1; a < 16; ++a) {
        for (int32_t b = a + 1; b < 16; ++b) {
            for (int32_t c = 1; c < 16; ++c) {
                if (c != a && c != b && adj[eidx(16, a, c)] == 1 && adj[eidx(16, b, c)] == 1) {
                    for (int32_t d = c + 1; d < 16; ++d) {
                        if (d != a && d != b && adj[eidx(16, a, d)] == 1 && adj[eidx(16, b, d)] == 1) {
                            ++c4_twice;
                        }
                    }
                }
            }
        }
    }
    const int32_t rank = gf2_incidence_rank16(adj);
    return {active, isolated, edges, min_deg, max_deg, triangles, c4_twice / 2, rank};
}

int32_t find_unique_non_neighbor(const std::array<int32_t, 256>& adj, int32_t v, int32_t iso) {
    int32_t found = -1, count = 0;
    for (int32_t u = 1; u < 16; ++u) {
        if (u != v && u != iso && adj[eidx(16, v, u)] == 0) {
            int32_t shared = 0;
            for (int32_t w = 1; w < 16; ++w) {
                if (adj[eidx(16, v, w)] == 1 && adj[eidx(16, u, w)] == 1) ++shared;
            }
            if (shared == 0) {
                found = u;
                ++count;
            }
        }
    }
    return (count == 1) ? found : -1;
}

int32_t recover_crown_bijection(const std::array<int32_t, 256>& zd,
                                const std::array<int32_t, 256>& cr) {
    std::array<int32_t, 16> mapping{};
    mapping.fill(-1);
    mapping[0] = 0;
    int32_t zd_iso = -1, cr_iso = -1;
    for (int32_t v = 1; v < 16; ++v) {
        int32_t zd_d = 0, cr_d = 0;
        for (int32_t u = 1; u < 16; ++u) {
            zd_d += zd[eidx(16, v, u)];
            cr_d += cr[eidx(16, v, u)];
        }
        if (zd_d == 0) zd_iso = v;
        if (cr_d == 0) cr_iso = v;
    }
    if (zd_iso < 0 || cr_iso < 0) return 0;
    mapping[static_cast<std::size_t>(zd_iso)] = cr_iso;
    int32_t z0 = -1, c0 = -1;
    for (int32_t v = 1; v < 16; ++v) {
        if (z0 < 0 && v != zd_iso) z0 = v;
        if (c0 < 0 && v != cr_iso) c0 = v;
    }
    const int32_t z0_mate = find_unique_non_neighbor(zd, z0, zd_iso);
    const int32_t c0_mate = find_unique_non_neighbor(cr, c0, cr_iso);
    if (z0_mate < 0 || c0_mate < 0) return 0;
    mapping[static_cast<std::size_t>(z0)] = c0;
    mapping[static_cast<std::size_t>(z0_mate)] = c0_mate;
    std::array<int32_t, 6> z_nbrs{}, c_nbrs{};
    int32_t zn = 0, cn = 0;
    for (int32_t v = 1; v < 16; ++v) {
        if (zd[eidx(16, z0_mate, v)] == 1 && zn < 6) z_nbrs[static_cast<std::size_t>(zn++)] = v;
        if (cr[eidx(16, c0_mate, v)] == 1 && cn < 6) c_nbrs[static_cast<std::size_t>(cn++)] = v;
    }
    if (zn != 6 || cn != 6) return 0;
    for (int32_t idx = 0; idx < 6; ++idx) {
        const int32_t zu = z_nbrs[static_cast<std::size_t>(idx)];
        const int32_t cu = c_nbrs[static_cast<std::size_t>(idx)];
        const int32_t zum = find_unique_non_neighbor(zd, zu, zd_iso);
        const int32_t cum = find_unique_non_neighbor(cr, cu, cr_iso);
        if (zum < 0 || cum < 0) return 0;
        mapping[static_cast<std::size_t>(zu)] = cu;
        mapping[static_cast<std::size_t>(zum)] = cum;
    }
    std::array<int32_t, 16> seen{};
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t m = mapping[static_cast<std::size_t>(i)];
        if (m < 0 || m >= 16 || seen[static_cast<std::size_t>(m)] != 0) return 0;
        seen[static_cast<std::size_t>(m)] = 1;
    }
    for (int32_t i = 0; i < 16; ++i) {
        for (int32_t j = 0; j < 16; ++j) {
            if (zd[eidx(16, i, j)] != cr[eidx(16, mapping[static_cast<std::size_t>(i)],
                                                 mapping[static_cast<std::size_t>(j)])]) {
                return 0;
            }
        }
    }
    return 1;
}

int64_t fnv1a_step(int64_t h, int64_t x) {
    constexpr int64_t modp = 4294967291LL;
    constexpr int64_t mult = 1315423911LL;
    return ((h % modp) * mult + (x & 65535LL)) % modp;
}

}  // namespace

int main() {
    std::array<int32_t, 256> zd4{};
    std::array<int32_t, 256> cr4{};
    std::array<int32_t, 1024> zd5{};

    for (int32_t i = 1; i < 16; ++i) {
        for (int32_t j = i + 1; j < 16; ++j) {
            if (zd_edge_pred(i, j, 4) == 1) {
                zd4[eidx(16, i, j)] = 1;
                zd4[eidx(16, j, i)] = 1;
            }
        }
    }
    constexpr std::array<int32_t, 16> perm = {
        0, 11, 14, 10, 15, 9, 13, 12, 3, 7, 1, 6, 4, 8, 5, 2
    };
    for (int32_t a = 1; a <= 7; ++a) {
        for (int32_t b = 1; b <= 7; ++b) {
            if (a != b) {
                const int32_t u = perm[static_cast<std::size_t>(a)];
                const int32_t v = perm[static_cast<std::size_t>(8 + b)];
                cr4[eidx(16, u, v)] = 1;
                cr4[eidx(16, v, u)] = 1;
            }
        }
    }
    const auto zd_st = graph16_stats(zd4);
    const auto cr_st = graph16_stats(cr4);

    const int64_t blind_collision = (zd_st == cr_st) ? 1 : 0;
    const int64_t blind_tier = (blind_collision == 1)
        ? promote_tier(ROLE_DETECTOR, 0, TIER_WITNESSED_ISO)
        : TIER_GARDEN;
    const int64_t llm_tier = promote_tier(ROLE_LLM_REVIEW_ONLY, 1, TIER_WITNESSED_ISO);
    const int64_t no_wit_tier = promote_tier(ROLE_PROVER, 0, TIER_WITNESSED_ISO);
    const int32_t bij_ok = recover_crown_bijection(zd4, cr4);
    const int64_t proved_tier = promote_tier(ROLE_PROVER, bij_ok, TIER_WITNESSED_ISO);

    auto sab4 = zd4;
    sab4[eidx(16, 1, 10)] = 0;
    sab4[eidx(16, 10, 1)] = 0;
    const auto sab_st = graph16_stats(sab4);
    const int64_t sab_collision = (sab_st == cr_st) ? 1 : 0;

    for (int32_t i = 1; i < 32; ++i) {
        for (int32_t j = i + 1; j < 32; ++j) {
            if (zd_edge_pred(i, j, 5) == 1) {
                zd5[eidx(32, i, j)] = 1;
                zd5[eidx(32, j, i)] = 1;
            }
        }
    }
    int32_t zd5_edges = 0, zd5_tris = 0;
    for (int32_t i = 1; i < 32; ++i) {
        for (int32_t j = i + 1; j < 32; ++j) {
            if (zd5[eidx(32, i, j)] == 1) {
                ++zd5_edges;
                for (int32_t m = j + 1; m < 32; ++m) {
                    if (zd5[eidx(32, j, m)] == 1 && zd5[eidx(32, i, m)] == 1) ++zd5_tris;
                }
            }
        }
    }
    const int32_t w2_11_26 =
        (zd5[eidx(32, 2, 11)] == 1 && zd5[eidx(32, 2, 26)] == 1 && zd5[eidx(32, 11, 26)] == 1)
            ? 1 : 0;

    int32_t oct_assoc_fails = 0, oct_alt_fails = 0;
    for (int32_t a = 1; a < 8; ++a) {
        for (int32_t b = 1; b < 8; ++b) {
            for (int32_t c = 1; c < 8; ++c) {
                const int32_t s_l = cd_sigma(a, b, 3) * cd_sigma(a ^ b, c, 3);
                const int32_t s_r = cd_sigma(b, c, 3) * cd_sigma(a, b ^ c, 3);
                if (s_l != s_r) {
                    ++oct_assoc_fails;
                    if (a == b || b == c) ++oct_alt_fails;
                }
            }
        }
    }
    const int64_t s0 = 100, d1 = 400, d2 = 900;
    const int64_t ab1 = (s0 * 750) / 1000 + d1 - (s0 * d1) / 5000;
    const int64_t ab2 = (ab1 * 750) / 1000 + d2 - (ab1 * d2) / 5000;
    const int64_t ba1 = (s0 * 750) / 1000 + d2 - (s0 * d2) / 5000;
    const int64_t ba2 = (ba1 * 750) / 1000 + d1 - (ba1 * d1) / 5000;
    const int64_t ddi_order_diff = (ab2 != ba2) ? 1 : 0;
    const int64_t c_x = 500, c_y = 300;
    const int64_t aa1 = (s0 * 750) / 1000 + c_x - (s0 * c_x) / 5000;
    const int64_t aa2 = (aa1 * 750) / 1000 + c_x - (aa1 * c_x) / 5000;
    const int64_t left_alt_lhs = (aa2 * 750) / 1000 + c_y - (aa2 * c_y) / 5000;
    const int64_t dbl_x = c_x + c_x;
    const int64_t s_dbl = (s0 * 750) / 1000 + dbl_x - (s0 * dbl_x) / 5000;
    const int64_t left_alt_rhs = (s_dbl * 750) / 1000 + c_y - (s_dbl * c_y) / 5000;
    const int64_t ddi_alt_fails = (left_alt_lhs != left_alt_rhs) ? 1 : 0;
    const int64_t cross_domain_refused = (oct_alt_fails != ddi_alt_fails) ? 1 : 0;

    int64_t h = 2166136261LL;
    for (std::size_t k = 0; k < 8; ++k) {
        h = fnv1a_step(h, zd_st[k]);
        h = fnv1a_step(h, cr_st[k]);
    }
    h = fnv1a_step(h, sab_st[2]);
    h = fnv1a_step(h, zd5_edges);
    h = fnv1a_step(h, zd5_tris);
    h = fnv1a_step(h, oct_assoc_fails);
    h = fnv1a_step(h, oct_alt_fails);
    h = fnv1a_step(h, ddi_alt_fails);

    std::cout << "ZD4_ACTIVE=" << zd_st[0] << "\n";
    std::cout << "ZD4_ISOLATED=" << zd_st[1] << "\n";
    std::cout << "ZD4_EDGES=" << zd_st[2] << "\n";
    std::cout << "ZD4_MIN_DEG=" << zd_st[3] << "\n";
    std::cout << "ZD4_MAX_DEG=" << zd_st[4] << "\n";
    std::cout << "ZD4_TRIANGLES=" << zd_st[5] << "\n";
    std::cout << "ZD4_FOUR_CYCLES=" << zd_st[6] << "\n";
    std::cout << "ZD4_CODE_N=" << zd_st[2] << "\n";
    std::cout << "ZD4_CODE_K=" << (zd_st[2] - zd_st[7]) << "\n";
    std::cout << "ZD4_CODE_D=" << ((zd_st[5] == 0) ? 4 : 3) << "\n";

    std::cout << "CROWN_ACTIVE=" << cr_st[0] << "\n";
    std::cout << "CROWN_ISOLATED=" << cr_st[1] << "\n";
    std::cout << "CROWN_EDGES=" << cr_st[2] << "\n";
    std::cout << "CROWN_MIN_DEG=" << cr_st[3] << "\n";
    std::cout << "CROWN_MAX_DEG=" << cr_st[4] << "\n";
    std::cout << "CROWN_TRIANGLES=" << cr_st[5] << "\n";
    std::cout << "CROWN_FOUR_CYCLES=" << cr_st[6] << "\n";
    std::cout << "CROWN_CODE_N=" << cr_st[2] << "\n";
    std::cout << "CROWN_CODE_K=" << (cr_st[2] - cr_st[7]) << "\n";
    std::cout << "CROWN_CODE_D=" << ((cr_st[5] == 0) ? 4 : 3) << "\n";

    std::cout << "BLIND_COLLISION=" << blind_collision << "\n";
    std::cout << "BLIND_TIER=" << blind_tier << "\n";
    std::cout << "LLM_TIER=" << llm_tier << "\n";
    std::cout << "NO_WITNESS_TIER=" << no_wit_tier << "\n";
    std::cout << "BIJECTION_VERIFIED=" << bij_ok << "\n";
    std::cout << "PROVED_TIER=" << proved_tier << "\n";

    std::cout << "SABOTAGE_EDGES=" << sab_st[2] << "\n";
    std::cout << "SABOTAGE_MIN_DEG=" << sab_st[3] << "\n";
    std::cout << "SABOTAGE_COLLISION=" << sab_collision << "\n";

    std::cout << "ZD5_EDGES=" << zd5_edges << "\n";
    std::cout << "ZD5_TRIANGLES=" << zd5_tris << "\n";
    std::cout << "ZD5_WITNESS_2_11_26=" << w2_11_26 << "\n";
    std::cout << "ZD5_DISTANCE=" << ((zd5_tris > 0) ? 3 : 4) << "\n";

    std::cout << "OCT_ASSOC_FAILS=" << oct_assoc_fails << "\n";
    std::cout << "OCT_ALT_FAILS=" << oct_alt_fails << "\n";
    std::cout << "DDI_ORDER_DIFF=" << ddi_order_diff << "\n";
    std::cout << "DDI_ALT_FAILS=" << ddi_alt_fails << "\n";
    std::cout << "CROSS_DOMAIN_ORBIT_REFUSED=" << cross_domain_refused << "\n";
    std::cout << "DIGEST=" << h << "\n";

    if (blind_collision == 1 &&
        blind_tier == TIER_HYPOTHESIS &&
        llm_tier == TIER_HYPOTHESIS &&
        no_wit_tier == TIER_HYPOTHESIS &&
        bij_ok == 1 &&
        proved_tier == TIER_WITNESSED_ISO &&
        sab_collision == 0 &&
        zd5_edges == 294 &&
        zd5_tris == 1092 &&
        w2_11_26 == 1 &&
        oct_alt_fails == 0 &&
        ddi_order_diff == 1 &&
        ddi_alt_fails == 1 &&
        cross_domain_refused == 1) {
        std::cout << "CONVERGENCE_DETECTOR PASS\n";
        return 0;
    }
    std::cout << "CONVERGENCE_DETECTOR FAIL\n";
    return 1;
}
