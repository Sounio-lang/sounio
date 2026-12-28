#include <array>
#include <cstdint>
#include <iostream>
#include <string_view>

using Count = std::uint64_t;

int main() {
    constexpr Count hidden = 4096, inter = 12288, vocab = 151936;
    constexpr Count layers = 36, q_heads = 32, kv_heads = 8, head = 128;
    constexpr Count warp_threads = 32;
    constexpr Count prompt = 19, output = 8, decode = output - 1;
    constexpr Count positions = prompt + decode;
    constexpr std::array widths{8, 8, 3};
    constexpr std::array projections{
        q_heads * head * hidden, kv_heads * head * hidden,
        kv_heads * head * hidden, hidden * q_heads * head,
        inter * hidden, inter * hidden, hidden * inter
    };
    Count layer_linear = 0;
    for (const auto projection : projections) layer_linear += projection;
    const Count matrix = layers * layer_linear;
    const Count lm_head = vocab * hidden;
    const Count gemv = decode * matrix + output * lm_head;
    const Count gemm = prompt * matrix;
    const Count rms = (2 * layers * prompt + 1 + decode) * hidden;
    const Count add_rms = 2 * layers * decode * hidden;
    const Count qk = positions * layers * (q_heads + kv_heads) * head;
    const Count swiglu = positions * layers * inter;
    const Count scores = layers * q_heads * (positions * (positions + 1) / 2);
    const Count updates = scores - layers * q_heads * positions;
    const Count dot = scores * head;
    // Site 34 scales the score once per thread and key after the dot loop.
    const Count score_mul = scores * warp_threads;
    const Count exp_calls = swiglu + updates * warp_threads;
    const Count fixed_fma = gemv + gemm + rms + add_rms + qk + dot + updates * head;
    const Count fixed_mul = 2 * (rms + add_rms) + 4 * qk + swiglu + score_mul;

    const auto print = [](std::string_view name, Count count) {
        std::cout << name << '\t' << count << '\n';
    };
    print("matrix_elements_per_position", matrix);
    print("lm_head_elements", lm_head);
    print("gemv_fma", gemv);
    print("gemv_fma_per_vector_site", gemv / 4);
    print("gemv_fma_per_scalar_site", 0);
    print("gemm_fma", gemm);
    for (int token = 0; token < 8; ++token) {
        Count chunks = 0;
        for (const auto width : widths) chunks += token < width;
        std::cout << "gemm_fma_per_bulk_site_token_" << token << '\t'
                  << chunks * matrix / 4 << '\n';
    }
    print("rmsnorm_per_site", rms);
    print("add_accum_rmsnorm_per_active_site", add_rms);
    print("qk_norm_fma", qk);
    print("qk_norm_per_mul_site", qk / 2);
    print("swiglu_mul", swiglu);
    print("gqa_dot_fma", dot);
    print("gqa_score_mul", score_mul);
    print("gqa_update_fma_combined", updates * head);
    print("gqa_postfirst_thread_keys", updates * warp_threads);
    print("gqa_output_mul_max", positions * layers * q_heads * head);
    print("exp_calls_max_active_per_site", exp_calls);
    print("fma_fixed_contribution", fixed_fma);
    print("mul_fixed_contribution", fixed_mul);
}
