// Standalone C++23 rendering of qwen3_fill_rope_table at 6fb4dc18.
// Compile without fast math and with -ffp-contract=off.
#if 0 // Verbatim native source, syntax translated below.
pub fn qwen3_fill_rope_table(dst_ptr: i64, max_seq_cap: i64, head_dim: i64, rope_theta: f64) -> bool with Mut, Div, Panic {
    if dst_ptr == 0 || max_seq_cap <= 0 || head_dim < 2 { return false }
    let hdim = head_dim / 2
    var rp: i64 = 0
    while rp < max_seq_cap {
        let p_f = rp as f64
        let base_p = rp * head_dim
        var j: i64 = 0
        while j < hdim {
            let exp_v = -((2 * j) as f64) / (head_dim as f64)
            let freq = pow(rope_theta, exp_v)
            let ang = p_f * freq
            let _wc = ptr_write_u32_le(dst_ptr, (base_p + j) * 4, f64_to_f32_bits_ftz(cos(ang)))
            let _ws = ptr_write_u32_le(dst_ptr, (base_p + hdim + j) * 4, f64_to_f32_bits_ftz(sin(ang)))
            j = j + 1
        }
        rp = rp + 1
    }
    true
}
#endif
// The SHA-256 implementation below is from tools/pireus/material_sha256.hpp.

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace pireus::material {

class Sha256 {
  public:
    Sha256() = default;

    void update(const std::uint8_t* data, std::size_t size) {
        bit_count_ += static_cast<std::uint64_t>(size) * 8U;
        while (size > 0) {
            const std::size_t room = block_.size() - block_size_;
            const std::size_t take = size < room ? size : room;
            for (std::size_t i = 0; i < take; ++i) {
                block_[block_size_ + i] = data[i];
            }
            block_size_ += take;
            data += take;
            size -= take;
            if (block_size_ == block_.size()) {
                compress(block_.data());
                block_size_ = 0;
            }
        }
    }

    void update_i64_be(std::int64_t value) {
        std::array<std::uint8_t, 8> bytes{};
        const std::uint64_t bits = static_cast<std::uint64_t>(value);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::uint8_t>(bits >> (56U - i * 8U));
        }
        update(bytes.data(), bytes.size());
    }

    std::array<std::uint32_t, 8> finish() const {
        Sha256 copy = *this;
        const std::uint64_t message_bits = copy.bit_count_;
        const std::uint8_t marker = 0x80U;
        copy.update(&marker, 1);
        const std::uint8_t zero = 0;
        while (copy.block_size_ != 56) {
            copy.update(&zero, 1);
        }
        std::array<std::uint8_t, 8> length{};
        for (std::size_t i = 0; i < length.size(); ++i) {
            length[i] = static_cast<std::uint8_t>(
                message_bits >> (56U - i * 8U));
        }
        copy.update(length.data(), length.size());
        return copy.state_;
    }

  private:
    static constexpr std::array<std::uint32_t, 64> kRound = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    };

    static constexpr std::uint32_t rotate_right(std::uint32_t value,
                                                 unsigned count) {
        return (value >> count) | (value << (32U - count));
    }

    static std::uint32_t load_be(const std::uint8_t* bytes) {
        return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
            (static_cast<std::uint32_t>(bytes[1]) << 16U) |
            (static_cast<std::uint32_t>(bytes[2]) << 8U) |
            static_cast<std::uint32_t>(bytes[3]);
    }

    void compress(const std::uint8_t* bytes) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t i = 0; i < 16; ++i) {
            words[i] = load_be(bytes + i * 4);
        }
        for (std::size_t i = 16; i < words.size(); ++i) {
            const std::uint32_t s0 = rotate_right(words[i - 15], 7) ^
                rotate_right(words[i - 15], 18) ^ (words[i - 15] >> 3U);
            const std::uint32_t s1 = rotate_right(words[i - 2], 17) ^
                rotate_right(words[i - 2], 19) ^ (words[i - 2] >> 10U);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t i = 0; i < words.size(); ++i) {
            const std::uint32_t sum1 = rotate_right(e, 6) ^
                rotate_right(e, 11) ^ rotate_right(e, 25);
            const std::uint32_t choice = (e & f) ^ ((~e) & g);
            const std::uint32_t temporary1 =
                h + sum1 + choice + kRound[i] + words[i];
            const std::uint32_t sum0 = rotate_right(a, 2) ^
                rotate_right(a, 13) ^ rotate_right(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temporary2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temporary1;
            d = c;
            c = b;
            b = a;
            a = temporary1 + temporary2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_ = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<std::uint8_t, 64> block_{};
    std::uint64_t bit_count_ = 0;
    std::size_t block_size_ = 0;
};

inline std::string digest_words(const std::array<std::uint32_t, 8>& words) {
    std::ostringstream output;
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (i != 0) {
            output << ':';
        }
        output << static_cast<std::uint64_t>(words[i]);
    }
    return output.str();
}

inline std::string digest_hex(const std::array<std::uint32_t, 8>& words) {
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint32_t word : words) {
        output << std::setw(8) << word;
    }
    return output.str();
}

}  // namespace pireus::material

#include <bit>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
static_assert(std::numeric_limits<double>::digits==53 && std::numeric_limits<float>::digits==24);

namespace rope {
// math::pure, specialized to finite positive theta and the table's angle range.
constexpr double pi=3.14159265358979323846, two_pi=6.28318530717958647692;
double ln_core(double x) {
    double m=x;
    int e_val=0;
    while (m>=2.0) { m=m/2.0; ++e_val; }
    while (m<0.5) { m=m*2.0; --e_val; }
    const double t=(m-1.0)/(m+1.0), t2=t*t;
    double sum=t,term=t;
    for (int k=1;k<30;++k) {
        term=term*t2;
        sum=sum+term/double(2*k+1);
    }
    return 2.0*sum+double(e_val)*0.6931471805599453;
}
double exp_pow2(int m) {
    // On this domain |m| <= 11. These products are exact powers of two.
    unsigned n=m<0 ? -m : m;
    double f=1;
    while (n--) f*=2;
    return m<0 ? 1.0/f : f;
}
double exp(double x) {
    const double q=x*1.4426950408889634;
    const int k=int(q>=0 ? q+0.5 : q-0.5);
    const double kf=k;
    const double r=(x-kf*6.93147180369123816490e-01)-kf*1.90821492927058770002e-10;
    const double a0 = r * 1.6059043836821613e-10;
    const double a1 = 2.0876756987868100e-09 + r * a0;
    const double a2 = 2.5052108385441720e-08 + r * a1;
    const double a3 = 2.7557319223985888e-07 + r * a2;
    const double a4 = 2.7557319223985893e-06 + r * a3;
    const double a5 = 2.4801587301587302e-05 + r * a4;
    const double a6 = 1.9841269841269841e-04 + r * a5;
    const double a7 = 1.3888888888888889e-03 + r * a6;
    const double a8 = 8.3333333333333332e-03 + r * a7;
    const double a9 = 4.1666666666666664e-02 + r * a8;
    const double a10 = 1.6666666666666666e-01 + r * a9;
    const double a11 = 0.5 + r * a10;
    const double a12 = 1.0 + r * a11;
    const double p = 1.0 + r * a12;
    const int k1=k/2;
    return p*exp_pow2(k1)*exp_pow2(k-k1);
}
double pow(double x,double n) {
    if (n==0.0) return 1.0;
    return exp(n*ln_core(x));
}
double cos(double x) {
    double a=x;
    while (a>=two_pi) a=a-two_pi;
    while (a<0.0) a=a+two_pi;
    if (a>pi) a=a-two_pi;
    const double a2=a*a;
    double sum=1.0,term=1.0;
    for (int n=1;n<15;++n) {
        term=0.0-term*a2/double((2*n-1)*2*n);
        sum=sum+term;
    }
    return sum;
}
double sin(double x) {
    double a=x;
    while (a>pi) a=a-two_pi;
    while (a<0.0-pi) a=a+two_pi;
    const double a2=a*a;
    double sum=a,term=a;
    for (int n=1;n<15;++n) {
        term=(0.0-term)*a2/double((2*n)*(2*n+1));
        sum=sum+term;
    }
    return sum;
}
using Bytes=std::vector<std::uint8_t>;
void write_word(Bytes& dst,int index,double value) {
    auto b=std::bit_cast<std::uint32_t>(float(value));
    if (((b>>23)&255)==0) b&=0x80000000;
    for (int i=0;i<4;++i) dst[4*index+i]=std::uint8_t(b>>(8*i));
}
Bytes table(int max_seq_cap,int head_dim,double rope_theta) {
    Bytes dst(max_seq_cap*head_dim*4);
    const int hdim=head_dim/2;
    for (int rp=0;rp<max_seq_cap;++rp) {
        const double p_f=double(rp);
        const int base_p=rp*head_dim;
        for (int j=0;j<hdim;++j) {
            const double exp_v=-double(2*j)/double(head_dim);
            const double freq=pow(rope_theta,exp_v);
            const double ang=p_f*freq;
            write_word(dst,base_p+j,cos(ang));
            write_word(dst,base_p+hdim+j,sin(ang));
        }
    }
    return dst;
}
void save(const char* path,const Bytes& bytes,std::size_t size) {
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),size);
    out.close();
    if (!out) throw std::runtime_error(path);
    pireus::material::Sha256 sha;
    sha.update(bytes.data(),size);
    std::cout << pireus::material::digest_hex(sha.finish()) << "  " << path << '\n';
}
}
int main() {
    const auto bytes=rope::table(512,128,1000000.0);
    rope::save("rotary-full.bin",bytes,bytes.size());
    rope::save("rotary-used.bin",bytes,157*128*4);
}
