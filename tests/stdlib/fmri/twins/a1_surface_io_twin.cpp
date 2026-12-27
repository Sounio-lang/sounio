// Independent C++23 twin of stdlib/fmri/surface_io.sio (L11/A1).
// Shares no code and, where it matters, no algorithm: substring XML scan,
// table-driven inflate, regression by raw normal equations in long double.
//   twin func  <gii> <json> <first_s> <sounio.f64> <sounio.log>
//   twin annot <annot> <sounio.f64> <sounio.log>
//   twin fixtures <dir>        writes the synthetic fixtures (stored deflate blocks)
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
using Bytes = std::vector<std::uint8_t>;
using std::string;
using std::string_view;
[[noreturn]] static void die(const string &m) { throw std::runtime_error(m); }
static string slurp(const string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    die("open " + p);
  return {std::istreambuf_iterator<char>(f), {}};
}
static string logval(const string &log, const string &key) {
  auto p = log.find(key + "=");
  if (p == string::npos)
    die("log lacks " + key);
  p += key.size() + 1;
  return log.substr(p, log.find('\n', p) - p);
}

// ---- SHA-256 (FIPS 180-4)
static string sha256(const Bytes &in) {
  static const auto K = [] { // fractional parts of cube roots, derived instead of typed
    std::array<std::uint32_t, 64> k{};
    int n = 0;
    for (unsigned p = 2; n < 64; ++p) {
      bool prime = true;
      for (unsigned d = 2; d * d <= p; ++d)
        if (p % d == 0)
          prime = false;
      if (prime) {
        long double c = cbrtl((long double)p);
        k[n++] = (std::uint32_t)((c - floorl(c)) * 4294967296.0L);
      }
    }
    return k;
  }();
  std::array<std::uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  Bytes m = in;
  std::uint64_t bits = in.size() * 8ULL;
  m.push_back(0x80);
  while (m.size() % 64 != 56)
    m.push_back(0);
  for (int i = 7; i >= 0; --i)
    m.push_back((std::uint8_t)(bits >> (8 * i)));
  for (std::size_t o = 0; o < m.size(); o += 64) {
    std::array<std::uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t)m[o + 4 * i] << 24 | (std::uint32_t)m[o + 4 * i + 1] << 16 |
             (std::uint32_t)m[o + 4 * i + 2] << 8 | m[o + 4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + w[i - 7] + (std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
             (std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
    auto s = h;
    for (int i = 0; i < 64; ++i) {
      auto t1 = s[7] + (std::rotr(s[4], 6) ^ std::rotr(s[4], 11) ^ std::rotr(s[4], 25)) +
                ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i];
      auto t2 = (std::rotr(s[0], 2) ^ std::rotr(s[0], 13) ^ std::rotr(s[0], 22)) +
                ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
      s = {t1 + t2, s[0], s[1], s[2], s[3] + t1, s[4], s[5], s[6]};
    }
    for (int i = 0; i < 8; ++i)
      h[i] += s[i];
  }
  string r;
  char b[9];
  for (auto x : h) {
    std::snprintf(b, 9, "%08x", x);
    r += b;
  }
  return r;
}

// ---- zlib
static std::uint32_t adler(const Bytes &d) {
  std::uint32_t a = 1, b = 0;
  for (auto c : d) {
    a = (a + c) % 65521;
    b = (b + a) % 65521;
  }
  return b << 16 | a;
}
struct Bits {
  const Bytes &d;
  std::size_t pos, end;
  std::uint64_t acc = 0;
  int n = 0;
  unsigned take(int k) {
    while (n < k) {
      if (pos >= end)
        die("deflate truncated");
      acc |= (std::uint64_t)d[pos++] << n;
      n += 8;
    }
    unsigned v = (unsigned)(acc & ((1ULL << k) - 1));
    acc >>= k;
    n -= k;
    return v;
  }
};
struct Huff {
  std::map<std::pair<int, unsigned>, int> t; // (length, code) -> symbol
  explicit Huff(const std::vector<int> &len) {
    unsigned code = 0;
    for (int l = 1; l <= 15; ++l) {
      for (std::size_t s = 0; s < len.size(); ++s)
        if (len[s] == l)
          t[{l, code++}] = (int)s;
      code <<= 1;
    }
    build();
  }
  std::vector<std::pair<short, short>> fast; // 15-bit lookup, bit-reversed
  void build() {
    fast.assign(1 << 15, {-1, 0});
    for (auto &[k, sym] : t) {
      auto [l, c] = k;
      unsigned r = 0;
      for (int i = 0; i < l; ++i)
        r |= ((c >> i) & 1) << (l - 1 - i);
      for (unsigned x = r; x < (1u << 15); x += 1u << l)
        fast[x] = {(short)sym, (short)l};
    }
  }
  int get(Bits &b) const {
    while (b.n < 15 && b.pos < b.end) {
      b.acc |= (std::uint64_t)b.d[b.pos++] << b.n;
      b.n += 8;
    }
    auto [s, l] = fast[b.acc & 0x7fff];
    if (s < 0 || l > b.n)
      die("deflate symbol");
    b.acc >>= l;
    b.n -= l;
    return s;
  }
};
static Bytes unzlib(const Bytes &z) {
  if (z.size() < 6 || (z[0] & 15) != 8 || (z[0] * 256 + z[1]) % 31 || (z[1] & 32))
    die("zlib header");
  Bits b{z, 2, z.size() - 4};
  Bytes out;
  bool last = false;
  while (!last) {
    last = b.take(1);
    unsigned ty = b.take(2);
    if (ty == 3)
      die("deflate block type");
    if (ty == 0) {
      b.take(b.n % 8);
      unsigned l = b.take(16), c = b.take(16);
      if ((l ^ c) != 0xffff)
        die("stored length");
      while (l--)
        out.push_back((std::uint8_t)b.take(8));
      continue;
    }
    std::vector<int> ll, dl;
    if (ty == 1) {
      ll.assign(288, 8);
      std::fill(ll.begin() + 144, ll.begin() + 256, 9);
      std::fill(ll.begin() + 256, ll.begin() + 280, 7);
      dl.assign(30, 5);
    } else {
      int nl = b.take(5) + 257, nd = b.take(5) + 1, nc = b.take(4) + 4;
      std::vector<int> cl(19);
      static const int ord[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
      for (int i = 0; i < nc; ++i)
        cl[ord[i]] = b.take(3);
      Huff ch(cl);
      std::vector<int> all;
      while ((int)all.size() < nl + nd) {
        int s = ch.get(b);
        if (s < 16)
          all.push_back(s);
        else {
          int v = 0, r;
          if (s == 16) {
            if (all.empty())
              die("repeat");
            v = all.back();
            r = 3 + b.take(2);
          } else if (s == 17)
            r = 3 + b.take(3);
          else
            r = 11 + b.take(7);
          all.insert(all.end(), r, v);
        }
      }
      if ((int)all.size() != nl + nd)
        die("code lengths");
      ll.assign(all.begin(), all.begin() + nl);
      dl.assign(all.begin() + nl, all.end());
    }
    Huff L(ll), D(dl);
    for (int s; (s = L.get(b)) != 256;) {
      if (s < 256) {
        out.push_back((std::uint8_t)s);
        continue;
      }
      int i = s - 257, len, e;
      if (i > 28)
        die("length");
      if (i < 8)
        len = 3 + i;
      else if (i == 28)
        len = 258;
      else {
        e = i / 4 - 1;
        len = 3 + ((4 + i % 4) << e) + b.take(e);
      }
      int d = D.get(b);
      if (d > 29)
        die("distance");
      std::size_t dist = d < 4 ? d + 1 : 0;
      if (!dist) {
        e = d / 2 - 1;
        dist = 1 + ((2ull + d % 2) << e) + b.take(e);
      }
      if (dist > out.size())
        die("distance range");
      for (std::size_t p = out.size() - dist; len--; ++p)
        out.push_back(out[p]);
    }
  }
  auto t = z.data() + z.size() - 4;
  if (adler(out) != ((std::uint32_t)t[0] << 24 | (std::uint32_t)t[1] << 16 | (std::uint32_t)t[2] << 8 | t[3]))
    die("adler32");
  return out;
}
static const string_view A64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static Bytes unb64(string_view s) {
  std::array<int, 256> m;
  m.fill(-1);
  for (int i = 0; i < 64; ++i)
    m[(unsigned char)A64[i]] = i;
  Bytes o;
  unsigned acc = 0;
  int n = 0;
  for (unsigned char c : s) {
    if (c == '=' || std::isspace(c))
      continue;
    if (m[c] < 0)
      die("base64");
    acc = acc << 6 | (unsigned)m[c];
    n += 6;
    if (n >= 8) {
      n -= 8;
      o.push_back((std::uint8_t)(acc >> n));
    }
  }
  return o;
}

// ---- readers
struct Mat {
  std::size_t V = 0, T = 0;
  std::vector<double> x;
}; // vertex-major
static string attr(string_view tag, const string &k) {
  auto p = tag.find(k + "=\"");
  if (p == string_view::npos)
    die("attr " + k);
  p += k.size() + 2;
  return string(tag.substr(p, tag.find('"', p) - p));
}
static Mat read_gii(const string &s, std::size_t &nzero) {
  Mat m;
  m.T = std::stoul(attr(string_view(s).substr(s.find("<GIFTI")), "NumberOfDataArrays"));
  std::size_t pos = 0, t = 0;
  nzero = 0;
  while ((pos = s.find("<DataArray", pos)) != string::npos) {
    auto close = s.find("</DataArray>", pos);
    string_view a(s.data() + pos, close - pos);
    for (auto [k, v] : {std::pair{"Intent", "NIFTI_INTENT_TIME_SERIES"},
                        {"DataType", "NIFTI_TYPE_FLOAT32"},
                        {"Encoding", "GZipBase64Binary"},
                        {"Endian", "LittleEndian"},
                        {"Dimensionality", "1"}})
      if (attr(a, k) != v)
        die(string("unsupported ") + k);
    std::size_t V = std::stoul(attr(a, "Dim0"));
    if (!m.V) {
      m.V = V;
      m.x.resize(V * m.T);
    }
    if (V != m.V || t >= m.T)
      die("shape");
    auto n = a.find("TimeStep");
    if (n != string_view::npos) {
      auto v = a.find("<Value>", n) + 7;
      if (a.substr(v, 9) == "<![CDATA[")
        v += 9;
      if (std::strtod(string(a.substr(v, 32)).c_str(), nullptr) == 0.0)
        ++nzero;
    }
    auto d = a.find("<Data>") + 6;
    auto raw = unzlib(unb64(a.substr(d, a.find("</Data>", d) - d)));
    if (raw.size() != 4 * V)
      die("length");
    for (std::size_t v = 0; v < V; ++v) {
      std::uint32_t u =
          raw[4 * v] | raw[4 * v + 1] << 8 | raw[4 * v + 2] << 16 | (std::uint32_t)raw[4 * v + 3] << 24;
      m.x[v * m.T + t] = (double)std::bit_cast<float>(u);
    }
    ++t;
    pos = close;
  }
  if (t != m.T)
    die("count");
  return m;
}
// Top-level keys only: nested objects are blanked out before the lookup.
static double jnum(string s, const string &k) {
  int depth = 0;
  for (char &c : s) {
    if (c == '}' || c == ']')
      --depth;
    bool nested = depth > 1;
    if (c == '{' || c == '[')
      ++depth;
    if (nested)
      c = ' ';
  }
  auto p = s.find("\"" + k + "\"");
  if (p == string::npos)
    die("json " + k);
  return std::strtod(s.c_str() + s.find(':', p) + 1, nullptr);
}

static Mat clean_align(const Mat &m, double tr, double t0, double first, std::size_t &nconst) {
  const std::size_t T = m.T;
  const long double n = T;
  Mat o;
  o.V = m.V;
  nconst = 0;
  long double lag = (long double)first + 5.0L - t0;
  if (lag < 0)
    die("grid");
  while ((o.T + lag) / tr <= (long double)(T - 1))
    ++o.T;
  o.x.resize(o.V * o.T);
  std::vector<long double> r(T);
  for (std::size_t v = 0; v < m.V; ++v) {
    const double *y = &m.x[v * T];
    long double sx = 0, sxx = 0, sy = 0, sxy = 0, peak = 0;
    for (std::size_t t = 0; t < T; ++t) {
      long double k = t;
      sx += k;
      sxx += k * k;
      sy += y[t];
      sxy += k * y[t];
      peak = std::max(peak, fabsl((long double)y[t]));
    }
    long double b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n, ss = 0;
    for (std::size_t t = 0; t < T; ++t) {
      r[t] = y[t] - a - b * t;
      ss += r[t] * r[t];
    }
    long double sd = sqrtl(ss / (n - 1));
    bool dead = !(sd > 1e-12L * peak);
    nconst += dead;
    for (std::size_t j = 0; j < o.T; ++j) {
      long double x = (j + lag) / tr;
      std::size_t k = std::min<std::size_t>((std::size_t)x, T - 2);
      long double w = x - k;
      o.x[v * o.T + j] = dead ? 0.0 : (double)((r[k] + w * (r[k + 1] - r[k])) / sd);
    }
  }
  return o;
}
static Bytes f64le(const std::vector<double> &x) {
  Bytes b;
  b.reserve(x.size() * 8);
  for (double d : x) {
    auto u = std::bit_cast<std::uint64_t>(d);
    for (int i = 0; i < 8; ++i)
      b.push_back((std::uint8_t)(u >> 8 * i));
  }
  return b;
}
static std::vector<double> load_f64(const string &p) {
  auto s = slurp(p);
  if (s.size() % 8)
    die("dump size");
  std::vector<double> x(s.size() / 8);
  for (std::size_t i = 0; i < x.size(); ++i) {
    std::uint64_t u = 0;
    for (int k = 0; k < 8; ++k)
      u |= (std::uint64_t)(unsigned char)s[8 * i + k] << 8 * k;
    x[i] = std::bit_cast<double>(u);
  }
  return x;
}
static void want(bool ok, const string &what) {
  if (!ok)
    die("MISMATCH " + what);
}

static void do_func(char **a) {
  auto log = slurp(a[6]);
  std::size_t nzero, nconst;
  auto m = read_gii(slurp(a[2]), nzero);
  auto js = slurp(a[3]);
  double tr = jnum(js, "RepetitionTime"), t0 = jnum(js, "StartTime");
  auto raw = sha256(f64le(m.x));
  want(raw == logval(log, "A1_RAW_SHA256"), "raw sha256");
  auto o = clean_align(m, tr, t0, std::stod(a[4]), nconst);
  auto s = load_f64(a[5]);
  want(logval(log, "A1_GRID_POINTS") == std::to_string(o.T), "grid points");
  want(logval(log, "A1_CONSTANT") == std::to_string(nconst), "constant vertices");
  want(s.size() == o.x.size(), "dump length");
  double worst = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    double d = std::fabs(s[i] - o.x[i]);
    if (!(d <= worst))
      worst = d;
  }
  std::printf("A1_TWIN func V=%zu T=%zu grid=%zu constant=%zu timestep_zero=%zu tr=%.17g start=%.17g raw=%s "
              "maxdelta=%.3e %s\n",
              m.V, m.T, o.T, nconst, nzero, tr, t0, raw.substr(0, 16).c_str(), worst,
              worst <= 1e-12 ? "PASS" : "FAIL");
  want(worst <= 1e-12, "aligned values");
}
static void do_annot(char **a) {
  auto s = slurp(a[2]);
  std::size_t p = 0;
  auto i32 = [&] {
    if (p + 4 > s.size())
      die("annot truncated");
    std::uint32_t u = 0;
    for (int i = 0; i < 4; ++i)
      u = u << 8 | (unsigned char)s[p++];
    return (std::int32_t)u;
  };
  int n = i32();
  std::vector<std::pair<int, int>> vl(n);
  for (auto &[v, l] : vl) {
    v = i32();
    l = i32();
  }
  want(i32() == 1 && i32() == -2, "ctab version");
  i32();
  p += i32();
  int ne = i32();
  std::multimap<int, int> tab;
  for (int e = 0; e < ne; ++e) {
    int id = i32();
    p += i32();
    int r = i32(), g = i32(), b = i32();
    i32();
    tab.emplace(r + 256 * g + 65536 * b, id);
  }
  want(p == s.size(), "trailing bytes");
  auto d = load_f64(a[3]);
  want((int)d.size() == n, "label count");
  int un = 0, am = 0;
  for (auto [v, l] : vl) {
    auto c = tab.count(l);
    un += c == 0;
    am += c > 1;
    want(d.at(v) == (c == 1 ? tab.find(l)->second : -1), "label of vertex " + std::to_string(v));
  }
  auto log = slurp(a[4]);
  want(logval(log, "A1_ANNOT_UNASSIGNED") == std::to_string(un) &&
           logval(log, "A1_ANNOT_AMBIGUOUS") == std::to_string(am),
       "annot counts");
  std::printf("A1_TWIN annot V=%d entries=%d unassigned=%d ambiguous=%d PASS\n", n, ne, un, am);
}

// ---- synthetic fixtures
static string b64(const Bytes &d) {
  string o;
  for (std::size_t i = 0; i < d.size(); i += 3) {
    unsigned x = d[i] << 16 | (i + 1 < d.size() ? d[i + 1] << 8 : 0) | (i + 2 < d.size() ? d[i + 2] : 0);
    o += A64[x >> 18];
    o += A64[x >> 12 & 63];
    o += i + 1 < d.size() ? A64[x >> 6 & 63] : '=';
    o += i + 2 < d.size() ? A64[x & 63] : '=';
  }
  return o;
}
static Bytes zstored(const Bytes &d) {
  Bytes z{0x78,
          0x01,
          1,
          (std::uint8_t)d.size(),
          (std::uint8_t)(d.size() >> 8),
          (std::uint8_t)~d.size(),
          (std::uint8_t)(~d.size() >> 8)};
  z.insert(z.end(), d.begin(), d.end());
  auto a = adler(d);
  for (int i = 3; i >= 0; --i)
    z.push_back((std::uint8_t)(a >> 8 * i));
  return z;
}
static float fx(int v, int t) {
  return v == 0   ? 512.0f
         : v == 1 ? 100.0f + 3.0f * t
                  : (float)(900.0 + 10.0 * v + 0.25 * t + (5.0 + v) * std::sin(0.7 * t + v));
}
static void do_fixtures(const string &dir) {
  auto gii = [&](const string &name, int T, int declared, const string &dtype, int corrupt, float poison) {
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<GIFTI Version=\"1.0\" NumberOfDataArrays=\""
      << declared << "\"><!-- <DataArray> in a comment is not an array -->";
    for (int t = 0; t < T; ++t) {
      Bytes d;
      for (int v = 0; v < 6; ++v) {
        float y = t == 1 && v == 2 && poison != 0 ? poison : fx(v, t);
        auto u = std::bit_cast<std::uint32_t>(y);
        for (int k = 0; k < 4; ++k)
          d.push_back((std::uint8_t)(u >> 8 * k));
      }
      auto z = zstored(d);
      if (corrupt == t)
        z[10] ^= 1;
      f << "<DataArray Intent=\"NIFTI_INTENT_TIME_SERIES\" DataType=\"" << dtype
        << "\" ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"1\" Encoding=\"GZipBase64Binary\" "
           "Endian=\"LittleEndian\" ExternalFileName=\"\" ExternalFileOffset=\"0\" "
           "Dim0=\"6\"><MetaData><MD><Name><![CDATA[TimeStep]]></Name><Value><![CDATA[0.000000]]></Value></"
           "MD></MetaData><Data>"
        << b64(z) << "</Data></DataArray>\n";
    }
    f << "</GIFTI>\n";
  };
  gii("ok.func.gii", 20, 20, "NIFTI_TYPE_FLOAT32", -1, 0);
  gii("bad_count.func.gii", 3, 4, "NIFTI_TYPE_FLOAT32", -1, 0);
  gii("bad_adler.func.gii", 3, 3, "NIFTI_TYPE_FLOAT32", 2, 0);
  gii("bad_type.func.gii", 3, 3, "NIFTI_TYPE_INT32", -1, 0);
  gii("bad_nan.func.gii", 3, 3, "NIFTI_TYPE_FLOAT32", -1, NAN);
  {
    auto s = slurp(dir + "/bad_count.func.gii");
    std::ofstream(dir + "/bad_truncated.func.gii", std::ios::binary) << s.substr(0, s.size() / 2);
  }
  std::ofstream(dir + "/ok.json") << "{\n  \"Nested\": {\"RepetitionTime\": 9.0},\n  \"RepetitionTime\": "
                                     "1.5,\n  \"StartTime\": 0.709\n}\n";
  std::ofstream(dir + "/bad_ms.json") << "{\"RepetitionTime\": 1500, \"StartTime\": 0.709}\n";
  std::ofstream(dir + "/bad_nostart.json") << "{\"RepetitionTime\": 1.5}\n";
  auto annot = [&](const string &name, int dupcolour, int dupvertex) {
    Bytes b;
    auto w = [&](std::uint32_t u) {
      for (int i = 3; i >= 0; --i)
        b.push_back((std::uint8_t)(u >> 8 * i));
    };
    auto str = [&](const string &t) {
      w((std::uint32_t)t.size() + 1);
      for (char c : t)
        b.push_back((std::uint8_t)c);
      b.push_back(0);
    };
    int lab[6] = {0x0a1e14, 0x000005, 0x0a1e14, 0x000005, 0x123456, 0x000005};
    w(6);
    for (int i = 0; i < 6; ++i) {
      int v = 5 - i;
      if (dupvertex && i == 5)
        v = 5;
      w(v);
      w(lab[v]);
    }
    w(1);
    w((std::uint32_t)-2);
    w(9);
    str("synthetic.ctab");
    w(dupcolour ? 3 : 2);
    w(2);
    str("alpha");
    w(0x14);
    w(0x1e);
    w(0x0a);
    w(0);
    w(7);
    str("beta");
    w(5);
    w(0);
    w(0);
    w(0);
    if (dupcolour) {
      w(8);
      str("gamma");
      w(5);
      w(0);
      w(0);
      w(0);
    }
    std::ofstream(dir + "/" + name, std::ios::binary)
        .write((const char *)b.data(), (std::streamsize)b.size());
  };
  annot("ok.annot", 0, 0);
  annot("dup_colour.annot", 1, 0);
  annot("bad_dup_vertex.annot", 0, 1);
}
int main(int argc, char **argv) try {
  string c = argc > 1 ? argv[1] : "";
  if (c == "func" && argc == 7)
    do_func(argv);
  else if (c == "annot" && argc == 5)
    do_annot(argv);
  else if (c == "fixtures" && argc == 3)
    do_fixtures(argv[2]);
  else
    die("usage");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "A1_TWIN FAIL: %s\n", e.what());
  return 1;
}
