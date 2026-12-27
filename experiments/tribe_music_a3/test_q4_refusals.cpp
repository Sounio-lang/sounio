// [Sato] A3 Q4 — Refusal contract verifier (pure C++23, no Python)
// Verifies on lightweight symlinked sandboxes of synthetic/ that q4 refuses:
//   1. A GIfTI file containing a non-finite float32 (NaN) -> non-zero exit, no output TSV
//   2. A vertex whose NR residual has zero variance although raw data vary (Amendment 1 item 2)
//   3. A parcel (P015) left with zero active vertices in one subject-run, naming P015 (Amendment 1 item 3)
// Build: g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror test_q4_refusals.cpp -lz -o test_q4_refusals

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace {

constexpr int64_t kHemiVertices = 10242;
constexpr int64_t kNumVolumes = 410;

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "FAIL [test_q4_refusals]: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) die("cannot open " + p.string());
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> b(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(b.data()), sz)) die("read failed");
    return b;
}

void write_bytes(const fs::path& p, const void* d, size_t n) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) die("cannot write " + p.string());
    ofs.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(n));
}

int32_t be32(const uint8_t* p) {
    uint32_t u = (static_cast<uint32_t>(p[0]) << 24) |
                 (static_cast<uint32_t>(p[1]) << 16) |
                 (static_cast<uint32_t>(p[2]) << 8) |
                 static_cast<uint32_t>(p[3]);
    return static_cast<int32_t>(u);
}

// Find all vertices of P015 (15th non-medial-wall parcel in lh.Schaefer2018_200Parcels)
std::vector<int32_t> get_p015_lh_vertices(const fs::path& lh_annot) {
    auto raw = read_bytes(lh_annot);
    int32_t nv = be32(raw.data());
    size_t tab = 4 + static_cast<size_t>(nv) * 8;
    int32_t flen = be32(raw.data() + tab + 12);
    size_t p = tab + 16 + static_cast<size_t>(flen);
    int32_t n_entries = be32(raw.data() + p);
    p += 4;
    int parcel_count = 0;
    int32_t target_colour = -1;
    for (int32_t e = 0; e < n_entries; ++e) {
        int32_t id = be32(raw.data() + p);
        int32_t nlen = be32(raw.data() + p + 4);
        std::string name(reinterpret_cast<const char*>(raw.data() + p + 8), static_cast<size_t>(nlen));
        while (!name.empty() && name.back() == '\0') name.pop_back();
        p += 8 + static_cast<size_t>(nlen);
        int32_t r = be32(raw.data() + p);
        int32_t g = be32(raw.data() + p + 4);
        int32_t b = be32(raw.data() + p + 8);
        p += 16;
        if (id == 0 || name == "Background+FreeSurfer_Defined_Medial_Wall" ||
            name == "Unknown" || name == "Medial_wall") {
            continue;
        }
        ++parcel_count;
        if (parcel_count == 15) target_colour = r | (g << 8) | (b << 16);
    }
    if (target_colour < 0) die("could not locate P015 colour");
    std::vector<int32_t> verts;
    for (int32_t i = 0; i < nv; ++i) {
        int32_t vno = be32(raw.data() + 4 + static_cast<size_t>(i) * 8);
        int32_t col = be32(raw.data() + 8 + static_cast<size_t>(i) * 8);
        if (col == target_colour) verts.push_back(vno);
    }
    if (verts.empty()) die("P015 empty in annot");
    return verts;
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

void write_custom_lh_gifti(const fs::path& path, const std::vector<float>& vol_major) {
    std::string xml;
    xml.reserve(24 * 1024 * 1024);
    xml += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<GIFTI Version=\"1.0\" NumberOfDataArrays=\"410\"><MetaData /><LabelTable />";
    const size_t raw_bytes = static_cast<size_t>(kHemiVertices) * sizeof(float);
    uLongf bound = compressBound(static_cast<uLong>(raw_bytes));
    std::vector<uint8_t> comp(static_cast<size_t>(bound));
    for (int64_t t = 0; t < kNumVolumes; ++t) {
        uLongf dlen = bound;
        if (compress2(comp.data(), &dlen,
                      reinterpret_cast<const Bytef*>(vol_major.data() + t * kHemiVertices),
                      static_cast<uLong>(raw_bytes), 1) != Z_OK) {
            die("compress2 failed");
        }
        xml += "<DataArray Intent=\"NIFTI_INTENT_TIME_SERIES\" DataType=\"NIFTI_TYPE_FLOAT32\" "
               "Dimensionality=\"1\" Encoding=\"GZipBase64Binary\" Endian=\"LittleEndian\" "
               "Dim0=\"10242\"><Data>";
        xml += base64_encode(comp.data(), static_cast<size_t>(dlen));
        xml += "</Data></DataArray>";
    }
    xml += "</GIFTI>\n";
    write_bytes(path, xml.data(), xml.size());
}

// Create a shallow symlink mirror of synth_root so sub-001/func can be selectively overridden
void build_sandbox_mirror(const fs::path& synth_root, const fs::path& sb) {
    fs::remove_all(sb);
    fs::create_directories(sb / "derivatives/fmriprep-25.2.8/sub-001/func");
    fs::create_symlink(synth_root / "a3-q1", sb / "a3-q1");
    fs::create_symlink(synth_root / "data", sb / "data");
    fs::create_symlink(synth_root / "images", sb / "images");
    for (int s = 2; s <= 5; ++s) {
        std::string st = "sub-00" + std::to_string(s);
        fs::create_symlink(synth_root / "derivatives/fmriprep-25.2.8" / st,
                           sb / "derivatives/fmriprep-25.2.8" / st);
    }
    const fs::path src_f1 = synth_root / "derivatives/fmriprep-25.2.8/sub-001/func";
    const fs::path dst_f1 = sb / "derivatives/fmriprep-25.2.8/sub-001/func";
    for (const auto& entry : fs::directory_iterator(src_f1)) {
        fs::create_symlink(entry.path(), dst_f1 / entry.path().filename());
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <q4_bin> <synthetic_root> <scratch_dir>\n", argv[0]);
        return 1;
    }
    const fs::path q4_bin = fs::absolute(argv[1]);
    const fs::path synth_root = fs::absolute(argv[2]);
    const fs::path scratch = fs::absolute(argv[3]);

    const auto p015_verts = get_p015_lh_vertices(
        synth_root / "data/schaefer2018-200-fsaverage5/lh.Schaefer2018_200Parcels_7Networks_order.annot");

    // Base non-degenerate volume-major float32 array [410][10242]
    std::vector<float> base_vol(static_cast<size_t>(kNumVolumes * kHemiVertices));
    for (int64_t t = 0; t < kNumVolumes; ++t) {
        for (int64_t v = 0; v < kHemiVertices; ++v) {
            base_vol[static_cast<size_t>(t * kHemiVertices + v)] =
                static_cast<float>(1000.0 + std::sin(0.17 * static_cast<double>(t) + 0.03 * static_cast<double>(v)));
        }
    }

    auto run_case = [&](const std::string& label,
                        const fs::path& sb,
                        const std::string& must_contain) {
        const fs::path out_tsv = sb / "should_not_exist.tsv";
        const fs::path err_log = sb / "stderr.log";
        fs::remove(out_tsv);
        std::string cmd = "SATO_Q4_THREADS=1 \"" + q4_bin.string() + "\" \"" +
                          sb.string() + "\" \"" + out_tsv.string() +
                          "\" >/dev/null 2>\"" + err_log.string() + "\"";
        int rc = std::system(cmd.c_str());
        if (rc == 0) die(label + ": q4 exited 0 instead of refusing");
        if (fs::exists(out_tsv)) die(label + ": q4 created output TSV despite refusal");
        auto err_bytes = read_bytes(err_log);
        std::string err_txt(reinterpret_cast<const char*>(err_bytes.data()), err_bytes.size());
        if (!must_contain.empty() && err_txt.find(must_contain) == std::string::npos) {
            die(label + ": stderr did not contain '" + must_contain + "' (got: " + err_txt + ")");
        }
        std::printf("[test_q4_refusals] PASS %s -> non-zero exit, no output, stderr: %s",
                    label.c_str(), err_txt.c_str());
    };

    // Case 1: Non-finite float32 in GIfTI
    {
        fs::path sb = scratch / "case_nonfinite";
        build_sandbox_mirror(synth_root, sb);
        fs::path gii = sb / "derivatives/fmriprep-25.2.8/sub-001/func/"
                            "sub-001_task-Test_run-01_hemi-L_space-fsaverage5_bold.func.gii";
        fs::remove(gii);
        auto vol = base_vol;
        vol[17 * kHemiVertices + 42] = std::numeric_limits<float>::quiet_NaN();
        write_custom_lh_gifti(gii, vol);
        run_case("nonfinite_gifti", sb, "non-finite");
        fs::remove_all(sb);
    }

    // Case 2: Varying raw vertex whose NR residual has zero variance (Amendment 1 item 2)
    {
        fs::path sb = scratch / "case_nr_zero";
        build_sandbox_mirror(synth_root, sb);
        fs::path gii = sb / "derivatives/fmriprep-25.2.8/sub-001/func/"
                            "sub-001_task-Test_run-01_hemi-L_space-fsaverage5_bold.func.gii";
        fs::remove(gii);
        auto vol = base_vol;
        // Make vertex 10 an exact float32 step function [5.0f, 1.0f, 1.0f, ..., 1.0f]
        // and set trans_x in confounds to [1, 0, 0, ..., 0] so raw data vary (sd_raw > 0)
        // while intercept + trans_x fit vertex 10 with exact zero residual!
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            vol[static_cast<size_t>(t * kHemiVertices + 10)] = (t == 0) ? 5.0f : 1.0f;
        }
        write_custom_lh_gifti(gii, vol);

        fs::path ctsv = sb / "derivatives/fmriprep-25.2.8/sub-001/func/"
                             "sub-001_task-Test_run-01_desc-confounds_timeseries.tsv";
        fs::remove(ctsv);
        std::ostringstream oss;
        oss << "trans_x\ttrans_y\ttrans_z\trot_x\trot_y\trot_z\t"
               "trans_x_derivative1\ttrans_y_derivative1\ttrans_z_derivative1\t"
               "rot_x_derivative1\trot_y_derivative1\trot_z_derivative1\tcsf\twhite_matter\n";
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            oss << ((t == 0) ? "1" : "0");
            for (int c = 1; c < 14; ++c) {
                if (t == 0 && c >= 6 && c < 12) oss << "\tn/a";
                else oss << "\t" << std::sin(0.11 * static_cast<double>(t + 1) * static_cast<double>(c + 1));
            }
            oss << "\n";
        }
        std::string s = oss.str();
        write_bytes(ctsv, s.data(), s.size());

        run_case("nr_zero_variance_varying_raw", sb, "zero NR residual variance");
        fs::remove_all(sb);
    }

    // Case 3: Parcel P015 left with no non-constant vertex (Amendment 1 item 3: must name P015)
    {
        fs::path sb = scratch / "case_empty_parcel";
        build_sandbox_mirror(synth_root, sb);
        fs::path gii = sb / "derivatives/fmriprep-25.2.8/sub-001/func/"
                            "sub-001_task-Test_run-01_hemi-L_space-fsaverage5_bold.func.gii";
        fs::remove(gii);
        auto vol = base_vol;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            for (int32_t v : p015_verts) {
                vol[static_cast<size_t>(t * kHemiVertices + v)] = 7.0f;
            }
        }
        write_custom_lh_gifti(gii, vol);
        run_case("empty_parcel_P015", sb, "P015");
        fs::remove_all(sb);
    }

    std::printf("[test_q4_refusals] ALL 3 REFUSAL CHECKS PASSED\n");
    return 0;
}
