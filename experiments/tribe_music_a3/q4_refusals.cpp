// Synthetic, 100 vertices per hemisphere, one vertex per parcel.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fs = std::filesystem;
using std::string;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

string padded(int n, int width) {
    std::ostringstream out;
    out << std::setw(width) << std::setfill('0') << n;
    return out.str();
}

void save(const fs::path& path, const string& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out.write(data.data(), data.size());
    out.close();
}

void be32(string& bytes, uint32_t n) {
    for (int shift : {24, 16, 8, 0}) bytes.push_back(static_cast<char>(n >> shift));
}

string annotation() {
    string bytes;
    be32(bytes, 100);
    for (int v = 0; v < 100; ++v) {
        be32(bytes, v);
        be32(bytes, v + 1);
    }
    for (int n : {1, -2, 101, 0, 100}) be32(bytes, n);
    const std::array<string, 7> nets{"Vis","SomMot","DorsAttn","SalVentAttn","Limbic","Cont","Default"};
    for (int p = 1; p <= 100; ++p) {
        string name = "7Networks_" + nets[p % 7] + "_P" + std::to_string(p) + '\0';
        be32(bytes, p);
        be32(bytes, name.size());
        bytes += name;
        for (int n : {p, 0, 0, 0}) be32(bytes, n);
    }
    return bytes;
}

string base64(const string& bytes) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    string out;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        unsigned word = static_cast<unsigned char>(bytes[i]) << 16;
        if (i + 1 < bytes.size()) word |= static_cast<unsigned char>(bytes[i+1]) << 8;
        if (i + 2 < bytes.size()) word |= static_cast<unsigned char>(bytes[i+2]);
        out += alphabet[word >> 18];
        out += alphabet[(word >> 12) & 63];
        out += i+1 < bytes.size() ? alphabet[(word >> 6) & 63] : '=';
        out += i+2 < bytes.size() ? alphabet[word & 63] : '=';
    }
    return out;
}

// RFC 1950 with a single final stored DEFLATE block.
string payload(const std::array<float,100>& values) {
    const std::string_view data(reinterpret_cast<const char*>(values.data()), sizeof(values));
    const uint16_t len = data.size(), complement = ~len;
    string bytes{"\x78\x01\x01",3};
    bytes.append(reinterpret_cast<const char*>(&len),2);
    bytes.append(reinterpret_cast<const char*>(&complement),2);
    bytes.append(data);
    uint32_t a=1, b=0;
    for (unsigned char ch : data) {a = (a+ch)%65521; b = (b+a)%65521;}
    be32(bytes,(b<<16)|a);
    return base64(bytes);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const fs::path root = argv[1];
    const string mode = argv[2];
    const bool finite = mode == "finite";
    if (!finite && mode != "nr" && mode != "empty" && mode != "nonfinite") return 2;
    for (string side : {"lh","rh"})
        save(root/"data/schaefer2018-200-fsaverage5"/(side+".Schaefer2018_200Parcels_7Networks_order.annot"),annotation());
    for (int r=1; r<=6; ++r) {
        string raw;
        for (int p=0; p<200; ++p) for (int t=0; t<615; ++t) {
            float z = finite ? std::sin(.031*(t+r)*(p%11+1))+std::cos(.027*t*(p%7+1)+r) : 0;
            raw.append(reinterpret_cast<const char*>(&z),4);
        }
        save(root/"a3-q1/preds"/("true-run-"+padded(r,2)+".f32"),raw);
    }
    string tsv = "white_matter\tcsf\trot_z\trot_y\trot_x\ttrans_z\ttrans_y\ttrans_x";
    for (string m : {"trans_x","trans_y","trans_z","rot_x","rot_y","rot_z"}) tsv += "\t"+m+"_derivative1";
    tsv += "\n";
    for (int t=0; t<410; ++t) for (int k=0; k<14; ++k) {
        tsv += k==7 ? std::to_string(t%3) : "n/a";
        tsv += k==13 ? '\n' : '\t';
    }
    std::mt19937 rng(12);
    for (int s=1; s<=(finite?5:1); ++s) for (int r=1; r<=(finite?6:1); ++r) {
        const string subject="sub-"+padded(s,3);
        const auto dir=root/"derivatives/fmriprep-25.2.8"/subject/"func";
        const string stem=subject+"_task-Test_run-"+padded(r,2);
        save(dir/(stem+"_desc-confounds_timeseries.tsv"),tsv);
        for (string side : {"L","R"}) {
            string xml=R"(<GIFTI Version="1.0" NumberOfDataArrays="410">)";
            for (int t=0; t<410; ++t) {
                std::array<float,100> vals;
                for (int v=0; v<100; ++v) {
                    const int p=v+1+(side=="R"?100:0);
                    if (finite) vals[v]=std::generate_canonical<double,53>(rng)
                        +.7*std::sin((t+r)*.09*(p%4+1))+.4*std::cos((t+r)*.11*((p+s)%9+1));
                    else vals[v]=v ? (t+v)%7 : (mode=="empty"?3:t%3);
                }
                if (mode=="nonfinite" && t==409) vals[0]=std::numeric_limits<float>::quiet_NaN();
                xml+=R"(<DataArray Intent="NIFTI_INTENT_TIME_SERIES" DataType="NIFTI_TYPE_FLOAT32" ArrayIndexingOrder="RowMajorOrder" Dimensionality="1" Encoding="GZipBase64Binary" Endian="LittleEndian" Dim0="100"><Data>)";
                xml+=payload(vals)+"</Data></DataArray>";
            }
            const string hemi=stem+"_hemi-"+side+"_space-fsaverage5_bold";
            save(dir/(hemi+".func.gii"),xml+"</GIFTI>");
            save(dir/(hemi+".json"),R"({"RepetitionTime":1.5,"StartTime":0.709})");
        }
    }
}
