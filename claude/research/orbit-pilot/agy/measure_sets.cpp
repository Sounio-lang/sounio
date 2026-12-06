#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

struct Token {
    enum Kind { IDENT, INT_LIT, FLOAT_LIT, STR_LIT, CHAR_LIT, PUNCT };
    Kind kind;
    std::string text;
    int line = 1;
};

static bool is_ident_start(unsigned char c) {
    return std::isalpha(c) || c == '_';
}

static bool is_ident_cont(unsigned char c) {
    return std::isalnum(c) || c == '_';
}

static std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::vector<Token> tokenize(const std::string& src) {
    std::vector<Token> toks;
    size_t n = src.size();
    size_t i = 0;
    int line = 1;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == '\n') {
            line++;
            i++;
            continue;
        }
        if (std::isspace(c)) {
            i++;
            continue;
        }
        if (c == '/' && i + 1 < n && src[i + 1] == '/') {
            while (i < n && src[i] != '\n') i++;
            continue;
        }
        if (c == '/' && i + 1 < n && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) {
                if (src[i] == '\n') line++;
                i++;
            }
            if (i + 1 < n) i += 2;
            continue;
        }
        if (c == '"') {
            int start_line = line;
            i++;
            while (i < n && src[i] != '"') {
                if (src[i] == '\\' && i + 1 < n) {
                    if (src[i + 1] == '\n') line++;
                    i += 2;
                } else {
                    if (src[i] == '\n') line++;
                    i++;
                }
            }
            if (i < n) i++;
            toks.push_back({Token::STR_LIT, "\"\"", start_line});
            continue;
        }
        if (c == '\'') {
            int start_line = line;
            size_t j = i + 1;
            if (j < n && src[j] == '\\' && j + 1 < n) {
                j += 2;
                if (j < n && src[j] == '\'') {
                    i = j + 1;
                    toks.push_back({Token::CHAR_LIT, "''", start_line});
                    continue;
                }
            } else if (j < n && src[j] != '\'' && src[j] != '\n') {
                if (j + 1 < n && src[j + 1] == '\'') {
                    i = j + 2;
                    toks.push_back({Token::CHAR_LIT, "''", start_line});
                    continue;
                }
            }
            // lifetime or lone apostrophe
            i++;
            toks.push_back({Token::PUNCT, "'", start_line});
            continue;
        }
        if (is_ident_start(c)) {
            size_t start = i;
            i++;
            while (i < n && is_ident_cont(static_cast<unsigned char>(src[i]))) i++;
            toks.push_back({Token::IDENT, src.substr(start, i - start), line});
            continue;
        }
        if (std::isdigit(c)) {
            size_t start = i;
            bool is_float = false;
            if (c == '0' && i + 1 < n && (src[i + 1] == 'x' || src[i + 1] == 'X' ||
                                           src[i + 1] == 'b' || src[i + 1] == 'B' ||
                                           src[i + 1] == 'o' || src[i + 1] == 'O')) {
                i += 2;
                while (i < n && (std::isxdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) i++;
            } else {
                while (i < n && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) i++;
                if (i + 1 < n && src[i] == '.' && std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                    is_float = true;
                    i++;
                    while (i < n && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) i++;
                }
                if (i < n && (src[i] == 'e' || src[i] == 'E')) {
                    is_float = true;
                    i++;
                    if (i < n && (src[i] == '+' || src[i] == '-')) i++;
                    while (i < n && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) i++;
                }
            }
            toks.push_back({is_float ? Token::FLOAT_LIT : Token::INT_LIT, src.substr(start, i - start), line});
            continue;
        }
        if (i + 1 < n && src[i] == ':' && src[i + 1] == ':') {
            toks.push_back({Token::PUNCT, "::", line});
            i += 2;
            continue;
        }
        if (i + 1 < n && src[i] == '-' && src[i + 1] == '>') {
            toks.push_back({Token::PUNCT, "->", line});
            i += 2;
            continue;
        }
        toks.push_back({Token::PUNCT, std::string(1, src[i]), line});
        i++;
    }
    return toks;
}

static bool is_reg_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

static std::string norm_rel(const fs::path& root, const fs::path& p) {
    std::error_code ec;
    fs::path rel = fs::relative(fs::weakly_canonical(p, ec), fs::weakly_canonical(root, ec), ec);
    if (!ec) return rel.generic_string();
    return p.generic_string();
}

static std::string resolve_import_relpath(const fs::path& root, const std::string& rel_path, const fs::path& cur_dir) {
    auto try_file = [&](const fs::path& cand) -> std::string {
        if (is_reg_file(cand)) return norm_rel(root, cand);
        return {};
    };
    if (auto r = try_file(cur_dir / rel_path); !r.empty()) return r;
    fs::path anc = cur_dir;
    for (int d = 0; d < 8; d++) {
        fs::path parent = anc.parent_path();
        if (parent.empty() || parent == anc || parent == root.parent_path()) break;
        if (auto r = try_file(parent / rel_path); !r.empty()) return r;
        anc = parent;
    }
    if (auto r = try_file(root / rel_path); !r.empty()) return r;
    if (auto r = try_file(root / "stdlib" / rel_path); !r.empty()) return r;
    if (auto r = try_file(root / "self-hosted" / rel_path); !r.empty()) return r;

    // Directory module fallback (mod.sio / lib.sio)
    std::string stem = rel_path;
    if (stem.size() > 4 && stem.substr(stem.size() - 4) == ".sio") {
        stem = stem.substr(0, stem.size() - 4);
    }
    if (auto r = try_file(cur_dir / stem / "mod.sio"); !r.empty()) return r;
    if (auto r = try_file(root / stem / "mod.sio"); !r.empty()) return r;
    if (auto r = try_file(root / "stdlib" / stem / "mod.sio"); !r.empty()) return r;
    if (auto r = try_file(root / "stdlib" / stem / "lib.sio"); !r.empty()) return r;
    if (auto r = try_file(root / "self-hosted" / stem / "mod.sio"); !r.empty()) return r;
    return {};
}

static std::vector<std::string> extract_imports_from_tokens(const fs::path& root, const fs::path& file_rel, const std::vector<Token>& toks) {
    std::vector<std::string> out;
    fs::path cur_dir = (root / file_rel).parent_path();
    size_t n = toks.size();
    for (size_t i = 0; i < n; i++) {
        if (toks[i].kind == Token::IDENT && toks[i].text == "use") {
            if (i > 0 && !(toks[i - 1].kind == Token::IDENT && toks[i - 1].text == "pub") &&
                !(toks[i - 1].kind == Token::PUNCT && (toks[i - 1].text == "}" || toks[i - 1].text == ";"))) {
                // Ensure top-level-ish use; also allow beginning of file
                // Actually let's check line start or after pub/stmt: check if previous token is on same line and not pub
                if (toks[i - 1].line == toks[i].line && !(toks[i - 1].kind == Token::IDENT && toks[i - 1].text == "pub")) {
                    continue;
                }
            }
            std::vector<std::string> segs;
            size_t j = i + 1;
            while (j < n) {
                if (toks[j].kind == Token::IDENT) {
                    segs.push_back(toks[j].text);
                    j++;
                    if (j < n && toks[j].kind == Token::PUNCT && toks[j].text == "::") {
                        j++;
                        continue;
                    }
                    break;
                } else {
                    break;
                }
            }
            if (!segs.empty()) {
                size_t k = 0;
                fs::path base_dir = cur_dir;
                while (k < segs.size() && segs[k] == "super") {
                    base_dir = base_dir.parent_path();
                    k++;
                }
                if (k < segs.size()) {
                    std::string rel;
                    for (size_t m = k; m < segs.size(); m++) {
                        if (m > k) rel += "/";
                        rel += segs[m];
                    }
                    rel += ".sio";
                    std::string resolved = resolve_import_relpath(root, rel, base_dir);
                    if (resolved.empty() && segs.size() - k >= 2) {
                        std::string rel2;
                        for (size_t m = k; m + 1 < segs.size(); m++) {
                            if (m > k) rel2 += "/";
                            rel2 += segs[m];
                        }
                        rel2 += ".sio";
                        resolved = resolve_import_relpath(root, rel2, base_dir);
                    }
                    if (!resolved.empty()) out.push_back(resolved);
                }
            }
        }
    }
    return out;
}

static std::vector<std::string> compute_module_closure(const fs::path& root, const std::string& entry_rel) {
    std::vector<std::string> order;
    std::unordered_set<std::string> seen;
    std::queue<std::string> q;
    seen.insert(entry_rel);
    q.push(entry_rel);
    while (!q.empty()) {
        std::string cur = q.front();
        q.pop();
        order.push_back(cur);
        std::string src = read_text_file(root / cur);
        auto toks = tokenize(src);
        for (const auto& dep : extract_imports_from_tokens(root, cur, toks)) {
            if (seen.insert(dep).second) q.push(dep);
        }
    }
    return order;
}

struct FnDef {
    int id = 0;
    std::string file;
    int line = 0;
    std::string raw_name;
    std::string ir_name;
    bool is_impl = false;
    bool is_pub = false;
    std::vector<Token> body_toks;
    std::unordered_set<std::string> callees;
    // Trigger flags
    bool has_m1_int_to_float = false;
    std::vector<int> m1_lines;
    bool has_m2_bitnot = false;
    std::vector<int> m2_rej_lines;
    bool has_m2_i128_add = false;
    std::vector<int> m2_lines;
    bool has_m3_read_byte = false;
    std::vector<int> m3_lines;
    bool has_m4_read_file = false;
    std::vector<int> m4_lines;
};

static std::vector<FnDef> parse_functions_from_file(const std::string& file_rel, const std::vector<Token>& toks) {
    std::vector<FnDef> fns;
    size_t n = toks.size();
    int brace_depth = 0;
    std::string current_impl_type;
    int impl_depth = -1;

    for (size_t i = 0; i < n; i++) {
        if (toks[i].kind == Token::PUNCT && toks[i].text == "{") {
            brace_depth++;
            continue;
        }
        if (toks[i].kind == Token::PUNCT && toks[i].text == "}") {
            if (impl_depth >= 0 && brace_depth == impl_depth) {
                current_impl_type.clear();
                impl_depth = -1;
            }
            if (brace_depth > 0) brace_depth--;
            continue;
        }
        if (brace_depth == 0 && toks[i].kind == Token::IDENT && toks[i].text == "impl") {
            if (i + 1 < n && toks[i + 1].kind == Token::IDENT) {
                current_impl_type = toks[i + 1].text;
                // Find opening '{' of impl block
                size_t j = i + 2;
                int angle = 0;
                while (j < n) {
                    if (toks[j].kind == Token::PUNCT && toks[j].text == "<") angle++;
                    else if (toks[j].kind == Token::PUNCT && toks[j].text == ">" && angle > 0) angle--;
                    else if (angle == 0 && toks[j].kind == Token::PUNCT && toks[j].text == "{") break;
                    j++;
                }
                if (j < n && toks[j].text == "{") {
                    brace_depth = 1;
                    impl_depth = 1;
                    i = j;
                }
            }
            continue;
        }
        bool at_fn_level = (brace_depth == 0) || (impl_depth == 1 && brace_depth == 1);
        if (at_fn_level && toks[i].kind == Token::IDENT && toks[i].text == "fn" &&
            i + 1 < n && toks[i + 1].kind == Token::IDENT) {
            bool is_pub = false;
            if (i >= 1 && toks[i - 1].kind == Token::IDENT && toks[i - 1].text == "pub") is_pub = true;
            else if (i >= 4 && toks[i - 4].kind == Token::IDENT && toks[i - 4].text == "pub" &&
                     toks[i - 3].text == "(" && toks[i - 1].text == ")") is_pub = true;

            FnDef fd;
            fd.file = file_rel;
            fd.line = toks[i].line;
            fd.raw_name = toks[i + 1].text;
            fd.is_impl = !current_impl_type.empty();
            fd.is_pub = is_pub;
            fd.ir_name = fd.is_impl ? (current_impl_type + "_" + fd.raw_name) : fd.raw_name;

            // Advance to body '{'
            size_t j = i + 2;
            int paren = 0;
            int angle = 0;
            while (j < n) {
                if (toks[j].kind == Token::PUNCT && toks[j].text == "(") paren++;
                else if (toks[j].kind == Token::PUNCT && toks[j].text == ")" && paren > 0) paren--;
                else if (paren == 0 && toks[j].kind == Token::PUNCT && toks[j].text == "<") angle++;
                else if (paren == 0 && toks[j].kind == Token::PUNCT && toks[j].text == ">" && angle > 0) angle--;
                else if (paren == 0 && angle == 0 && toks[j].kind == Token::PUNCT && toks[j].text == "{") break;
                else if (paren == 0 && angle == 0 && toks[j].kind == Token::PUNCT && toks[j].text == ";") break;
                j++;
            }
            if (j < n && toks[j].text == "{") {
                int fn_depth = 1;
                size_t body_start = j;
                size_t k = j + 1;
                while (k < n && fn_depth > 0) {
                    if (toks[k].kind == Token::PUNCT && toks[k].text == "{") fn_depth++;
                    else if (toks[k].kind == Token::PUNCT && toks[k].text == "}") fn_depth--;
                    k++;
                }
                // Include signature + body tokens for parameter/body analysis
                for (size_t t = i; t < k; t++) fd.body_toks.push_back(toks[t]);
                for (size_t t = body_start + 1; t + 1 < k; t++) {
                    if (toks[t].kind == Token::IDENT) {
                        fd.callees.insert(toks[t].text);
                    }
                }
                fns.push_back(std::move(fd));
                i = k - 1;
            }
        }
    }
    return fns;
}

static void analyze_triggers(FnDef& fn) {
    const auto& t = fn.body_toks;
    size_t n = t.size();
    bool mentions_128 = false;
    bool has_plus = false;
    int first_128_line = 0;
    for (size_t i = 0; i < n; i++) {
        // M1: `<non-float-lit> as f64|f32` (lowers to IrOpcode::IrIntToFloat)
        if (t[i].kind == Token::IDENT && t[i].text == "as" &&
            i + 1 < n && t[i + 1].kind == Token::IDENT &&
            (t[i + 1].text == "f64" || t[i + 1].text == "f32")) {
            bool lhs_is_float_lit = (i >= 1 && t[i - 1].kind == Token::FLOAT_LIT);
            if (!lhs_is_float_lit) {
                fn.has_m1_int_to_float = true;
                fn.m1_lines.push_back(t[i].line);
            }
        }

        // M2-rejected: bitwise not `~`
        if (t[i].kind == Token::PUNCT && t[i].text == "~") {
            fn.has_m2_bitnot = true;
            fn.m2_rej_lines.push_back(t[i].line);
        }

        // M2: i128 / u128 + binary '+'
        if (t[i].kind == Token::IDENT && (t[i].text == "i128" || t[i].text == "u128")) {
            mentions_128 = true;
            if (first_128_line == 0) first_128_line = t[i].line;
        }
        if (t[i].kind == Token::PUNCT && t[i].text == "+") {
            has_plus = true;
        }

        // M3: read_byte()
        if (t[i].kind == Token::IDENT && t[i].text == "read_byte" &&
            i + 1 < n && t[i + 1].kind == Token::PUNCT && t[i + 1].text == "(") {
            fn.has_m3_read_byte = true;
            fn.m3_lines.push_back(t[i].line);
        }

        // M4: read_file(...)
        if (t[i].kind == Token::IDENT && t[i].text == "read_file" &&
            i + 1 < n && t[i + 1].kind == Token::PUNCT && t[i + 1].text == "(") {
            fn.has_m4_read_file = true;
            fn.m4_lines.push_back(t[i].line);
        }
    }
    if (mentions_128 && has_plus) {
        fn.has_m2_i128_add = true;
        fn.m2_lines.push_back(first_128_line);
    }
}

static std::vector<std::string> build_compile_path_edges_for_main(const FnDef& fn) {
    // Only follow the x86-64 Linux `build` execution path in main() and run_native_v2_compile_mode()
    if (fn.file == "self-hosted/compiler/main.sio" && fn.raw_name == "main") {
        return {
            "compiler_self_elevate_stack",
            "lower_rgn_backend_opt_in",
            "get_args",
            "compiler_mode_has_flag",
            "arg_list_get",
            "run_native_v2_compile_mode",
        };
    }
    if (fn.file == "self-hosted/compiler/main.sio" && fn.raw_name == "run_native_v2_compile_mode") {
        return {
            "arg_list_get",
            "compiler_mode_source_arg",
            "compiler_mode_positional_arg",
            "compiler_mode_output_path",
            "compiler_mode_option_string",
            "compiler_mode_has_flag",
            "str_eq",
            "native_resolve_target",
            "checker_swap_darwin_math",
            "ARCH_AARCH64",
            "OS_MACOS",
            "compiler_preflight_source_input",
            "compiler_visibility_preflight",
            "module_frontend_compile_imported_to_file_for_target",
            "print",
            "print_int",
        };
    }
    if (fn.file == "self-hosted/native/codegen_x86_linux.sio" && fn.raw_name == "compile_native_v2_preview_to_file") {
        std::vector<std::string> out;
        for (const auto& c : fn.callees) {
            if (c == "compile_arm64_macos_to_file" || c == "compile_aarch64_linux_to_file") continue;
            out.push_back(c);
        }
        return out;
    }
    if (fn.file == "self-hosted/compiler/module_frontend.sio" && fn.raw_name == "module_frontend_compile_imported_to_file_for_target") {
        std::vector<std::string> out;
        for (const auto& c : fn.callees) {
            if (c == "native_v2_unsupported_opcode") continue;
            out.push_back(c);
        }
        return out;
    }
    std::vector<std::string> out(fn.callees.begin(), fn.callees.end());
    return out;
}

int main(int argc, char** argv) {
    fs::path root = (argc >= 2) ? fs::path(argv[1]) : fs::current_path();
    fs::path corpus_file = (argc >= 3) ? fs::path(argv[2]) : (root / "claude/research/orbit-pilot/agy/corpus_200.txt");

    auto closure = compute_module_closure(root, "self-hosted/compiler/main.sio");
    std::vector<FnDef> all_fns;
    std::unordered_map<std::string, std::vector<int>> name_to_ids;

    for (const auto& rel : closure) {
        auto toks = tokenize(read_text_file(root / rel));
        auto fns = parse_functions_from_file(rel, toks);
        for (auto& fn : fns) {
            fn.id = static_cast<int>(all_fns.size());
            analyze_triggers(fn);
            name_to_ids[fn.raw_name].push_back(fn.id);
            if (fn.ir_name != fn.raw_name) name_to_ids[fn.ir_name].push_back(fn.id);
            all_fns.push_back(std::move(fn));
        }
    }

    // 1. MM_DCE reachability from `main` (per specializer.sio:5238: keeps impl methods + reachable top-level fns)
    std::vector<bool> mm_live(all_fns.size(), false);
    std::queue<int> mq;
    for (const auto& fn : all_fns) {
        if ((fn.file == "self-hosted/compiler/main.sio" && fn.raw_name == "main") || fn.is_impl) {
            mm_live[fn.id] = true;
            mq.push(fn.id);
        }
    }
    while (!mq.empty()) {
        int u = mq.front();
        mq.pop();
        for (const auto& cname : all_fns[u].callees) {
            auto it = name_to_ids.find(cname);
            if (it == name_to_ids.end()) continue;
            for (int v : it->second) {
                if (!mm_live[v]) {
                    mm_live[v] = true;
                    mq.push(v);
                }
            }
        }
    }

    // 2. Compile-path reachability E from `build` mode in main.sio
    std::vector<bool> on_compile_path(all_fns.size(), false);
    std::queue<int> eq;
    for (const auto& fn : all_fns) {
        if (fn.file == "self-hosted/compiler/main.sio" && fn.raw_name == "main") {
            on_compile_path[fn.id] = true;
            eq.push(fn.id);
        }
    }
    while (!eq.empty()) {
        int u = eq.front();
        eq.pop();
        for (const auto& cname : build_compile_path_edges_for_main(all_fns[u])) {
            auto it = name_to_ids.find(cname);
            if (it == name_to_ids.end()) continue;
            for (int v : it->second) {
                if (!on_compile_path[v]) {
                    on_compile_path[v] = true;
                    eq.push(v);
                }
            }
        }
    }

    // Load corpus_200.txt
    std::vector<std::string> corpus;
    {
        std::ifstream cfs(corpus_file);
        std::string line;
        while (std::getline(cfs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) corpus.push_back(line);
        }
    }

    std::vector<std::string> tc_m1, tc_m2_rej, tc_m2, tc_m3, tc_m4;
    for (const auto& test_rel : corpus) {
        auto tclosure = compute_module_closure(root, test_rel);
        bool f_m1 = false, f_m2_rej = false, f_m2 = false, f_m3 = false, f_m4 = false;
        for (const auto& mrel : tclosure) {
            auto toks = tokenize(read_text_file(root / mrel));
            // Also scan module-level tokens in case a trigger is in top-level or fn
            FnDef tmp;
            tmp.file = mrel;
            tmp.body_toks = toks;
            analyze_triggers(tmp);
            if (tmp.has_m1_int_to_float) f_m1 = true;
            if (tmp.has_m2_bitnot) f_m2_rej = true;
            if (tmp.has_m2_i128_add) f_m2 = true;
            if (tmp.has_m3_read_byte) f_m3 = true;
            if (tmp.has_m4_read_file) f_m4 = true;
        }
        if (f_m1) tc_m1.push_back(test_rel);
        if (f_m2_rej) tc_m2_rej.push_back(test_rel);
        if (f_m2) tc_m2.push_back(test_rel);
        if (f_m3) tc_m3.push_back(test_rel);
        if (f_m4) tc_m4.push_back(test_rel);
    }

    int mm_live_cnt = std::count(mm_live.begin(), mm_live.end(), true);
    int e_all_cnt = std::count(on_compile_path.begin(), on_compile_path.end(), true);

    std::cout << "=== MADAROS STATIC CLOSURE SUMMARY ===\n";
    std::cout << "closure_modules=" << closure.size() << "\n";
    std::cout << "closure_functions_total=" << all_fns.size() << "\n";
    std::cout << "closure_functions_mm_dce_live=" << mm_live_cnt << "\n";
    std::cout << "compile_path_E_total=" << e_all_cnt << "\n";
    std::cout << "corpus_programs=" << corpus.size() << "\n\n";

    auto report_arm = [&](const std::string& label, const std::string& trigger_desc,
                          auto pred, const std::vector<std::string>& tc_list) {
        std::vector<const FnDef*> ts_all, ts_live, e_set;
        for (const auto& fn : all_fns) {
            if (pred(fn)) {
                ts_all.push_back(&fn);
                if (mm_live[fn.id]) ts_live.push_back(&fn);
                if (on_compile_path[fn.id]) e_set.push_back(&fn);
            }
        }
        std::cout << "=== " << label << " (" << trigger_desc << ") ===\n";
        std::cout << "|T_S_all|=" << ts_all.size()
                  << "  |T_S_live|=" << ts_live.size()
                  << "  |E|=" << e_set.size()
                  << "  |T_C|=" << tc_list.size() << "\n";
        std::cout << "T_S_all:\n";
        for (const auto* f : ts_all) {
            std::cout << "  " << f->ir_name << "  (" << f->file << ":" << f->line
                      << ", live=" << (mm_live[f->id] ? 1 : 0)
                      << ", E=" << (on_compile_path[f->id] ? 1 : 0) << ")\n";
        }
        std::cout << "E_subset:\n";
        for (const auto* f : e_set) {
            std::cout << "  " << f->ir_name << "  (" << f->file << ":" << f->line << ")\n";
        }
        std::cout << "T_C:\n";
        for (const auto& p : tc_list) {
            std::cout << "  " << p << "\n";
        }
        std::cout << "\n";
    };

    report_arm("M1", "IrIntToFloat: non-float-literal `as f64`/`as f32`",
               [](const FnDef& f) { return f.has_m1_int_to_float; }, tc_m1);
    report_arm("M2_REJECTED", "UnaryOp::OpBitNot: unary `~`",
               [](const FnDef& f) { return f.has_m2_bitnot; }, tc_m2_rej);
    report_arm("M2", "IrWideAdd (limbs==2): `i128`/`u128` with `+`",
               [](const FnDef& f) { return f.has_m2_i128_add; }, tc_m2);
    report_arm("M3", "read_byte() builtin call",
               [](const FnDef& f) { return f.has_m3_read_byte; }, tc_m3);
    report_arm("M4", "read_file() builtin call",
               [](const FnDef& f) { return f.has_m4_read_file; }, tc_m4);

    return 0;
}
