#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

struct LratLine {
  std::string raw;
  int64_t step_id = 0;
  bool is_del = false;
  std::vector<int64_t> del_ids;
  std::vector<int32_t> lits;
  std::vector<int64_t> hints;
};

bool read_file_str(const char *path, std::string &out) {
  FILE *f = std::fopen(path, "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(static_cast<size_t>(sz));
  if (sz > 0 && std::fread(out.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);
  return true;
}

bool write_file_str(const char *path, const std::string &data) {
  FILE *f = std::fopen(path, "wb");
  if (!f) return false;
  if (!data.empty() && std::fwrite(data.data(), 1, data.size(), f) != data.size()) {
    std::fclose(f);
    return false;
  }
  return std::fclose(f) == 0;
}

std::vector<LratLine> parse_lrat_lines(const std::string &text) {
  std::vector<LratLine> lines;
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.empty()) continue;
    std::istringstream ls(line);
    std::string first;
    if (!(ls >> first)) continue;
    if (first[0] == 'c') continue;

    LratLine entry;
    entry.raw = line + "\n";
    entry.step_id = std::stoll(first);
    std::string tok;
    if (!(ls >> tok)) continue;
    if (tok == "d") {
      entry.is_del = true;
      int64_t id = 0;
      while (ls >> id) {
        if (id == 0) break;
        entry.del_ids.push_back(id);
      }
    } else {
      entry.is_del = false;
      int64_t v = std::stoll(tok);
      if (v != 0) {
        entry.lits.push_back(static_cast<int32_t>(v));
        while (ls >> v) {
          if (v == 0) break;
          entry.lits.push_back(static_cast<int32_t>(v));
        }
      }
      int64_t h = 0;
      while (ls >> h) {
        if (h == 0) break;
        entry.hints.push_back(h);
      }
    }
    lines.push_back(std::move(entry));
  }
  return lines;
}

std::string format_line(const LratLine &l) {
  std::ostringstream oss;
  oss << l.step_id;
  if (l.is_del) {
    oss << " d";
    for (int64_t id : l.del_ids) oss << ' ' << id;
    oss << " 0\n";
  } else {
    for (int32_t lit : l.lits) oss << ' ' << lit;
    oss << " 0";
    for (int64_t h : l.hints) oss << ' ' << h;
    oss << " 0\n";
  }
  return oss.str();
}

std::string assemble_lines(const std::vector<LratLine> &lines) {
  std::string out;
  size_t total = 0;
  for (const auto &l : lines) total += l.raw.size();
  out.reserve(total + 64);
  for (const auto &l : lines) out += l.raw;
  return out;
}

std::string run_checker(const char *bin, const char *cnf, const char *lrat, int &rc_out) {
  int pfd[2];
  if (pipe(pfd) != 0) {
    rc_out = -1;
    return "PIPE_ERR";
  }
  pid_t pid = fork();
  if (pid == 0) {
    close(pfd[0]);
    dup2(pfd[1], STDOUT_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
      close(devnull);
    }
    close(pfd[1]);
    execl(bin, bin, cnf, lrat, static_cast<char *>(nullptr));
    _exit(127);
  }
  close(pfd[1]);
  std::string out;
  char buf[4096];
  ssize_t n = 0;
  while ((n = read(pfd[0], buf, sizeof(buf))) > 0) {
    out.append(buf, static_cast<size_t>(n));
  }
  close(pfd[0]);
  int st = 0;
  waitpid(pid, &st, 0);
  rc_out = WIFEXITED(st) ? WEXITSTATUS(st) : 128;
  size_t nl = out.find('\n');
  if (nl != std::string::npos) out.resize(nl);
  if (!out.empty() && out.back() == '\r') out.pop_back();
  return out;
}

}  // namespace

int main(int argc, char **argv) {
  uint64_t seed = 20261207ULL;
  int per_kind = 200;
  const char *sounio_bin = nullptr;
  const char *twin_bin = nullptr;
  const char *cnf4 = nullptr;
  const char *lrat4 = nullptr;
  const char *cnf8 = nullptr;
  const char *lrat8 = nullptr;
  const char *out_tsv = nullptr;
  const char *anom_dir = nullptr;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (std::strcmp(argv[i], "--per-kind") == 0 && i + 1 < argc) per_kind = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--sounio") == 0 && i + 1 < argc) sounio_bin = argv[++i];
    else if (std::strcmp(argv[i], "--twin") == 0 && i + 1 < argc) twin_bin = argv[++i];
    else if (std::strcmp(argv[i], "--cnf4") == 0 && i + 1 < argc) cnf4 = argv[++i];
    else if (std::strcmp(argv[i], "--lrat4") == 0 && i + 1 < argc) lrat4 = argv[++i];
    else if (std::strcmp(argv[i], "--cnf8") == 0 && i + 1 < argc) cnf8 = argv[++i];
    else if (std::strcmp(argv[i], "--lrat8") == 0 && i + 1 < argc) lrat8 = argv[++i];
    else if (std::strcmp(argv[i], "--out-tsv") == 0 && i + 1 < argc) out_tsv = argv[++i];
    else if (std::strcmp(argv[i], "--anomaly-dir") == 0 && i + 1 < argc) anom_dir = argv[++i];
    else {
      std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
      return 2;
    }
  }

  if (!sounio_bin || !twin_bin || !cnf4 || !lrat4 || !cnf8 || !lrat8 || !out_tsv || !anom_dir) {
    std::fprintf(stderr, "missing required arguments\n");
    return 2;
  }

  std::string raw4, raw8;
  if (!read_file_str(lrat4, raw4) || !read_file_str(lrat8, raw8)) {
    std::fprintf(stderr, "failed reading base lrat files\n");
    return 2;
  }
  auto lines4 = parse_lrat_lines(raw4);
  auto lines8 = parse_lrat_lines(raw8);

  auto collect_indices = [](const std::vector<LratLine> &lines,
                            std::vector<size_t> &add_ge1_hint,
                            std::vector<size_t> &add_ge2_hint,
                            std::vector<size_t> &add_ge1_lit) {
    for (size_t i = 0; i < lines.size(); ++i) {
      if (!lines[i].is_del) {
        if (!lines[i].hints.empty()) add_ge1_hint.push_back(i);
        if (lines[i].hints.size() >= 2) add_ge2_hint.push_back(i);
        if (!lines[i].lits.empty()) add_ge1_lit.push_back(i);
      }
    }
  };

  std::vector<size_t> a1h_4, a2h_4, a1l_4, a1h_8, a2h_8, a1l_8;
  collect_indices(lines4, a1h_4, a2h_4, a1l_4);
  collect_indices(lines8, a1h_8, a2h_8, a1l_8);

  FILE *ftsv = std::fopen(out_tsv, "w");
  if (!ftsv) return 2;
  std::fprintf(ftsv, "case_id\tcategory\tbase\tinfo\tsounio_verdict\tsounio_rc\ttwin_verdict\ttwin_rc\tagree\n");

  const char *cats[6] = {
      "hint_dropped",
      "hint_reordered",
      "literal_flipped",
      "clause_id_perturbed",
      "truncated",
      "trailing_junk"
  };

  std::mt19937_64 rng(seed);
  int total_cases = 0;
  int total_agree = 0;
  int total_anomalies = 0;
  int cat_total[6] = {0, 0, 0, 0, 0, 0};
  int cat_agree[6] = {0, 0, 0, 0, 0, 0};
  int cat_verified[6] = {0, 0, 0, 0, 0, 0};
  int cat_refuted[6] = {0, 0, 0, 0, 0, 0};
  int cat_malformed[6] = {0, 0, 0, 0, 0, 0};

  std::string tmp_lrat = std::string(anom_dir) + "/.tmp_mut_case.lrat";

  for (int ci = 0; ci < 6; ++ci) {
    for (int k = 0; k < per_kind; ++k) {
      bool use8 = (k % 2 == 1);
      const char *cnf_path = use8 ? cnf8 : cnf4;
      const std::string &base_raw = use8 ? raw8 : raw4;
      std::vector<LratLine> lines = use8 ? lines8 : lines4;
      const auto &a1h = use8 ? a1h_8 : a1h_4;
      const auto &a2h = use8 ? a2h_8 : a2h_4;
      const auto &a1l = use8 ? a1l_8 : a1l_4;

      std::string mut_bytes;
      std::string info;

      if (ci == 0) {
        size_t idx = a1h[rng() % a1h.size()];
        size_t hidx = rng() % lines[idx].hints.size();
        int64_t dropped = lines[idx].hints[hidx];
        lines[idx].hints.erase(lines[idx].hints.begin() + static_cast<ptrdiff_t>(hidx));
        lines[idx].raw = format_line(lines[idx]);
        mut_bytes = assemble_lines(lines);
        info = "line=" + std::to_string(idx) + ",step=" + std::to_string(lines[idx].step_id) + ",dropped=" + std::to_string(dropped);
      } else if (ci == 1) {
        size_t idx = a2h[rng() % a2h.size()];
        size_t nh = lines[idx].hints.size();
        size_t p1 = rng() % nh;
        size_t p2 = (p1 + 1 + (rng() % (nh - 1))) % nh;
        std::swap(lines[idx].hints[p1], lines[idx].hints[p2]);
        lines[idx].raw = format_line(lines[idx]);
        mut_bytes = assemble_lines(lines);
        info = "line=" + std::to_string(idx) + ",step=" + std::to_string(lines[idx].step_id) + ",swap=" + std::to_string(p1) + ":" + std::to_string(p2);
      } else if (ci == 2) {
        size_t idx = a1l[rng() % a1l.size()];
        size_t lidx = rng() % lines[idx].lits.size();
        lines[idx].lits[lidx] = -lines[idx].lits[lidx];
        lines[idx].raw = format_line(lines[idx]);
        mut_bytes = assemble_lines(lines);
        info = "line=" + std::to_string(idx) + ",step=" + std::to_string(lines[idx].step_id) + ",lidx=" + std::to_string(lidx);
      } else if (ci == 3) {
        size_t idx = rng() % lines.size();
        uint64_t mode = rng() % 4;
        if (lines[idx].is_del) {
          if (!lines[idx].del_ids.empty() && (mode % 2 == 0)) {
            size_t di = rng() % lines[idx].del_ids.size();
            lines[idx].del_ids[di] += (rng() % 2 == 0 ? 1 : -1);
            if (lines[idx].del_ids[di] <= 0) lines[idx].del_ids[di] = -5;
            info = "del_line=" + std::to_string(idx) + ",di=" + std::to_string(di);
          } else {
            lines[idx].step_id += (rng() % 2 == 0 ? 1 : -1);
            if (lines[idx].step_id < 0) lines[idx].step_id = 0;
            info = "del_step_line=" + std::to_string(idx);
          }
        } else {
          if (mode == 0 || lines[idx].hints.empty()) {
            int64_t delta = (rng() % 3) - 1;  // -1, 0, +1
            if (delta == 0) delta = -2;
            lines[idx].step_id = std::max<int64_t>(0, lines[idx].step_id + delta);
            info = "add_step_line=" + std::to_string(idx) + ",new_id=" + std::to_string(lines[idx].step_id);
          } else {
            size_t hi = rng() % lines[idx].hints.size();
            if (mode == 1) lines[idx].hints[hi] += 1;
            else if (mode == 2) lines[idx].hints[hi] = std::max<int64_t>(1, lines[idx].hints[hi] - 1);
            else lines[idx].hints[hi] = -lines[idx].hints[hi];
            info = "hint_id_line=" + std::to_string(idx) + ",hi=" + std::to_string(hi);
          }
        }
        lines[idx].raw = format_line(lines[idx]);
        mut_bytes = assemble_lines(lines);
      } else if (ci == 4) {
        size_t cut = 1 + (rng() % (base_raw.size() - 1));
        mut_bytes = base_raw.substr(0, cut);
        info = "cut=" + std::to_string(cut) + "/" + std::to_string(base_raw.size());
      } else {
        mut_bytes = base_raw;
        uint64_t kind = rng() % 4;
        if (kind == 0) {
          mut_bytes += "xyz_trailing_junk\n";
          info = "junk=ident";
        } else if (kind == 1) {
          mut_bytes += "9999999 1 0 1 0\n";
          info = "junk=bad_step";
        } else if (kind == 2) {
          mut_bytes += "42\n";
          info = "junk=unterminated_num";
        } else {
          mut_bytes += "0 d -1 0\n";
          info = "junk=neg_del";
        }
      }

      if (!write_file_str(tmp_lrat.c_str(), mut_bytes)) {
        std::fprintf(stderr, "failed writing %s\n", tmp_lrat.c_str());
        return 2;
      }

      int src = -1, trc = -1;
      std::string sv = run_checker(sounio_bin, cnf_path, tmp_lrat.c_str(), src);
      std::string tv = run_checker(twin_bin, cnf_path, tmp_lrat.c_str(), trc);
      bool agree = (sv == tv && src == trc);

      ++total_cases;
      ++cat_total[ci];
      if (agree) {
        ++total_agree;
        ++cat_agree[ci];
        if (src == 0) ++cat_verified[ci];
        else if (src == 1) ++cat_refuted[ci];
        else ++cat_malformed[ci];
      } else {
        ++total_anomalies;
        std::string apfx = std::string(anom_dir) + "/anomaly_" + std::to_string(total_cases);
        write_file_str((apfx + ".lrat").c_str(), mut_bytes);
        std::string cnf_bytes;
        read_file_str(cnf_path, cnf_bytes);
        write_file_str((apfx + ".cnf").c_str(), cnf_bytes);
        std::ostringstream meta;
        meta << "case_id=" << total_cases << "\ncategory=" << cats[ci]
             << "\nbase=" << (use8 ? "w8" : "w4") << "\ninfo=" << info
             << "\nsounio_verdict=" << sv << " (rc=" << src << ")"
             << "\ntwin_verdict=" << tv << " (rc=" << trc << ")\n";
        write_file_str((apfx + ".txt").c_str(), meta.str());
      }

      std::fprintf(ftsv, "%d\t%s\t%s\t%s\t%s\t%d\t%s\t%d\t%d\n",
                   total_cases, cats[ci], (use8 ? "w8" : "w4"), info.c_str(),
                   sv.c_str(), src, tv.c_str(), trc, agree ? 1 : 0);
    }
  }

  std::remove(tmp_lrat.c_str());
  std::fclose(ftsv);

  std::printf("L2_TOTAL=%d\nL2_AGREE=%d\nL2_ANOMALIES=%d\n", total_cases, total_agree, total_anomalies);
  for (int ci = 0; ci < 6; ++ci) {
    std::printf("CAT\t%s\ttotal=%d\tagree=%d\tverified=%d\trefuted=%d\tmalformed=%d\n",
                cats[ci], cat_total[ci], cat_agree[ci], cat_verified[ci], cat_refuted[ci], cat_malformed[ci]);
  }
  return total_anomalies == 0 ? 0 : 1;
}
