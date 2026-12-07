#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct RusageRow {
  int rc = -1;
  int64_t wall_ms = 0;
  int64_t wall_us = 0;
  int64_t maxrss_kib = 0;
};

struct CheckerOut {
  std::string verdict;
  int64_t hints = 0;
  int64_t cnf_clauses = 0;
  int64_t added = 0;
  int64_t deleted = 0;
  int64_t peak_live_clauses = 0;
  int64_t peak_live_lits = 0;
  int64_t check_ns = 0;
  int64_t peak_heap_bytes = 0;
};

struct WidthRow {
  int w = 0;
  int64_t vars = 0;
  int64_t cnf_clauses = 0;
  int64_t cnf_bytes = 0;
  std::string cnf_sha256;
  bool solved = false;
  int64_t lrat_bytes = 0;
  std::string lrat_sha256;
  RusageRow solver;
  RusageRow sounio_ru;
  RusageRow twin_ru;
  RusageRow cakelpr_ru;
  CheckerOut sounio;
  CheckerOut twin;
  std::string cakelpr_verdict;
};

bool parse_kv_line(const std::string &line, CheckerOut &out) {
  std::istringstream iss(line);
  std::string tok;
  if (!(iss >> tok) || tok != "STATS") return false;
  while (iss >> tok) {
    size_t eq = tok.find('=');
    if (eq == std::string::npos) continue;
    std::string k = tok.substr(0, eq);
    int64_t v = std::stoll(tok.substr(eq + 1));
    if (k == "hints") out.hints = v;
    else if (k == "cnf_clauses") out.cnf_clauses = v;
    else if (k == "added") out.added = v;
    else if (k == "deleted") out.deleted = v;
    else if (k == "peak_live_clauses") out.peak_live_clauses = v;
    else if (k == "peak_live_lits") out.peak_live_lits = v;
    else if (k == "check_ns") out.check_ns = v;
    else if (k == "peak_heap_bytes") out.peak_heap_bytes = v;
  }
  return true;
}

bool read_checker_out(const std::string &path, CheckerOut &out) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  if (!std::getline(ifs, out.verdict)) return false;
  if (!out.verdict.empty() && out.verdict.back() == '\r') out.verdict.pop_back();
  std::string stats;
  if (std::getline(ifs, stats)) {
    parse_kv_line(stats, out);
  }
  return true;
}

struct OlsResult {
  double slope = 0.0;
  double intercept = 0.0;
  double se_slope = 0.0;
  double r2 = 0.0;
  size_t n = 0;
};

OlsResult compute_ols(const std::vector<double> &xs, const std::vector<double> &ys) {
  OlsResult res;
  res.n = xs.size();
  if (xs.size() < 2) return res;
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= static_cast<double>(xs.size());
  my /= static_cast<double>(ys.size());
  double sxx = 0.0, sxy = 0.0, syy = 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    double dx = xs[i] - mx;
    double dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  if (sxx <= 0.0) return res;
  res.slope = sxy / sxx;
  res.intercept = my - res.slope * mx;
  double sse = 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    double pred = res.intercept + res.slope * xs[i];
    double err = ys[i] - pred;
    sse += err * err;
  }
  if (xs.size() > 2) {
    res.se_slope = std::sqrt((sse / static_cast<double>(xs.size() - 2)) / sxx);
  }
  res.r2 = (syy > 0.0) ? (1.0 - sse / syy) : 1.0;
  return res;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s <work_dir> <rusage_tsv> <widths_tsv> <out_report_md>\n", argv[0]);
    return 2;
  }
  std::string work_dir = argv[1];
  std::string rusage_path = argv[2];
  std::string widths_path = argv[3];
  std::string report_path = argv[4];

  std::unordered_map<std::string, RusageRow> rmap;
  {
    std::ifstream ifs(rusage_path);
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string lbl;
      RusageRow row;
      if (iss >> lbl >> row.rc >> row.wall_ms >> row.wall_us >> row.maxrss_kib) {
        rmap[lbl] = row;
      }
    }
  }

  std::vector<WidthRow> rows;
  {
    std::ifstream ifs(widths_path);
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream iss(line);
      WidthRow wr;
      std::string solved_s;
      if (iss >> wr.w >> wr.vars >> wr.cnf_clauses >> wr.cnf_bytes >> wr.cnf_sha256 >> solved_s >> wr.lrat_bytes >> wr.lrat_sha256) {
        wr.solved = (solved_s == "1" || solved_s == "UNSAT");
        wr.solver = rmap["solve_w" + std::to_string(wr.w)];
        wr.sounio_ru = rmap["sounio_w" + std::to_string(wr.w)];
        wr.twin_ru = rmap["twin_w" + std::to_string(wr.w)];
        wr.cakelpr_ru = rmap["cakelpr_w" + std::to_string(wr.w)];
        read_checker_out(work_dir + "/sounio_w" + std::to_string(wr.w) + ".out", wr.sounio);
        read_checker_out(work_dir + "/twin_w" + std::to_string(wr.w) + ".out", wr.twin);
        std::ifstream ck(work_dir + "/cakelpr_w" + std::to_string(wr.w) + ".out");
        if (ck) {
          std::getline(ck, wr.cakelpr_verdict);
          if (!wr.cakelpr_verdict.empty() && wr.cakelpr_verdict.back() == '\r') wr.cakelpr_verdict.pop_back();
        }
        rows.push_back(std::move(wr));
      }
    }
  }

  std::vector<double> log_h, log_s_int, log_t_int, log_s_ext, log_t_ext;
  std::vector<double> peak_c, peak_rss_kib, peak_heap_b;
  double max_ratio_int = 0.0;
  double max_ratio_ext = 0.0;
  int64_t max_sounio_rss_kib = 0;
  int first_solver_dom_w = -1;

  for (const auto &r : rows) {
    if (!r.solved) continue;
    double h = static_cast<double>(r.sounio.hints);
    if (h > 0 && r.sounio.check_ns > 0 && r.twin.check_ns > 0) {
      log_h.push_back(std::log(h));
      log_s_int.push_back(std::log(static_cast<double>(r.sounio.check_ns)));
      log_t_int.push_back(std::log(static_cast<double>(r.twin.check_ns)));
      log_s_ext.push_back(std::log(static_cast<double>(std::max<int64_t>(1, r.sounio_ru.wall_us))));
      log_t_ext.push_back(std::log(static_cast<double>(std::max<int64_t>(1, r.twin_ru.wall_us))));
      double ri = static_cast<double>(r.sounio.check_ns) / static_cast<double>(r.twin.check_ns);
      double re = static_cast<double>(r.sounio_ru.wall_us) / static_cast<double>(std::max<int64_t>(1, r.twin_ru.wall_us));
      if (ri > max_ratio_int) max_ratio_int = ri;
      if (re > max_ratio_ext) max_ratio_ext = re;
    }
    peak_c.push_back(static_cast<double>(r.sounio.peak_live_clauses));
    peak_rss_kib.push_back(static_cast<double>(r.sounio_ru.maxrss_kib));
    peak_heap_b.push_back(static_cast<double>(r.sounio.peak_heap_bytes));
    if (r.sounio_ru.maxrss_kib > max_sounio_rss_kib) max_sounio_rss_kib = r.sounio_ru.maxrss_kib;
    if (first_solver_dom_w < 0 && r.solver.wall_us > r.sounio_ru.wall_us) {
      first_solver_dom_w = r.w;
    }
  }

  OlsResult ols_s_int = compute_ols(log_h, log_s_int);
  OlsResult ols_t_int = compute_ols(log_h, log_t_int);
  OlsResult ols_s_ext = compute_ols(log_h, log_s_ext);
  OlsResult ols_t_ext = compute_ols(log_h, log_t_ext);
  OlsResult rss_lin = compute_ols(peak_c, peak_rss_kib);
  OlsResult heap_lin = compute_ols(peak_c, peak_heap_b);

  FILE *out = std::fopen(report_path.c_str(), "w");
  if (!out) return 2;
  std::fprintf(out, "## Scaling Summary (Machine-Generated)\n\n");
  std::fprintf(out, "| w | Vars | CNF Clauses | LRAT Bytes | Added | Deleted | Total Hints H | Peak Live Clauses | Solver ms | Sounio ms (ext/int) | Twin ms (ext/int) | Ratio (int/ext) | Sounio MaxRSS KiB | Twin MaxRSS KiB | cake_lpr ms / MaxRSS KiB | Verdicts |\n");
  std::fprintf(out, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
  for (const auto &r : rows) {
    if (!r.solved) {
      std::fprintf(out, "| %d | %lld | %lld | - | - | - | - | - | %lld (rc=%d) | - | - | - | - | - | - | TIMEOUT/UNSOLVED |\n",
                   r.w, (long long)r.vars, (long long)r.cnf_clauses,
                   (long long)r.solver.wall_ms, r.solver.rc);
      continue;
    }
    double s_int_ms = r.sounio.check_ns / 1e6;
    double t_int_ms = r.twin.check_ns / 1e6;
    double s_ext_ms = r.sounio_ru.wall_us / 1000.0;
    double t_ext_ms = r.twin_ru.wall_us / 1000.0;
    double ri = (r.twin.check_ns > 0) ? (double)r.sounio.check_ns / (double)r.twin.check_ns : 0.0;
    double re = (r.twin_ru.wall_us > 0) ? (double)r.sounio_ru.wall_us / (double)r.twin_ru.wall_us : 0.0;
    std::fprintf(out, "| %d | %lld | %lld | %lld | %lld | %lld | %lld | %lld | %.3f | %.3f / %.3f | %.3f / %.3f | %.2fx / %.2fx | %ld | %ld | %.3f / %ld | %s / %s / %s |\n",
                 r.w, (long long)r.vars, (long long)r.cnf_clauses, (long long)r.lrat_bytes,
                 (long long)r.sounio.added, (long long)r.sounio.deleted, (long long)r.sounio.hints,
                 (long long)r.sounio.peak_live_clauses,
                 r.solver.wall_us / 1000.0, s_ext_ms, s_int_ms, t_ext_ms, t_int_ms,
                 ri, re,
                 r.sounio_ru.maxrss_kib, r.twin_ru.maxrss_kib,
                 r.cakelpr_ru.wall_us / 1000.0, r.cakelpr_ru.maxrss_kib,
                 r.sounio.verdict.c_str(), r.twin.verdict.c_str(),
                 r.cakelpr_verdict.empty() ? "N/A" : r.cakelpr_verdict.c_str());
  }
  std::fprintf(out, "\n### Regressions\n\n");
  std::fprintf(out, "- L3 Sounio internal `check_ns` vs `H`: slope=%.4f (SE=%.4f, R2=%.5f, n=%zu)\n",
               ols_s_int.slope, ols_s_int.se_slope, ols_s_int.r2, ols_s_int.n);
  std::fprintf(out, "- L3 Twin internal `check_ns` vs `H`: slope=%.4f (SE=%.4f, R2=%.5f, n=%zu)\n",
               ols_t_int.slope, ols_t_int.se_slope, ols_t_int.r2, ols_t_int.n);
  std::fprintf(out, "- L3 Sounio external `wall_us` vs `H`: slope=%.4f (SE=%.4f, R2=%.5f, n=%zu)\n",
               ols_s_ext.slope, ols_s_ext.se_slope, ols_s_ext.r2, ols_s_ext.n);
  std::fprintf(out, "- L3 Twin external `wall_us` vs `H`: slope=%.4f (SE=%.4f, R2=%.5f, n=%zu)\n",
               ols_t_ext.slope, ols_t_ext.se_slope, ols_t_ext.r2, ols_t_ext.n);
  std::fprintf(out, "- L4 Max ratio (internal): %.3fx; Max ratio (external): %.3fx (bound: <= 30.0x)\n",
               max_ratio_int, max_ratio_ext);
  std::fprintf(out, "- L5 Sounio MaxRSS (KiB) vs peak_live_clauses: intercept=%.2f KiB, slope=%.4f KiB/clause, R2=%.5f; max MaxRSS=%lld KiB (%.4f GiB <= 8.0 GiB)\n",
               rss_lin.intercept, rss_lin.slope, rss_lin.r2,
               (long long)max_sounio_rss_kib, max_sounio_rss_kib / (1024.0 * 1024.0));
  std::fprintf(out, "- L5 Sounio tracked peak_heap_bytes vs peak_live_clauses: intercept=%.2f B, slope=%.2f B/clause, R2=%.5f\n",
               heap_lin.intercept, heap_lin.slope, heap_lin.r2);
  std::fprintf(out, "- L6 First width where solver wall_us > sounio wall_us: w=%d\n", first_solver_dom_w);
  std::fclose(out);
  return 0;
}
