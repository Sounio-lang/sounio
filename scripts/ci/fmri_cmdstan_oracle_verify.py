#!/usr/bin/env python3
"""Pinned CmdStan v2.36.0 oracle verification for ADR-036 Stations S3, S5, S6."""

import argparse
import concurrent.futures
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile


def run_cmd(cmd, env=None, capture=True):
    res = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )
    if res.returncode != 0:
        sys.stderr.write(f"Command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stdout:
            sys.stderr.write(res.stdout + "\n")
        if res.stderr:
            sys.stderr.write(res.stderr + "\n")
        sys.exit(1)
    return res.stdout


def parse_stan_csv_draws(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    return rows[0], rows[1:]


def quantile(sorted_vals, q):
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    w = pos - lo
    return sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w


def verify_s3(s3_out_path, oracles_dir, cmdstan_dir, work_dir, env):
    with open(s3_out_path) as f:
        txt = f.read()
    ys = [float(x) for x in re.findall(r"^S3_DATA300\s+\d+\s+([-0-9.eE+]+)", txt, re.M)]
    if len(ys) != 300:
        raise RuntimeError(f"Expected 300 S3_DATA300 rows, got {len(ys)}")
    sio = {
        k: float(v)
        for k, v in re.findall(r"^(S3_FIT300_(?:MU|SIGMA|TAU|SE_MU|SE_SIG|SE_TAU))=(\S+)", txt, re.M)
    }

    data_path = os.path.join(work_dir, "s3_data.json")
    opt_csv = os.path.join(work_dir, "s3_opt.csv")
    nuts_csv = os.path.join(work_dir, "s3_nuts.csv")
    with open(data_path, "w") as f:
        json.dump({"N": len(ys), "y": ys}, f)

    exe = os.path.join(oracles_dir, "s3_exgaussian")
    run_cmd([exe, "optimize", "algorithm=lbfgs", "tol_rel_grad=1e-9", "tol_grad=1e-9",
             "random", "seed=20261210", "data", f"file={data_path}",
             "output", f"file={opt_csv}", "sig_figs=15"], env=env)
    run_cmd([exe, "sample", "num_samples=2000", "num_warmup=1000", "random", "seed=20261210",
             "data", f"file={data_path}", "output", f"file={nuts_csv}"], env=env)

    hdr, opt_rows = parse_stan_csv_draws(opt_csv)
    opt = {h: float(v) for h, v in zip(hdr, opt_rows[0])}
    print(f"S3_SIO      mu={sio['S3_FIT300_MU']:.12f} sigma={sio['S3_FIT300_SIGMA']:.12f} tau={sio['S3_FIT300_TAU']:.12f}")
    print(f"S3_STAN_OPT mu={opt['mu']:.12f} sigma={opt['sigma']:.12f} tau={opt['tau']:.12f}")
    for k, sk in [("mu", "S3_FIT300_MU"), ("sigma", "S3_FIT300_SIGMA"), ("tau", "S3_FIT300_TAU")]:
        rel = abs(opt[k] - sio[sk]) / abs(opt[k])
        print(f"S3_OPT_REL_DIFF {k}={rel:.3e}")
        if rel >= 1e-4:
            raise RuntimeError(f"S3 optimizing relative diff too large for {k}: {rel}")

    sum_txt = run_cmd([os.path.join(cmdstan_dir, "bin", "stansummary"), nuts_csv, "--sig_figs=8"], env=env)
    nuts_sd = {}
    for line in sum_txt.splitlines():
        parts = line.split()
        if parts and parts[0] in ("mu", "sigma", "tau"):
            nuts_sd[parts[0]] = float(parts[3])
    for k, sek in [("mu", "S3_FIT300_SE_MU"), ("sigma", "S3_FIT300_SE_SIG"), ("tau", "S3_FIT300_SE_TAU")]:
        ratio = nuts_sd[k] / sio[sek]
        print(f"S3_NUTS_SD_OVER_SE {k}: sd={nuts_sd[k]:.6f} se={sio[sek]:.6f} ratio={ratio:.6f}")
        if not (0.9 <= ratio <= 1.1):
            raise RuntimeError(f"S3 NUTS SD / Hessian SE out of [0.9, 1.1] for {k}: {ratio}")
    print("CMDSTAN_S3_ORACLE_PASS")


def verify_s5(s5_out_path, oracles_dir, work_dir, env):
    with open(s5_out_path) as f:
        txt = f.read()
    rows = re.findall(
        r"^S5_DATA120\s+\d+\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)",
        txt,
        re.M,
    )
    if len(rows) != 120:
        raise RuntimeError(f"Expected 120 S5_DATA120 rows, got {len(rows)}")
    X = [[1.0, float(a), float(b)] for a, b, _ in rows]
    y = [float(c) for _, _, c in rows]
    sio_b = [float(re.search(rf"^S5_GL_BETA_{i}=(\S+)", txt, re.M).group(1)) for i in range(3)]

    data_path = os.path.join(work_dir, "s5_data.json")
    opt_csv = os.path.join(work_dir, "s5_opt.csv")
    with open(data_path, "w") as f:
        json.dump({"N": 120, "P": 3, "X": X, "y": y}, f)

    exe = os.path.join(oracles_dir, "s5_gamma_log_glm")
    run_cmd([exe, "optimize", "algorithm=lbfgs", "tol_rel_obj=10000", "tol_rel_grad=1e-9",
             "tol_grad=1e-9", "history_size=10",
             "random", "seed=20261210", "data", f"file={data_path}",
             "output", f"file={opt_csv}", "sig_figs=15"], env=env)
    hdr, opt_rows = parse_stan_csv_draws(opt_csv)
    opt = {h: float(v) for h, v in zip(hdr, opt_rows[0])}
    stan_b = [opt[f"beta.{i + 1}"] for i in range(3)]
    max_rel = 0.0
    for i in range(3):
        rel = abs(stan_b[i] - sio_b[i]) / max(1.0, abs(stan_b[i]))
        max_rel = max(max_rel, rel)
        print(f"S5_GLM beta[{i}]: sio={sio_b[i]:.12f} stan_opt={stan_b[i]:.12f} rel_diff={rel:.3e}")
    if max_rel >= 1e-6:
        raise RuntimeError(f"S5 CmdStan optimizing rel_diff too large: {max_rel}")
    print(f"CMDSTAN_S5_ORACLE_PASS max_rel_diff={max_rel:.3e}")


def run_s6_single_nuts(exe, data_path, out_csv, seed, env):
    run_cmd([exe, "sample", "num_samples=1000", "num_warmup=500", "adapt", "delta=0.9",
             "random", f"seed={seed}", "data", f"file={data_path}", "output", f"file={out_csv}"],
            env=env)
    hdr, draws = parse_stan_csv_draws(out_csv)
    bidx = hdr.index("beta")
    betas = sorted(float(r[bidx]) for r in draws)
    mean = sum(betas) / len(betas)
    q025 = quantile(betas, 0.025)
    q975 = quantile(betas, 0.975)
    return mean, q025, q975


def verify_s6(s6_out_path, oracles_dir, cmdstan_dir, work_dir, env, coverage_reps):
    with open(s6_out_path) as f:
        txt = f.read()
    rows = re.findall(r"^S6_DATA200\s+\d+\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", txt, re.M)
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 S6_DATA200 rows, got {len(rows)}")
    sig_u = float(re.search(r"^S6_SIGMA_U=(\S+)", txt, re.M).group(1))
    naive = float(re.search(r"^S6_NAIVE_SLOPE=(\S+)", txt, re.M).group(1))
    dis = float(re.search(r"^S6_DISATT_SLOPE=(\S+)", txt, re.M).group(1))
    dis_se = float(re.search(r"^S6_DISATT_SE=(\S+)", txt, re.M).group(1))
    simex = float(re.search(r"^S6_SIMEX_SLOPE=(\S+)", txt, re.M).group(1))

    data_path = os.path.join(work_dir, "s6_data.json")
    nuts_csv = os.path.join(work_dir, "s6_nuts.csv")
    with open(data_path, "w") as f:
        json.dump(
            {
                "N": 200,
                "x_obs": [float(a) for a, _ in rows],
                "y": [float(b) for _, b in rows],
                "sigma_u": sig_u,
            },
            f,
        )

    exe = os.path.join(oracles_dir, "s6_eiv_latent")
    run_cmd([exe, "sample", "num_samples=2000", "num_warmup=1000", "adapt", "delta=0.95",
             "random", "seed=20261210", "data", f"file={data_path}", "output", f"file={nuts_csv}"],
            env=env)
    hdr, draws = parse_stan_csv_draws(nuts_csv)
    bidx = hdr.index("beta")
    betas = sorted(float(r[bidx]) for r in draws)
    mean = sum(betas) / len(betas)
    sd = math.sqrt(sum((b - mean) ** 2 for b in betas) / (len(betas) - 1))
    q025 = quantile(betas, 0.025)
    q975 = quantile(betas, 0.975)
    print(f"S6_STAN_NUTS beta: mean={mean:.6f} sd={sd:.6f} 95%CrI=[{q025:.6f}, {q975:.6f}]")
    print(f"S6_SIO naive={naive:.6f} disatt={dis:.6f} (se={dis_se:.6f}) simex={simex:.6f}")
    if not (q025 <= 2.0 <= q975):
        raise RuntimeError(f"S6_DATA200 true beta=2.0 outside 95% Bayesian CrI [{q025}, {q975}]")
    if abs(mean - dis) >= 2.5 * sd:
        raise RuntimeError(f"S6 Stan mean={mean} diverges from Sounio disatt={dis}")

    # Synthetic 40-rep coverage check (lambda=0.6, beta_true=2.0, N=200)
    if coverage_reps > 0:
        lam = 0.6
        su = math.sqrt((1.0 - lam) / lam)
        sy = 0.6
        rng = random.Random(20261210)
        rep_tasks = []
        for r in range(coverage_reps):
            xo, yv = [], []
            for _ in range(200):
                xt = rng.gauss(0.0, 1.0)
                xo.append(xt + rng.gauss(0.0, su))
                yv.append(1.0 + 2.0 * xt + rng.gauss(0.0, sy))
            dp = os.path.join(work_dir, f"s6_rep_{r}.json")
            cp = os.path.join(work_dir, f"s6_rep_{r}.csv")
            with open(dp, "w") as f:
                json.dump({"N": 200, "x_obs": xo, "y": yv, "sigma_u": su}, f)
            rep_tasks.append((dp, cp, 3000 + r))

        covered = 0
        means = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(run_s6_single_nuts, exe, dp, cp, sd_i, env) for dp, cp, sd_i in rep_tasks]
            for fut in concurrent.futures.as_completed(futs):
                m, lo, hi = fut.result()
                means.append(m)
                if lo <= 2.0 <= hi:
                    covered += 1
        cov_rate = covered / coverage_reps
        mean_est = sum(means) / len(means)
        print(f"S6_STAN_COVERAGE reps={coverage_reps} covered={covered} rate={cov_rate:.3f} mean_beta={mean_est:.4f}")
        if not (0.85 <= cov_rate <= 1.00):
            raise RuntimeError(f"CmdStan S6 95% CrI coverage out of nominal range: {cov_rate}")

    print("CMDSTAN_S6_ORACLE_PASS")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s3-out", required=True)
    p.add_argument("--s5-out", required=True)
    p.add_argument("--s6-out", required=True)
    p.add_argument("--oracles-dir", default="/orangefs/training/cmdstan/oracles")
    p.add_argument("--cmdstan-dir", default="/orangefs/training/cmdstan/cmdstan-2.36.0")
    p.add_argument("--s6-coverage-reps", type=int, default=40)
    args = p.parse_args()

    env = os.environ.copy()
    tbb = os.path.join(args.cmdstan_dir, "stan", "lib", "stan_math", "lib", "tbb")
    if os.path.isdir(tbb):
        env["LD_LIBRARY_PATH"] = f"{tbb}:{env.get('LD_LIBRARY_PATH', '')}"

    with tempfile.TemporaryDirectory() as work_dir:
        verify_s3(args.s3_out, args.oracles_dir, args.cmdstan_dir, work_dir, env)
        verify_s5(args.s5_out, args.oracles_dir, work_dir, env)
        verify_s6(args.s6_out, args.oracles_dir, args.cmdstan_dir, work_dir, env, args.s6_coverage_reps)
    print("CMDSTAN_ALL_ORACLES_PASS")


if __name__ == "__main__":
    main()
