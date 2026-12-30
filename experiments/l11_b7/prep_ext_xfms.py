#!/usr/bin/env python3
"""L11/B7 run prep (data only; the pipeline itself is pure Sounio).

For each of the 30 ds003720 test runs, emit two little .f64 files
under <base>/l11-b7/prep/:

  sub-00S_run-0R_xfm_ras.f64       16 float64, row-major 4x4,
      T1w-RAS -> BOLD-RAS rigid from fMRIPrep's coregistration
      (from-boldref_to-T1w ITK txt, LPS, inverted and converted
      to RAS). The native driver scores this transform under
      its own BBR objective (the geometry falsifier); it is
      never used as an input to the native chain itself.
  sub-00S_run-0R_fd_fmriprep.f64   410 float64, the
      framewise_displacement column of the fMRIPrep confounds
      TSV (n/a -> 0, matching the first-row convention).

Standard library only. Usage: prep_ext_xfms.py <base>
where <base> is the tribe-music root (derivatives/fmriprep-25.2.8
and l11-b7/ under it).
"""
import csv
import os
import re
import struct
import sys


def parse_itk(path):
    txt = open(path).read()
    par = [float(x) for x in re.search(r"Parameters:\s*([-\d.eE+ ]+)", txt).group(1).split()]
    fix = [float(x) for x in re.search(r"FixedParameters:\s*([-\d.eE+ ]+)", txt).group(1).split()]
    return par[:9], par[9:12], fix[:3]


def mat33(par):
    return [par[0:3], par[3:6], par[6:9]]


def mv(M, v):
    return [sum(M[i][k] * v[k] for k in range(3)) for i in range(3)]


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def inv3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    cof = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    return [[cof[i][j] / det for j in range(3)] for i in range(3)]


def main():
    base = sys.argv[1]
    outdir = os.path.join(base, "l11-b7", "prep")
    os.makedirs(outdir, exist_ok=True)
    F = [[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]
    for s in range(1, 6):
        for r in range(1, 7):
            tag = f"sub-{s:03d}_run-{r:02d}"
            func = os.path.join(
                base, "derivatives", "fmriprep-25.2.8", f"sub-{s:03d}", "func"
            )
            par, t_lps, c_lps = parse_itk(
                os.path.join(
                    func,
                    f"sub-{s:03d}_task-Test_run-{r:02d}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt",
                )
            )
            M = mat33(par)
            R = mm(F, mm(M, F))  # LPS -> RAS rotation
            c = mv(F, c_lps)
            # ITK: y = R (x - c) + t + c  =>  y = R x + (t + c - R c)
            t = [a + b - d for a, b, d in zip(mv(F, t_lps), c, mv(R, c))]
            # boldref -> T1w; we need T1w -> boldref.
            Ri = inv3(R)
            ti = [-v for v in mv(Ri, t)]
            xfm = [
                Ri[0][0], Ri[0][1], Ri[0][2], ti[0],
                Ri[1][0], Ri[1][1], Ri[1][2], ti[1],
                Ri[2][0], Ri[2][1], Ri[2][2], ti[2],
                0.0, 0.0, 0.0, 1.0,
            ]
            with open(os.path.join(outdir, f"{tag}_xfm_ras.f64"), "wb") as fh:
                fh.write(struct.pack("<16d", *xfm))
            fd = []
            with open(
                os.path.join(
                    func, f"sub-{s:03d}_task-Test_run-{r:02d}_desc-confounds_timeseries.tsv"
                )
            ) as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    v = row["framewise_displacement"]
                    fd.append(0.0 if v in ("n/a", "") else float(v))
            assert len(fd) == 410, (tag, len(fd))
            with open(os.path.join(outdir, f"{tag}_fd_fmriprep.f64"), "wb") as fh:
                fh.write(struct.pack(f"<{len(fd)}d", *fd))
    print("prep ok:", len(os.listdir(outdir)), "files in", outdir)


if __name__ == "__main__":
    main()
