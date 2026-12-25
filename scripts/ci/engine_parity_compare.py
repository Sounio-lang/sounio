"""Strict, path-keyed accounting for the two-engine nightly."""
from pathlib import Path
import sys

FAILURES = {"DIVERGE", "MADAROS-ONLY", "LEAN-ONLY", "NEITHER", "TIMEOUT",
            "NONDETERMINISTIC"}


def read_rows(path, *, baseline=False):
    rows = {}
    for line in path.read_text().splitlines():
        verdict, name = line.split("\t")
        if not name or name in rows:
            raise ValueError(f"{path}: missing or duplicate path {name!r}")
        if verdict not in FAILURES and (baseline or verdict != "AGREE"):
            raise ValueError(f"{path}: invalid verdict {verdict!r}")
        rows[name] = verdict
    return rows


def compare(expected, results, baseline, scoped=False):
    paths = expected.read_text().splitlines()
    if not paths or "" in paths or len(paths) != len(set(paths)):
        raise ValueError("empty or duplicate selection")
    actual = read_rows(results)
    if set(paths) != actual.keys():
        raise ValueError(f"selection mismatch: {sorted(set(paths) ^ actual.keys())}")
    previous = read_rows(baseline, baseline=True)
    missing = set() if scoped else previous.keys() - actual.keys()
    fixed = []
    changed = []
    for name, verdict in sorted(actual.items()):
        before = previous.get(name)
        if verdict == "AGREE":
            if before:
                fixed.append((name, before))
        elif before != verdict:
            changed.append((name, before or "UNLISTED", verdict))
    return fixed, changed, sorted(missing)


def main():
    scope, selection, results, baseline = sys.argv[1:]
    if scope not in ("full", "subset", "retire"):
        raise ValueError("unknown scope")
    fixed, changed, missing = compare(Path(selection), Path(results), Path(baseline),
                                      scoped=scope == "subset")
    for name, old in fixed:
        print(f"  {old} -> AGREE\t{name}")
    for name, old, new in changed:
        print(f"  {old} -> {new}\t{name}")
    for name in missing:
        print(f"  missing from corpus\t{name}")
    print(f"[engine-parity] scope={scope} newly-agreeing={len(fixed)} "
          f"unexpected={len(changed)} missing={len(missing)}")
    if changed or missing:
        print("[engine-parity] FAIL: unexpected verdicts or missing programs", file=sys.stderr)
        return 1
    if scope == "retire" and fixed:
        reference = Path(baseline)
        retired = {name for name, _ in fixed}
        lines = reference.read_text().splitlines()
        reference.write_text("".join(line + "\n" for line in lines
                                     if line.split("\t")[1] not in retired))
    print(f"[engine-parity] PASS: no new engine divergences ({scope})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
