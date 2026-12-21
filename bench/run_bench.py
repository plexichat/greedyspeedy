#!/usr/bin/env python3
"""Run bench/gs_mbs over dictionaries and inputs, keep the best blocks.

Each case runs the benchmark process --runs times, checks that token count,
packed size, and pack mode are stable across runs, and reports the smallest
cycles/byte and the largest MB/s seen for each operation.

Example:
  python3 bench/run_bench.py --runs 16 \
    --case code16 code16.gsdc enwik300k.bin 100 400 \
    --case code16 code16.gsdc code_sample.txt 40 150
"""
import argparse
import os
import re
import subprocess
import sys

TOKEN_RE = re.compile(r"(\w+)=([0-9a-fA-F.]+|n/a)")


def parse_args():
    default_bin = "./gs_mbs.exe" if os.name == "nt" else "./gs_mbs"
    p = argparse.ArgumentParser(description="Run bench/gs_mbs cases and report best blocks.")
    p.add_argument("--bin", default=default_bin, help="path to the gs_mbs binary")
    p.add_argument("--runs", type=int, default=16, help="process runs per case (default 16)")
    p.add_argument("--affinity", default="0x1",
                   help="CPU mask passed as GS_AFF (default 0x1; empty string disables pinning)")
    p.add_argument("--case", nargs=5, action="append", default=[],
                   metavar=("LABEL", "DICT", "INPUT", "ENC_ITERS", "DEC_ITERS"),
                   help="benchmark case; repeat for each row")
    return p.parse_args()


def run_once(binary, case, env):
    label, dict_path, input_path, enc_iters, dec_iters = case
    cmd = [binary, dict_path, input_path, enc_iters, dec_iters]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        sys.stderr.write("case %s failed (exit %d): %s\n" %
                         (label, proc.returncode, proc.stderr.strip()))
        sys.exit(1)
    return dict(TOKEN_RE.findall(proc.stdout))


def best(rows, key, mode):
    vals = [float(r[key]) for r in rows if r.get(key, "n/a") != "n/a"]
    if not vals:
        return None
    return min(vals) if mode == "min" else max(vals)


def fmt(value, digits):
    return "n/a" if value is None else ("%.*f" % (digits, value))


def main():
    args = parse_args()
    if not args.case:
        sys.stderr.write("error: at least one --case is required\n")
        return 2
    env = dict(os.environ)
    if args.affinity:
        env["GS_AFF"] = args.affinity
    else:
        env.pop("GS_AFF", None)
    for case in args.case:
        label = case[0]
        rows = [run_once(args.bin, case, env) for _ in range(max(1, args.runs))]
        meta = [(r.get("tokens"), r.get("packed"), r.get("mode")) for r in rows]
        if any(m != meta[0] for m in meta):
            sys.stderr.write("case %s: metadata mismatch across runs: %r\n" % (label, meta))
            return 1
        print("%s enc_cpb=%s enc_mbs=%s pk_cpb=%s pk_mbs=%s in_cpb=%s in_mbs=%s "
              "tokens=%s packed=%s mode=%s" % (
                  label,
                  fmt(best(rows, "enc_cpb", "min"), 3),
                  fmt(best(rows, "enc_mbs", "max"), 1),
                  fmt(best(rows, "pk_cpb", "min"), 3),
                  fmt(best(rows, "pk_mbs", "max"), 1),
                  fmt(best(rows, "in_cpb", "min"), 3),
                  fmt(best(rows, "in_mbs", "max"), 1),
                  meta[0][0], meta[0][1], meta[0][2]))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
