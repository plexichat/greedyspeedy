#!/usr/bin/env python3
"""Paired A/B check of decode throughput against a baseline git revision.

Builds gs_mbs from the baseline revision and from the current tree with the
same CMake configuration, runs them alternately on the benchmark cases, and
reports the median current/baseline cycles-per-byte ratio.  A ratio below 1
means the current build is faster.
"""
import argparse
import io
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"(\w+)=([0-9a-fA-F.]+|n/a)")
CASES = [
    ("code16-enwik", "bench/data/code16.gsdc", "bench/data/enwik300k.bin", "100", "400"),
    ("code16-code", "bench/data/code16.gsdc", "bench/data/code_sample.txt", "40", "150"),
    ("code16-he", "bench/data/code16.gsdc", "bench/data/he.txt", "200", "600"),
    ("code16-ar", "bench/data/code16.gsdc", "bench/data/ar.txt", "100", "400"),
    ("code16-req", "bench/data/code16.gsdc", "bench/data/req.bin", "8000", "40000"),
    ("code32-enwik", "bench/data/code32.gsdc", "bench/data/enwik300k.bin", "100", "400"),
    ("code32-code", "bench/data/code32.gsdc", "bench/data/code_sample.txt", "40", "150"),
    ("code32-he", "bench/data/code32.gsdc", "bench/data/he.txt", "200", "600"),
    ("code32-ar", "bench/data/code32.gsdc", "bench/data/ar.txt", "100", "400"),
    ("code32-req", "bench/data/code32.gsdc", "bench/data/req.bin", "8000", "40000"),
]


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, **kw)


def find_binary(build_dir):
    for rel in ("Release/gs_mbs.exe", "gs_mbs.exe", "Release/gs_mbs", "gs_mbs"):
        path = build_dir / rel
        if path.exists():
            return path
    raise RuntimeError("gs_mbs binary not found in %s" % build_dir)


def build(src_dir, build_dir):
    run(["cmake", "-S", str(src_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        stdout=subprocess.DEVNULL)
    run(["cmake", "--build", str(build_dir), "--config", "Release", "--target", "gs_mbs"],
        stdout=subprocess.DEVNULL)
    return find_binary(build_dir)


def extract_ref(ref, dest):
    archive = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=tar", ref])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def parse_output(stdout):
    row = dict(TOKEN_RE.findall(stdout))
    for key in ("pk_cpb", "in_cpb", "tokens", "packed", "mode"):
        if key not in row:
            raise RuntimeError("missing %s in benchmark output" % key)
    return row


def bench_once(binary, case, env):
    label, dict_rel, input_rel, enc_iters, dec_iters = case
    proc = subprocess.run(
        [str(binary), str(ROOT / dict_rel), str(ROOT / input_rel), enc_iters, dec_iters],
        capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError("%s failed: %s" % (label, proc.stderr.strip()))
    return parse_output(proc.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", default="5c6227ad38618938112e06ead9d0cf16a1f37335")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--affinity", default="0x1")
    parser.add_argument("--max-median-ratio", type=float, default=1.0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    env = dict(os.environ)
    if args.affinity:
        env["GS_AFF"] = args.affinity

    with tempfile.TemporaryDirectory(prefix="gs_ab_") as tmp:
        tmp = Path(tmp)
        base_src = tmp / "base-src"
        base_src.mkdir()
        extract_ref(args.base_ref, base_src)
        print("building baseline %s..." % args.base_ref[:7], flush=True)
        base_bin = build(base_src, tmp / "base-build")
        print("building current...", flush=True)
        cur_bin = build(ROOT, tmp / "cur-build")

        rows = []
        for case in CASES:
            label = case[0]
            ratios = {"pk": [], "in": []}
            meta = None
            for round_no in range(args.rounds):
                if round_no % 2 == 0:
                    cur = bench_once(cur_bin, case, env)
                    base = bench_once(base_bin, case, env)
                else:
                    base = bench_once(base_bin, case, env)
                    cur = bench_once(cur_bin, case, env)
                cur_meta = (cur["tokens"], cur["packed"], cur["mode"])
                base_meta = (base["tokens"], base["packed"], base["mode"])
                if cur_meta != base_meta:
                    raise RuntimeError("%s metadata mismatch: %r vs %r" %
                                       (label, cur_meta, base_meta))
                if meta is None:
                    meta = cur_meta
                elif cur_meta != meta:
                    raise RuntimeError("%s metadata changed across runs" % label)
                ratios["pk"].append(float(cur["pk_cpb"]) / float(base["pk_cpb"]))
                ratios["in"].append(float(cur["in_cpb"]) / float(base["in_cpb"]))
            pk_med = statistics.median(ratios["pk"])
            in_med = statistics.median(ratios["in"])
            rows.append((label, pk_med, in_med))
            print("%-13s pk_ratio=%.3f in_ratio=%.3f" % (label, pk_med, in_med), flush=True)

        all_ratios = [r for _, pk, inn in rows for r in (pk, inn)]
        overall = statistics.median(all_ratios)
        print("median current/baseline ratio: %.3f (lower is faster)" % overall, flush=True)
        if args.output:
            Path(args.output).write_text(
                "\n".join("%-13s pk_ratio=%.4f in_ratio=%.4f" % row for row in rows) +
                "\nmedian_ratio=%.4f\n" % overall, encoding="utf-8")
        if overall > args.max_median_ratio:
            print("decode A/B check failed: median ratio %.3f > %.3f" %
                  (overall, args.max_median_ratio), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
