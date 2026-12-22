#!/usr/bin/env python3
"""Paired A/B check of decode throughput against a baseline git revision.

Builds gs_mbs from the baseline revision and from the current tree with the
same CMake configuration, runs them alternately on the benchmark cases, and
reports median current/baseline cycles-per-byte ratios.  A ratio below 1 means
the current build is faster.  The unknown-length pass runs the u16 decode with
expected_len = -1, which exercises the fused decode path.  The check fails if
the known median ratio exceeds 1.02, the unknown median ratio exceeds 0.50,
the worst unknown case ratio exceeds 0.60, or the worst non-req known case
ratio exceeds 1.12.
"""
import argparse
import io
import os
import re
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
    parser.add_argument("--max-known-ratio", type=float, default=1.02)
    parser.add_argument("--max-unknown-ratio", type=float, default=0.50)
    parser.add_argument("--max-unknown-case-ratio", type=float, default=0.60)
    parser.add_argument("--max-known-case-ratio", type=float, default=1.12)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    base_env = dict(os.environ)
    base_env.pop("GS_DECODE_UNKNOWN", None)
    if args.affinity:
        base_env["GS_AFF"] = args.affinity
    unknown_env = dict(base_env)
    unknown_env["GS_DECODE_UNKNOWN"] = "1"

    with tempfile.TemporaryDirectory(prefix="gs_ab_") as tmp:
        tmp = Path(tmp)
        base_src = tmp / "base-src"
        base_src.mkdir()
        extract_ref(args.base_ref, base_src)
        # Use the same benchmark harness (including GS_DECODE_UNKNOWN) for both
        # builds so the comparison only changes the library code.
        (base_src / "bench" / "gs_mbs.c").write_bytes((ROOT / "bench" / "gs_mbs.c").read_bytes())
        print("building baseline %s..." % args.base_ref[:7], flush=True)
        base_bin = build(base_src, tmp / "base-build")
        print("building current...", flush=True)
        cur_bin = build(ROOT, tmp / "cur-build")
        bin_map = {"base": base_bin, "cur": cur_bin}

        rows = []
        known_all = []
        unknown_all = []
        for case in CASES:
            label = case[0]
            known = {"pk": [], "in": []}
            unknown = []
            meta = None
            for round_no in range(args.rounds):
                order = ("cur", "base") if round_no % 2 == 0 else ("base", "cur")
                for mode, run_env in (("known", base_env), ("unknown", unknown_env)):
                    result = {name: bench_once(bin_map[name], case, run_env)
                              for name in order}
                    cur, base = result["cur"], result["base"]
                    cur_meta = (cur["tokens"], cur["packed"], cur["mode"])
                    base_meta = (base["tokens"], base["packed"], base["mode"])
                    if cur_meta != base_meta:
                        raise RuntimeError("%s metadata mismatch: %r vs %r" %
                                           (label, cur_meta, base_meta))
                    if meta is None:
                        meta = cur_meta
                    elif cur_meta != meta:
                        raise RuntimeError("%s metadata changed across runs" % label)
                    if mode == "known":
                        known["pk"].append(float(cur["pk_cpb"]) / float(base["pk_cpb"]))
                        known["in"].append(float(cur["in_cpb"]) / float(base["in_cpb"]))
                    else:
                        unknown.append(float(cur["in_cpb"]) / float(base["in_cpb"]))
            pk_med = statistics.median(known["pk"])
            in_med = statistics.median(known["in"])
            unk_med = statistics.median(unknown)
            rows.append((label, pk_med, in_med, unk_med))
            known_all.extend((pk_med, in_med))
            unknown_all.append(unk_med)
            print("%-13s pk_ratio=%.3f in_ratio=%.3f unknown_ratio=%.3f" %
                  (label, pk_med, in_med, unk_med), flush=True)

        known_overall = statistics.median(known_all)
        unknown_overall = statistics.median(unknown_all)
        unknown_case_max = max(row[3] for row in rows)
        known_case_max = max(max(row[1], row[2]) for row in rows
                             if not row[0].endswith("-req"))
        print("known median current/baseline ratio: %.3f (lower is faster)" %
              known_overall, flush=True)
        print("unknown-length median current/baseline ratio: %.3f (lower is faster)" %
              unknown_overall, flush=True)
        print("worst unknown-length case ratio: %.3f" % unknown_case_max, flush=True)
        print("worst non-req known case ratio: %.3f" % known_case_max, flush=True)
        if args.output:
            text = "\n".join(
                "%-13s pk_ratio=%.4f in_ratio=%.4f unknown_ratio=%.4f" % row
                for row in rows)
            text += ("\nknown_median=%.4f\nunknown_median=%.4f\nunknown_case_max=%.4f\n"
                     "known_case_max=%.4f\n") % (
                known_overall, unknown_overall, unknown_case_max, known_case_max)
            Path(args.output).write_text(text, encoding="utf-8")
        failed = False
        if known_overall > args.max_known_ratio:
            print("decode A/B check failed: known median %.3f > %.3f" %
                  (known_overall, args.max_known_ratio), file=sys.stderr)
            failed = True
        if unknown_overall > args.max_unknown_ratio:
            print("decode A/B check failed: unknown median %.3f > %.3f" %
                  (unknown_overall, args.max_unknown_ratio), file=sys.stderr)
            failed = True
        if unknown_case_max > args.max_unknown_case_ratio:
            print("decode A/B check failed: worst unknown case %.3f > %.3f" %
                  (unknown_case_max, args.max_unknown_case_ratio), file=sys.stderr)
            failed = True
        if known_case_max > args.max_known_case_ratio:
            print("decode A/B check failed: worst non-req known case %.3f > %.3f" %
                  (known_case_max, args.max_known_case_ratio), file=sys.stderr)
            failed = True
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
