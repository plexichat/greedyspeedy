#!/usr/bin/env python3
"""Refresh README benchmark tables and runner CPU model from benchmark.txt."""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"(\w+)=([0-9a-fA-F.]+|n/a)")
ROWS = [
    ("code16", "enwik"),
    ("code16", "code"),
    ("code16", "he"),
    ("code16", "ar"),
    ("code16", "req"),
    ("code32", "enwik"),
    ("code32", "code"),
    ("code32", "he"),
    ("code32", "ar"),
    ("code32", "req"),
]
LABELS = ["%s-%s" % row for row in ROWS]


def parse_benchmark(text):
    rows = {}
    cpu_model = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("cpu_model="):
            cpu_model = line.split("=", 1)[1].strip()
            continue
        if "enc_cpb=" in line and "pk_cpb=" in line and "in_cpb=" in line:
            parts = line.split()
            label = parts[0]
            if label not in LABELS:
                raise RuntimeError("unexpected benchmark label: %s" % label)
            if label in rows:
                raise RuntimeError("duplicate benchmark label: %s" % label)
            row = dict(TOKEN_RE.findall(" ".join(parts[1:])))
            for key in ("enc_cpb", "enc_mbs", "pk_cpb", "pk_mbs", "in_cpb", "in_mbs"):
                if key not in row:
                    raise RuntimeError("missing %s in benchmark output" % key)
            rows[label] = row
    return rows, cpu_model


def fmt_gbps(mbs_value):
    return "%.3f" % (float(mbs_value) / 1000.0)


def replace_row(section, dict_label, input_label, cols):
    pattern = re.compile(r"^\| %s \| %s \|.*$" % (dict_label, input_label), re.M)
    row = "| %s | %s | %s |" % (dict_label, input_label, " | ".join(cols))
    replaced, count = pattern.subn(row, section, count=1)
    if count != 1:
        raise RuntimeError("missing README row: %s/%s" % (dict_label, input_label))
    return replaced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", nargs="?", default="benchmark.txt")
    parser.add_argument("--readme", default=str(ROOT / "README.md"))
    args = parser.parse_args()

    text = Path(args.benchmark).read_text(encoding="utf-8-sig")
    rows, cpu_model = parse_benchmark(text)
    missing = [label for label in LABELS if label not in rows]
    if missing:
        raise RuntimeError("missing benchmark rows: %s" % ", ".join(missing))
    if not cpu_model:
        raise RuntimeError("missing cpu_model line in benchmark output")

    readme_path = Path(args.readme)
    original = readme_path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in original else "\n"
    readme = original.replace("\r\n", "\n")
    readme, cpu_count = re.subn(
        r"(GitHub Actions on `windows-latest` \()[^)]*(\))",
        lambda m: m.group(1) + cpu_model + m.group(2),
        readme, count=1)
    if cpu_count != 1:
        raise RuntimeError("missing runner CPU model sentence in README")

    start_encode = readme.index("### Greedy encode")
    start_decode = readme.index("### Detokenisation (auto pack mode)")
    end_decode = readme.index("The decode table uses", start_decode)
    encode = readme[start_encode:start_decode]
    decode = readme[start_decode:end_decode]

    for dict_label, input_label in ROWS:
        row = rows["%s-%s" % (dict_label, input_label)]
        encode = replace_row(
            encode, dict_label, input_label,
            ["%.3f" % float(row["enc_cpb"]), fmt_gbps(row["enc_mbs"])])
        decode = replace_row(
            decode, dict_label, input_label,
            ["%.3f" % float(row["pk_cpb"]), fmt_gbps(row["pk_mbs"]),
             "%.3f" % float(row["in_cpb"]), fmt_gbps(row["in_mbs"])])

    updated = readme[:start_encode] + encode + decode + readme[end_decode:]
    if newline != "\n":
        updated = updated.replace("\n", newline)
    if updated == original:
        print("README unchanged")
    else:
        with open(readme_path, "w", encoding="utf-8", newline="") as f:
            f.write(updated)
        print("README updated")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("update_readme: %s" % exc, file=sys.stderr)
        sys.exit(1)
