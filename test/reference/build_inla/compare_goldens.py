#!/usr/bin/env python3
"""Compare the golden files of two runs (see run_goldens.sh) for exact equality.

    compare_goldens.py <dirA> <dirB> [--detail N]

Every JSON file present in either directory is compared after dropping
`reference.binary` and `reference.fmesher` (which name the inla program and the
fmesher and inlabru builds). Numbers are compared as the
doubles they encode, so equal files are bit-identical results. For files that
differ, the paths of the first N differing values are printed with their
values and relative differences. Exit status 1 if any file differs or exists
in only one directory.
"""
import json
import math
import os
import sys


def load(path):
    with open(path) as f:
        obj = json.load(f)
    if isinstance(obj, dict) and isinstance(obj.get("reference"), dict):
        obj["reference"].pop("binary", None)
        obj["reference"].pop("fmesher", None)
    return obj


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, a.get(k, "<absent>"), b.get(k, "<absent>"), None))
            else:
                walk(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "len %d" % len(a), "len %d" % len(b), None))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        if a != b:
            fa, fb = float(a), float(b)
            rel = abs(fa - fb) / max(abs(fa), abs(fb), 1e-300) if math.isfinite(fa) and math.isfinite(fb) else None
            out.append((path, a, b, rel))
    elif a != b:
        out.append((path, a, b, None))


def main():
    args = sys.argv[1:]
    detail = 5
    if "--detail" in args:
        i = args.index("--detail")
        detail = int(args[i + 1])
        del args[i:i + 2]
    da, db = args
    fa = {f for f in os.listdir(da) if f.endswith(".json")}
    fb = {f for f in os.listdir(db) if f.endswith(".json")}
    bad = 0
    same = []
    for f in sorted(fa | fb):
        if f not in fa or f not in fb:
            print("ONLY IN %s: %s" % (da if f in fa else db, f))
            bad += 1
            continue
        a, b = load(os.path.join(da, f)), load(os.path.join(db, f))
        diffs = []
        walk(a, b, "", diffs)
        if not diffs:
            same.append(f)
            continue
        bad += 1
        rels = [d[3] for d in diffs if d[3] is not None]
        print("DIFFERS %s: %d values, max rel %.3g" % (f, len(diffs), max(rels) if rels else float("nan")))
        for p, x, y, rel in diffs[:detail]:
            print("    %s: %r vs %r%s" % (p, x, y, "" if rel is None else " (rel %.3g)" % rel))
    print("identical: %d, differing or missing: %d" % (len(same), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
