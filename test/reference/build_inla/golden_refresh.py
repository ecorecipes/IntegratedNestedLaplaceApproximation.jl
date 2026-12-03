#!/usr/bin/env python3
"""Which committed goldens a deterministic rerun changes, and how the tests
fare with the new versions. Tables for golden_refresh.md.

    golden_refresh.py select <committed> <official> <rmathjl> <out>
    golden_refresh.py report <out> <probe-old> <probe-new> [<md>]

`select` compares every committed golden with its rerun (run_goldens.sh):
the official program's, or rmathjl's where the two programs' differ (the
goldens of Rmath's arithmetic, which R-INLA built with Rmath_jll's library
reproduces). It writes <out>/stale.tsv, one row per committed golden, and the
chosen rerun of each changed golden to <out>/new/.

`report` takes two runs of probe_tests.jl, with the committed goldens and
with <out>/new/ swapped in, and attributes the new run's results to goldens:
a result belongs to the golden its test set (or an enclosing one) loaded
last before it, or, for a golden loaded at a file's top level, to every later
result of that file. The old run's results are matched to the new run's by
test set and position. A check is exact when its difference is zero. It
writes <out>/report.tsv (one row per changed golden), <out>/newly_exact.tsv
(test lines whose checks all became exact) and, given <md>, the tables of
golden_refresh.md.
"""
import collections
import csv
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_goldens import load, walk  # noqa: E402


# ---------------------------------------------------------------------------
def changed_fields(diffs):
    """Top-level fields that differ, with counts: 'output.summary_fixed (12)'."""
    c = collections.Counter()
    for p, _, _, _ in diffs:
        parts = [x.split("[")[0] for x in p.strip("/").split("/")]
        c[".".join(parts[:2]) if parts[0] in ("output", "inputs") and len(parts) > 1 else parts[0]] += 1
    return c


def select(committed, official, rmathjl, out):
    os.makedirs(os.path.join(out, "new"), exist_ok=True)
    rows = []
    for f in sorted(x for x in os.listdir(committed) if x.endswith(".json")):
        name = f[:-5]
        po, pr = os.path.join(official, f), os.path.join(rmathjl, f)
        if not os.path.exists(po):
            rows.append([name, "-", "not regenerated", 0, "", ""])
            continue
        source = "official"
        if os.path.exists(pr):
            d = []
            walk(load(po), load(pr), "", d)
            if d:
                source = "rmathjl"
        chosen = pr if source == "rmathjl" else po
        diffs = []
        walk(load(os.path.join(committed, f)), load(chosen), "", diffs)
        if not diffs:
            rows.append([name, source, "identical", 0, "", ""])
            continue
        rels = [r for *_, r in diffs if r is not None]
        fields = changed_fields(diffs)
        noise = all("noise" in k for k in fields)
        rows.append([name, source, "changed (noise only)" if noise else "changed", len(diffs),
                     "%.3g" % max(rels) if rels else "",
                     ", ".join("%s (%d)" % kv for kv in fields.most_common())])
        shutil.copy(chosen, os.path.join(out, "new", f))
    with open(os.path.join(out, "stale.tsv"), "w") as io:
        io.write("golden\tsource\tstatus\tvalues\tmax_rel\tfields\n")
        for r in rows:
            io.write("\t".join(map(str, r)) + "\n")
    c = collections.Counter(r[2] for r in rows)
    print(", ".join("%s: %d" % kv for kv in sorted(c.items())))
    print("rmathjl:", sum(r[1] == "rmathjl" for r in rows))


# ---------------------------------------------------------------------------
def num(x):
    try:
        return float(x)
    except ValueError:
        return math.nan


class Probe:
    """A probe_tests.jl run. Test sets are keyed by their path of
    descriptions, results by (set key, result or measurement, index), so that
    two runs of the same suite can be matched."""

    def __init__(self, d):
        self.parent, self.desc = {}, {}
        for r in csv.reader(open(os.path.join(d, "testsets.tsv")), delimiter="\t"):
            self.parent[int(r[0])], self.desc[int(r[0])] = int(r[1]), r[2]
        self.kids = collections.defaultdict(list)
        for i, p in self.parent.items():
            self.kids[p].append(i)
        seen = collections.Counter()
        self.key = {}
        for i in sorted(self.parent):
            k = (self.key[self.parent[i]] if self.parent[i] else ()) + (self.desc[i],)
            seen[k] += 1
            self.key[i] = k + ("#%d" % seen[k],) if seen[k] > 1 else k
        self.loads = collections.defaultdict(list)       # golden -> [(set, file, seq)]
        self.set_loads = collections.defaultdict(list)   # set -> [(seq, golden)]
        for r in csv.reader(open(os.path.join(d, "goldens.tsv")), delimiter="\t"):
            q = int(r[3]) if len(r) > 3 else None
            self.loads[r[0]].append((int(r[1]), r[2].rsplit(":", 1)[0], q))
            self.set_loads[int(r[1])].append((q, r[0]))
        self.results = collections.defaultdict(list)     # set -> rows
        self.by_id = {}
        count = collections.Counter()
        for r in csv.reader(open(os.path.join(d, "results.tsv")), delimiter="\t"):
            r += [""] * (8 - len(r))
            s, t = int(r[1]), "M" if r[0].startswith("MEASURE") else "R"
            rid = (self.key[s], t, count[(s, t)])
            count[(s, t)] += 1
            row = dict(status=r[0], set=s, line=r[2], kind=r[3], diff=num(r[4]), tol=num(r[5]), msg=r[6],
                       seq=int(r[7]) if r[7] else None, id=rid)
            self.results[s].append(row)
            self.by_id[rid] = row
        # A helper's measurement is made while its @test is evaluated: give it
        # the line of that test (the stack's line numbers can be a macro's).
        for rows in self.results.values():
            nxt = None
            for row in sorted((r for r in rows if r["seq"] is not None), key=lambda r: -r["seq"]):
                if row["status"].startswith("MEASURE"):
                    if nxt is not None:
                        row["line"] = nxt["line"]
                else:
                    nxt = row

    def depth(self, i):
        n = 0
        while i:
            i, n = self.parent[i], n + 1
        return n

    def subtree(self, i):
        out, todo = [], [i]
        while todo:
            j = todo.pop()
            out.append(j)
            todo.extend(self.kids[j])
        return out

    def for_golden(self, g):
        """Result rows attributed to golden g: those after its load in the
        test set that loaded it (and the sets within), up to the next load of
        another golden in that set; for a golden loaded at a file's top level,
        only that file's. Also the files that loaded it."""
        rows, files, seen = [], set(), set()
        for s, f, q in self.loads.get(g, []):
            files.add(f)
            restrict = self.depth(s) <= 2
            others = [q2 for q2, g2 in self.set_loads[s] if g2 != g and q2 is not None]
            for j in self.subtree(s):
                for row in self.results[j]:
                    if row["id"] in seen or (restrict and row["line"].rsplit(":", 1)[0] != f):
                        continue
                    if q is not None and row["seq"] is not None and \
                            (row["seq"] < q or any(q < q2 < row["seq"] for q2 in others)):
                        continue
                    seen.add(row["id"])
                    rows.append(row)
        return rows, sorted(files)

    def failures(self):
        return [row for rs in self.results.values() for row in rs if row["status"] in ("FAIL", "ERROR")]


def stats(rows):
    """Numeric checks, exact ones, the worst (largest difference / tolerance)
    and failures. MEASUREFAIL rows are helpers that disagreed inside
    @test !helper(...) (or a failing @test helper(...), whose size they give)."""
    n = exact = other = 0
    worst = (-1.0, None)
    fails = []
    # a failed helper's size: its measurement, the last one before the failure
    # (by sequence number) or, in runs without them, one at the same line
    measured = sorted((r for r in rows if r["status"].startswith("MEASURE") and r["seq"] is not None),
                      key=lambda r: r["seq"])
    by_line = {r["line"]: r for r in rows if r["status"] == "MEASUREFAIL"}

    def measurement(r):
        if r["seq"] is None:
            return by_line.get(r["line"])
        before = [m for m in measured if m["seq"] < r["seq"] and m["set"] == r["set"]]
        return before[-1] if before and before[-1]["status"] == "MEASUREFAIL" else None
    for r in rows:
        if r["status"] in ("FAIL", "ERROR"):
            m = measurement(r) if math.isnan(r["diff"]) else None
            fails.append(m and dict(r, kind=m["kind"], diff=m["diff"], tol=m["tol"]) or r)
        if r["status"] in ("BROKEN", "MEASUREFAIL", "ERROR"):
            continue
        a, t, kind = r["diff"], r["tol"], r["kind"]
        if r["status"] == "FAIL":
            f = fails[-1]
            a, t, kind = f["diff"], f["tol"], f["kind"]
        if math.isnan(a):
            other += r["status"] == "PASS"
            continue
        n += 1
        exact += a == 0
        if a == 0:
            ratio = 0.0
        elif t > 0:
            ratio = a / t
        else:
            continue
        if ratio > worst[0]:
            worst = (ratio, (r["line"], kind, a, t))
    return dict(n=n, exact=exact, worst=worst, fails=fails, other=other)


def fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return "0" if x == 0 else "%.2g" % x


def worst_str(w):
    if w[1] is None:
        return "–"
    line, kind, a, t = w[1]
    k = ("≈ rel" if kind == "≈ rtol" else "≈ abs") if kind.startswith("≈") else \
        kind.replace(" tol", "").replace(" rtol", "")
    return "%s at %s, %s (%s)" % (fmt(a), fmt(t), k, line)


def verdict(st):
    if st["fails"]:
        return "fails"
    if st["n"] and st["exact"] == st["n"]:
        return "exact"
    return "passes" if st["n"] or st["other"] else "untested"


def report(out, old, new, md=None):
    """Old run: the committed goldens; new run: the changed ones swapped in.
    Results are attributed in the new run and matched to the old one's."""
    stale = list(csv.DictReader(open(os.path.join(out, "stale.tsv")), delimiter="\t"))
    po, pn = Probe(old), Probe(new)
    table = []
    for s in stale:
        if not s["status"].startswith("changed"):
            continue
        g = s["golden"]
        rn, loaders = pn.for_golden(g)
        ro = [po.by_id[r["id"]] for r in rn if r["id"] in po.by_id]
        # the test files of its checks (a golden may be loaded by a helper file)
        files = sorted({r["line"].rsplit(":", 1)[0] for r in rn if r["line"] != "?"}) or loaders
        so, sn = stats(ro), stats(rn)
        table.append(dict(golden=g, source=s["source"], status=s["status"], fields=s["fields"],
                          values=s["values"], max_rel=s["max_rel"], files=files,
                          ids={r["id"] for r in rn}, old=so, new=sn, verdict=verdict(sn), verdict_old=verdict(so)))
    for t in table:
        t["shared"] = sorted(u["golden"] for u in table if u is not t and t["ids"] & u["ids"])
    with open(os.path.join(out, "report.tsv"), "w") as io:
        io.write("golden\tsource\tstatus\tverdict_old\tverdict\tfiles\tchecks_old\tchecks\texact_old\texact"
                 "\tworst_old\tworst\tfailures\tshared\tfields\n")
        for t in table:
            fails = "; ".join("%s %s: %s at %s %s" % (f["status"], f["line"], fmt(f["diff"]), fmt(f["tol"]), f["kind"])
                              for f in t["new"]["fails"])
            io.write("\t".join([t["golden"], t["source"], t["status"], t["verdict_old"], t["verdict"],
                                " ".join(t["files"]), str(t["old"]["n"]), str(t["new"]["n"]),
                                str(t["old"]["exact"]), str(t["new"]["exact"]),
                                worst_str(t["old"]["worst"]), worst_str(t["new"]["worst"]),
                                fails, " ".join(t["shared"]), t["fields"]]) + "\n")
    c = collections.Counter(t["verdict"] for t in table)
    print("changed goldens:", len(table), "--", ", ".join("%s: %d" % kv for kv in sorted(c.items())))
    print("old run: %d failures; new run: %d failures" % (len(po.failures()), len(pn.failures())))
    for r in pn.failures():
        owners = [t["golden"] for t in table if r["id"] in t["ids"]]
        print("    %s %s: %s at %s %s [%s] %s" % (r["status"], r["line"], fmt(r["diff"]), fmt(r["tol"]), r["kind"],
                                               " ".join(owners) or "unattributed", r["msg"][:120]))
    newly = newly_exact(po, pn, table)
    with open(os.path.join(out, "newly_exact.tsv"), "w") as io:
        io.write("line\tchecks\ttolerance\tgoldens\n")
        for line, n, tols, gs in newly:
            io.write("%s\t%d\t%s\t%s\n" % (line, n, " ".join(sorted(tols)), " ".join(sorted(gs))))
    print("test lines all of whose checks became exact:", len(newly))
    if md:
        write_md(md, table, newly)
    return table


def newly_exact(po, pn, table):
    """Test lines whose checks of changed goldens are all exact with the new
    goldens, allow a tolerance, and were not all exact with the old ones."""
    by_line = collections.defaultdict(list)
    for t in table:
        for rid in t["ids"]:
            r = pn.by_id[rid]
            if r["status"] in ("PASS", "MEASURE") and not math.isnan(r["diff"]):
                by_line[r["line"]].append((r, po.by_id.get(rid), t["golden"]))
    out = []
    for line, rs in sorted(by_line.items()):
        if all(r["diff"] == 0 for r, _, _ in rs) and any(r["tol"] > 0 for r, _, _ in rs) and \
                any(o is not None and o["diff"] != 0 for _, o, _ in rs):
            out.append((line, len(rs), {fmt(r["tol"]) for r, _, _ in rs}, {g for _, _, g in rs}))
    return out


def short_fields(f, n=3):
    items = [x.strip() for x in f.split("),") if x.strip()]
    items = [x if x.endswith(")") else x + ")" for x in items]
    return ", ".join(items[:n]) + (", …" if len(items) > n else "")


def write_md(md, table, newly=()):
    with open(md, "w") as io:
        io.write("| golden | rerun | values changed (max rel): where | test files | checks | exact: old → new "
                 "| worst check, new golden: difference at tolerance (kind, line) | result |\n")
        io.write("|---|---|---|---|---|---|---|---|\n")
        for t in sorted(table, key=lambda t: t["golden"]):
            io.write("| `%s` | %s | %s (%s): %s | %s | %d | %d → %d | %s | %s |\n" % (
                t["golden"], t["source"], t["values"], t["max_rel"] or "–", short_fields(t["fields"]) or "–",
                "<br>".join(t["files"]) or "–", t["new"]["n"], t["old"]["exact"], t["new"]["exact"],
                worst_str(t["new"]["worst"]), t["verdict"]))
        io.write("\n")
        for t in sorted(table, key=lambda t: t["golden"]):
            for f in t["new"]["fails"]:
                io.write("* `%s`: %s, %s at %s (%s): `%s`\n" % (t["golden"], f["line"], fmt(f["diff"]), fmt(f["tol"]),
                                                            f["kind"], f["msg"][:160]))
        io.write("\n")
        for line, n, tols, gs in newly:
            io.write("* %s: %d check%s, tolerance %s (%s)\n" % (line, n, "s" if n > 1 else "", ", ".join(sorted(tols)),
                                                            ", ".join("`%s`" % g for g in sorted(gs))))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"select": select, "report": report}[cmd](*a)
