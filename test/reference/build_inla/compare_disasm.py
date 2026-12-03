#!/usr/bin/env python3
"""Compare the machine code of two inla binaries function by function.

    compare_disasm.py <binaryA> <binaryB> [--out DIR] [--show N]

Each function (text symbol) is disassembled with llvm-objdump and normalised
so that code that is the same at different addresses compares equal:
branch targets inside the function become offsets from its start, calls and
other targets outside it become symbol(+offset) names, and adrp+add/ldr pairs
and pc-relative literal loads are replaced by what they address: the bytes of
a literal (__literal4/8/16, so floating-point constants compare by value), a
C string, or symbol(+offset). Prints a summary (identical, differing, only in
one binary) and, with --out, writes the normalised listings of the differing
functions there for diffing.
"""
import bisect
import os
import re
import struct
import subprocess
import sys


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


class Binary:
    def __init__(self, path):
        self.path = path
        self.data = open(path, "rb").read()
        self.sections = []           # (start, end, segname, sectname, fileoff)
        self._load_sections()
        self.syms = []               # sorted (addr, name) of all defined symbols
        for line in run("nm", "-n", "-U", path).splitlines():
            p = line.split(None, 2)
            if len(p) == 3:
                self.syms.append((int(p[0], 16), p[2]))
        self.syms.sort()
        self.sym_addrs = [a for a, _ in self.syms]
        text = self.section("__TEXT", "__text")
        self.text_syms = [(a, n) for a, n in self.syms if text[0] <= a < text[1]]
        self.fixups = {}             # address -> ("bind", symbol) or ("rebase", target)
        for line in run("xcrun", "dyld_info", "-fixups", path).splitlines():
            p = line.split()
            if len(p) == 5 and p[2].startswith("0x"):
                kind = p[3]
                tgt = p[4]
                self.fixups[int(p[2], 16)] = ("bind", tgt.split("/")[-1]) if "bind" in kind \
                    else ("rebase", int(tgt, 16))

    def _load_sections(self):
        cur = {}
        for line in run("otool", "-l", self.path).splitlines():
            line = line.strip()
            if line.startswith("sectname "):
                cur = {"sectname": line.split()[1]}
            elif line.startswith("segname ") and "sectname" in cur:
                cur["segname"] = line.split()[1]
            elif line.startswith("addr ") and "sectname" in cur:
                cur["addr"] = int(line.split()[1], 16)
            elif line.startswith("size ") and "sectname" in cur:
                cur["size"] = int(line.split()[1], 16)
            elif line.startswith("offset ") and "sectname" in cur:
                cur["offset"] = int(line.split()[1])
                self.sections.append((cur["addr"], cur["addr"] + cur["size"], cur["segname"],
                                      cur["sectname"], cur["offset"]))
                cur = {}

    def section(self, seg, sect):
        for s in self.sections:
            if s[2] == seg and s[3] == sect:
                return s
        raise KeyError(sect)

    def section_of(self, addr):
        for s in self.sections:
            if s[0] <= addr < s[1]:
                return s
        return None

    def read(self, addr, n):
        s = self.section_of(addr)
        if s is None or s[3] in ("__bss", "__common", "__thread_bss"):
            return None
        off = s[4] + addr - s[0]
        return self.data[off:off + n]

    def symbol(self, addr):
        i = bisect.bisect_right(self.sym_addrs, addr) - 1
        s = self.section_of(addr)
        if i >= 0 and s is not None and self.section_of(self.syms[i][0]) == s:
            a, n = self.syms[i]
            return "%s+%d" % (n, addr - a) if addr != a else n
        return None

    def describe(self, addr, width=None, depth=0):
        """What an address refers to, independently of the layout: the value
        stored there for read-only data, the target of a pointer the loader
        fills in, the string for a C string, else symbol+offset."""
        s = self.section_of(addr)
        if s is None:
            return "?"
        seg, sect = s[2], s[3]
        if addr in self.fixups and depth < 2:
            kind, tgt = self.fixups[addr]
            return "ptr->" + (tgt if kind == "bind" else self.describe(tgt, None, depth + 1))
        if sect == "__cstring":
            off = s[4] + addr - s[0]
            beg = self.data.rindex(b"\0", s[4], off) + 1 if b"\0" in self.data[s[4]:off] else s[4]
            end = self.data.index(b"\0", off)
            return "str%r+%d" % (self.data[beg:end][:100], off - beg)
        if sect.startswith("__literal") or (seg in ("__TEXT", "__DATA_CONST") and sect == "__const"):
            n = width or 16
            sym = self.symbol(addr)
            exact = sym if sym is not None and "+" not in sym and not sym.startswith("___func__") \
                and not sym.startswith("ltmp") else ""
            b = self.read(addr, n)
            return "ro[%s]%s" % (b.hex() if b else "", ("<" + exact + ">") if exact else "")
        sym = self.symbol(addr)
        return sym if sym is not None else "%s,%s+%d" % (seg, sect, addr - s[0])


INSN = re.compile(r"^\s*([0-9a-f]+):\t(\S+)\t?(.*)$")
HEX = re.compile(r"0x[0-9a-f]+")
MEM = re.compile(r"\[(x\d+|sp)(?:, #(-?0x[0-9a-f]+|-?\d+))?\](!?)")
REG = re.compile(r"^[xw](\d+)$")
BRANCH = ("b", "bl", "cbz", "cbnz", "tbz", "tbnz")
WIDTH = {"x": 8, "w": 4, "d": 8, "s": 4, "q": 16, "h": 2, "b": 1}


def xreg(r):
    m = REG.match(r.strip())
    return "x" + m.group(1) if m else None


def is_branch(op):
    return op in BRANCH or op.startswith("b.")


def written(op, args):
    """General-purpose registers an instruction writes (as x names)."""
    if is_branch(op) and op != "bl":
        return []
    if op in ("ret", "br", "cmp", "cmn", "tst", "fcmp", "fcmpe", "ccmp", "ccmn", "fccmp", "fccmpe",
              "nop", "prfm", "dmb", "dsb", "isb", "hint", "bti", "brk"):
        return []
    ops = [o.strip() for o in args.split(",")]
    out = []
    if op.startswith("st") and not op.startswith("stxr") and not op.startswith("stlxr"):
        out = []
    elif op.startswith("stxr") or op.startswith("stlxr"):
        out = [xreg(ops[0])]
    elif op in ("ldp", "ldnp", "ldpsw", "ldaxp", "ldxp"):
        out = [xreg(ops[0]), xreg(ops[1])]
    elif ops and ops[0]:
        out = [xreg(ops[0])]
    m = MEM.search(args)
    if m and (m.group(3) == "!" or re.search(r"\], #", args)):
        out.append(m.group(1))        # base register written back
    if op in ("bl", "blr"):
        out += ["x%d" % i for i in range(19)] + ["x30"]
    return [r for r in out if r]


def width_of(op, args):
    r = args.split(",")[0].strip()
    if op.endswith("b") and op.startswith(("ldr", "str", "ldur", "stur")) and op not in ("ldr", "str"):
        n = 1
    elif op.endswith("h") and op.startswith(("ldr", "str", "ldur", "stur")):
        n = 2
    elif op in ("ldrsw", "ldursw"):
        n = 4
    else:
        n = WIDTH.get(r[:1])
    if n and op in ("ldp", "stp", "ldnp", "stnp", "ldpsw"):
        n *= 2
    return n


def normalise(b, start, end, insns):
    n = len(insns)
    index = {a: i for i, (a, _, _, _) in enumerate(insns)}
    succ = [[] for _ in range(n)]
    block_starts = [i for i in range(1, n) if insns[i - 1][1] in ("b", "ret", "br", "brk")]
    for i, (a, op, args, com) in enumerate(insns):
        tgt = None
        if is_branch(op) and op != "bl":
            last = args.rpartition(", ")[2]
            if HEX.fullmatch(last):
                t = int(last, 16)
                if t in index:
                    tgt = index[t]
        if op == "br":
            succ[i].extend(block_starts)          # jump tables: any block may follow
        elif op not in ("b", "ret", "brk") and i + 1 < n:
            succ[i].append(i + 1)
        if tgt is not None:
            succ[i].append(tgt)

    def transfer(st, ins):
        a, op, args, com = ins
        st = dict(st)
        new = None
        if op == "adrp":
            new = (args.split(",")[0].strip(), int(HEX.search(com).group(0), 16))
        elif op == "add":
            m2 = re.match(r"(x\d+), (x\d+), #(0x[0-9a-f]+|\d+)$", args)
            if m2 and m2.group(2) in st:
                new = (m2.group(1), st[m2.group(2)] + int(m2.group(3), 0))
        elif op == "mov":
            m2 = re.match(r"(x\d+), (x\d+)$", args)
            if m2 and m2.group(2) in st:
                new = (m2.group(1), st[m2.group(2)])
        elif op in ("ldr", "ldur"):
            m = MEM.search(args)
            d = xreg(args.split(",")[0])
            if d and args.startswith("x") and m and m.group(3) != "!" and not re.search(r"\], #", args):
                off = int(m.group(2), 0) if m.group(2) else 0
                if m.group(1) in st:
                    # a pointer the loader stores in a slot (GOT): the local address it holds
                    fx = b.fixups.get(st[m.group(1)] + off)
                    if fx and fx[0] == "rebase":
                        new = (d, fx[1])
                elif m.group(1) in ("sp", "x29") and ("slot", m.group(1), off) in st:
                    new = (d, st[("slot", m.group(1), off)])      # a spilled address reloaded
        elif op in ("str", "stur", "stp"):
            m = MEM.search(args)
            regs = [x.strip() for x in args.split("[")[0].split(",") if x.strip()]
            if m and m.group(1) in ("sp", "x29") and m.group(3) != "!" and not re.search(r"\], #", args):
                off = int(m.group(2), 0) if m.group(2) else 0
                for k, r in enumerate(regs[:2] if op == "stp" else regs[:1]):
                    key = ("slot", m.group(1), off + 8 * k)
                    st.pop(key, None)
                    if r in st:
                        st[key] = st[r]
        elif op == "ldp":
            m = MEM.search(args)
            regs = [x.strip() for x in args.split("[")[0].split(",") if x.strip()]
            if m and m.group(1) in ("sp", "x29") and m.group(3) != "!" and not re.search(r"\], #", args) \
                    and regs[0].startswith("x"):
                off = int(m.group(2), 0) if m.group(2) else 0
                loaded = [(r, st.get(("slot", m.group(1), off + 8 * k))) for k, r in enumerate(regs[:2])]
                for r, _ in loaded:
                    st.pop(r, None)
                for r, v in loaded:
                    if v is not None:
                        st[r] = v
                return st
        w = written(op, args)
        for r in w:
            st.pop(r, None)
        if "sp" in w or "x29" in w or (op in ("mov", "add", "sub") and args.split(",")[0].strip() in ("sp", "x29")):
            for k in [k for k in st if isinstance(k, tuple)]:
                del st[k]
        if new:
            st[new[0]] = new[1]
        return st

    state = [None] * n

    def solve(work):
        while work:
            i = work.pop()
            out = transfer(state[i], insns[i])
            for j in succ[i]:
                if state[j] is None:
                    state[j] = out
                    work.append(j)
                else:
                    merged = {k: v for k, v in state[j].items() if out.get(k) == v}
                    if len(merged) != len(state[j]):
                        state[j] = merged
                        work.append(j)
    if n:
        state[0] = {}
        solve([0])
        # code reached only from elsewhere (a .cold part, an exception handler)
        for i in range(n):
            if state[i] is None:
                state[i] = {}
                solve([i])
    body = []
    for i, (addr, op, args, com) in enumerate(insns):
        st = state[i] or {}
        norm = args
        if op == "adrp":
            norm = args.split(",")[0].strip() + ", PAGE"
        elif op == "add":
            m2 = re.match(r"(x\d+), (x\d+), #(0x[0-9a-f]+|\d+)$", args)
            if m2 and m2.group(2) in st:
                norm = "%s, %s, =%s" % (m2.group(1), m2.group(2),
                                        b.describe(st[m2.group(2)] + int(m2.group(3), 0)))
        elif op.startswith(("ld", "st", "prfm")):
            m = MEM.search(args)
            if m and m.group(1) in st and m.group(3) != "!":
                off = int(m.group(2), 0) if m.group(2) else 0
                norm = args[:m.start()] + "[%s, =%s]" % (
                    m.group(1), b.describe(st[m.group(1)] + off, width_of(op, args))) + args[m.end():]
        pcrel = op == "adr" or (op.startswith("ld") and re.search(r", 0x[0-9a-f]+$", args))
        if is_branch(op) or pcrel:
            if "symbol stub for:" in com:
                norm = HEX.sub("stub:" + com.split("symbol stub for:")[1].strip(), norm)
            else:
                head, sep, last = norm.rpartition(", ")
                if HEX.fullmatch(last):
                    t = int(last, 16)
                    if start <= t < end:
                        last = "L+%d" % (t - start)
                    elif pcrel:
                        last = "=" + b.describe(t, width_of(op, args) if op != "adr" else None)
                    else:
                        last = b.symbol(t) or b.describe(t)
                norm = head + sep + last
        body.append(op + " " + norm)
    return body


def disassemble(b):
    """{function name: normalised instruction list}"""
    text = b.section("__TEXT", "__text")
    out = run("xcrun", "llvm-objdump", "--macho", "-d", "--no-show-raw-insn",
              "--no-leading-headers", b.path)
    lines = []
    for line in out.splitlines():
        m = INSN.match(line)
        if m:
            args, _, com = m.group(3).partition(" ; ")
            lines.append((int(m.group(1), 16), m.group(2), args.strip(), com.strip()))
    lines.sort()
    starts = [a for a, _ in b.text_syms] + [text[1]]
    funcs = {}
    j = 0
    for k, (start, name) in enumerate(b.text_syms):
        end = starts[k + 1]
        while j < len(lines) and lines[j][0] < start:
            j += 1
        i = j
        while i < len(lines) and lines[i][0] < end:
            i += 1
        funcs[name] = normalise(b, start, end, lines[j:i])
    return funcs


RELOCATABLE = re.compile(r"x(?:[0-9]|1[0-9]|2[0-8]|30)")


def layout_free(x):
    """An instruction without what moves with the data layout: resolved
    addresses, and offsets from (or added to) base registers other than sp
    and x29, which hold addresses of data that may lie elsewhere."""
    x = re.sub(r"=str?b?'.*?'\+\d+", "=ADDR", x)
    x = re.sub(r"=\S+?(?=[\],]|$)", "=ADDR", x)
    x = re.sub(r"\[(%s), #-?(?:0x[0-9a-f]+|\d+)\]" % RELOCATABLE.pattern, r"[\1, #OFF]", x)
    x = re.sub(r"^(add x\d+, %s), #(?:0x[0-9a-f]+|\d+)$" % RELOCATABLE.pattern, r"\1, #OFF", x)
    return x


FP_OP = re.compile(r"^(?:f(?!mov\b)\w+|[su]cvtf)\b")


def fp_ops(f):
    """The floating-point arithmetic of a function: a multiset of mnemonics
    with their operand kind (s, d: scalar; 2d, 4s, ...: vector)."""
    c = {}
    for x in f:
        op, _, arrangement = x.split(" ", 1)[0].partition(".")
        if FP_OP.match(op):
            m = re.search(r"\b([hsdq])\d+\b", x)
            k = (op, arrangement or (m.group(1) if m else "?"))
            c[k] = c.get(k, 0) + 1
    return c


def classify(fa, fb, inside_a):
    if len(fa) != len(fb):
        return "code"
    kind = "layout"
    for x, y in zip(fa, fb):
        if x == y:
            continue
        if x.startswith("bl ") and y.startswith("bl stub:") and x[3:] == y[8:] and x[3:] in inside_a:
            kind = "call"
        elif layout_free(x) != layout_free(y):
            return "code"
    return kind


def main():
    args = sys.argv[1:]
    outdir, show = None, 20
    if "--out" in args:
        i = args.index("--out"); outdir = args[i + 1]; del args[i:i + 2]
    if "--show" in args:
        i = args.index("--show"); show = int(args[i + 1]); del args[i:i + 2]
    a, b = Binary(args[0]), Binary(args[1])
    fa, fb = disassemble(a), disassemble(b)
    same = [n for n in fa if n in fb and fa[n] == fb[n]]
    diff = [n for n in fa if n in fb and fa[n] != fb[n]]
    only_a = sorted(n for n in fa if n not in fb)
    only_b = sorted(n for n in fb if n not in fa)
    ninsn = sum(len(fa[n]) for n in same)
    kinds = {}
    for n in diff:
        kinds.setdefault(classify(fa[n], fb[n], set(only_a)), []).append(n)
    print("functions identical: %d (%d instructions)" % (len(same), ninsn))
    print("functions differing: %d" % len(diff))
    for k, what in (("layout", "same instructions, operands that address data placed elsewhere"),
                    ("call", "same instructions, but calls a function the other binary has inside"),
                    ("code", "different instructions")):
        names = sorted(kinds.get(k, []))
        print("    %s: %d" % (what, len(names)))
        if k != "layout":
            print("        " + " ".join(names[:show]))
        if k == "code" and names:
            # what could change a result: their floating-point arithmetic
            fp = {"none": [], "same": [], "kinds": [], "other": []}
            for n in names:
                oa, ob = fp_ops(fa[n]), fp_ops(fb[n])
                fp["none" if not oa and not ob else "same" if oa == ob else
                   "kinds" if set(oa) == set(ob) else "other"].append(n)
            print("        floating point: none %d, the same operations %d, the same kinds in other "
                  "numbers %d, other kinds %d" % tuple(len(fp[x]) for x in ("none", "same", "kinds", "other")))
            for x in ("kinds", "other"):
                if fp[x]:
                    print("            %s: %s" % (x, " ".join(fp[x][:show])))
    print("only in %s: %d" % (a.path, len(only_a)))
    print("    " + " ".join(only_a[:200]))
    print("only in %s: %d" % (b.path, len(only_b)))
    print("    " + " ".join(only_b[:200]))
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        for tag, fs in (("a", fa), ("b", fb)):
            with open(os.path.join(outdir, "differing.%s.txt" % tag), "w") as f:
                for n in sorted(diff):
                    f.write("== %s\n" % n)
                    f.write("\n".join(fs[n]) + "\n")
        with open(os.path.join(outdir, "summary.txt"), "w") as f:
            f.write("identical %d\ndiffering %d\n" % (len(same), len(diff)))
            f.write("differing:\n" + "\n".join(sorted(diff)) + "\n")
            f.write("only_a:\n" + "\n".join(only_a) + "\n")
            f.write("only_b:\n" + "\n".join(only_b) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
