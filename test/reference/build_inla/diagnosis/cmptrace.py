#!/usr/bin/env python3
"""Compare an instrumented R-INLA trace (INLA_DIAG_TRACE) with the port's
(porttrace.jl): evaluation by evaluation, the first difference.

    cmptrace.py <rinla-trace> <port-trace> [--first-run] [--show N]
"""
import sys

def fl(s):
    return float.fromhex(s) if s.startswith(('0x', '-0x')) else float(s)

def parse(path, first_run=False):
    evs, cur = [], {'newton': []}
    seen_first = 0
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == 'X0':
            cur.setdefault('x0', p[1] + ' ' + ' '.join(p[4:]))
        elif p[0] == 'NEWTON':
            cur['newton'].append(fl(p[2]))
        elif p[0] in ('MH', 'MH2'):
            d = dict(zip(p[1::2], p[2::2]))
            cur['A'], cur['sub'], cur['logdens'] = fl(d['A']), fl(d['sub']), fl(d['logdens'])
            cur['mode'] = d['mode']
            if 'con' in d:
                cur['con'], cur['extra'] = fl(d['con']), fl(d['extra'])
            evs.append(cur)
            cur = {'newton': []}
        elif p[0] == 'EVAL':
            i = p.index('theta')
            d = dict(zip(p[1:i:2], p[2:i:2]))
            th = [fl(x) for x in p[i + 1:]]
            e = evs[-1] if evs and 'theta' not in evs[-1] else {'newton': []}
            e['theta'], e['f'] = th, fl(d['f'])
            if 'con' in d:
                e['con'], e['extra'] = fl(d['con']), fl(d['extra'])
            if e is not (evs[-1] if evs else None):
                evs.append(e)
    return evs

def main():
    a, b = sys.argv[1], sys.argv[2]
    show = 5
    if '--show' in sys.argv:
        show = int(sys.argv[sys.argv.index('--show') + 1])
    ra, rb = parse(a), parse(b)
    print('evaluations: R-INLA %d, port %d' % (len(ra), len(rb)))
    shown = 0
    for k, (x, y) in enumerate(zip(ra, rb)):
        diffs = []
        for key in ('theta', 'x0', 'newton', 'A', 'sub', 'con', 'extra', 'f', 'mode'):
            if key in x and key in y and x[key] != y[key]:
                diffs.append(key)
        if diffs:
            print('#%d differs in %s' % (k + 1, ', '.join(diffs)))
            for key in diffs:
                vx, vy = x[key], y[key]
                if isinstance(vx, float):
                    print('    %-6s R %r  port %r  (diff %.3g)' % (key, vx, vy, vy - vx))
                else:
                    print('    %-6s R %s\n           port %s' % (key, vx, vy))
            shown += 1
            if shown >= show:
                break
    else:
        print('identical over the common evaluations')

main()
