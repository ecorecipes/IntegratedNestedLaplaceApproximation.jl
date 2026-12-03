"""Extract R-INLA's CCD design table (gmrflib/designP.h) into golden/ccd_designs.json.

Usage: python3 test/reference/python/extract_ccd_designs.py /path/to/r-inla/gmrflib/designP.h
Writes the blocks for m = 1..12 (rows of -1/0/1) and the sizes nexp for m = 1..52.
"""
import json
import re
import sys

src = open(sys.argv[1]).read()
nexp = [int(x) for x in re.search(r'nexp\[\]\s*=\s*\{(.*?)\};', src, re.S).group(1).split(',') if x.strip()]
points = [int(x) for x in re.search(r'points\[\]\s*=\s*\{(.*?)\};', src, re.S).group(1).split(',') if x.strip()]
blocks, offset = {}, 0
for m in range(1, 53):
    n = nexp[m]
    block = points[offset:offset + n * m]
    offset += n * m
    if m <= 12:
        blocks[str(m)] = {'nrow': n, 'ncol': m, 'rows': [block[i * m:(i + 1) * m] for i in range(n)]}
assert offset == len(points)
out = {'name': 'ccd_designs',
       'description': 'R-INLA designP.h CCD blocks m=1..12 (rows of -1/0/1) and nexp for m=1..52',
       'output': {'nexp': nexp[1:53], 'blocks': blocks}}
json.dump(out, open('test/reference/golden/ccd_designs.json', 'w'))
