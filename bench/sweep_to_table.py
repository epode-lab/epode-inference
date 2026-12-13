#!/usr/bin/env python3
"""sweep_to_table.py GPU_TAG SWEEP_JSON [...] - print the LIN8_TABLES entry for modeling_epode.py from lin8_sweep.py results."""
import json
import sys

SH = dict(qkv=(8192, 3072), wo=(3072, 3072), sh2=(3072, 1536), dense13=(18432, 3072), dense2=(3072, 9216), head=(65536, 3072))
tag, rows = sys.argv[1], {}
for f in sys.argv[2:]:
    for k, v in json.load(open(f)).items():
        m, nm = k[1:].split("_", 1); b = v["best"]
        rows[(int(m), *SH[nm])] = (b["BM"], b["BN"], b["BK"], b["W"], b["S"])
print(f"LIN8_TABLES['{tag}'] = {{")
for k in sorted(rows):
    print(f"    {k}: {rows[k]},")
print("}")
