"""Case lists of the replicate runs (Table 10, Appendix H): the case ids of records 2000-3999 (set 2) and 4000-5999
(set 3) of CounterFact and zsRE. src/bench.py reads one with SE_CASES, together with SE_N=4000 (set 2) or 6000 (set 3).

  usage   python src/replicate_cases.py <folder>
          writes rep2_cases_mcf.json, rep3_cases_mcf.json, rep2_cases_zsre.json, rep3_cases_zsre.json"""
import json
import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmarks"

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
ids = {"mcf": [r["case_id"] for r in json.load(open(BENCH / "multi_counterfact.json"))],
       "zsre": list(range(len(json.load(open(BENCH / "zsre_mend_eval.json")))))}     # zsRE case id = record index
for ds, all_ids in ids.items():
    for k, (a, b) in {2: (2000, 4000), 3: (4000, 6000)}.items():
        path = os.path.join(out, f"rep{k}_cases_{ds}.json")
        with open(path, "x") as f:
            f.write(json.dumps(all_ids[a:b]))
        print(path, b - a, "cases")
