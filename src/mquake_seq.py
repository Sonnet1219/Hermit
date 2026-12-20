"""data/benchmarks/MQuAKE-CF-3k.json -> data/benchmarks/mquake_seq.json (deterministic; no model needed).
  stream    unique (subject, relation) requested rewrites of MQuAKE-CF-3k in order of first appearance, with the
            rewrite's cloze prompt and its single-hop question
  locality  cloze prompts of single-hop facts whose subject is not in the stream
  protect   a disjoint set of such cloze prompts (unused; kept so that the file is reproduced byte for byte)
src/slot_rank2.py and src/slot_curve.py measure the cost of vacating neurons on held-out questions of this file (stream
entries 1000-1499 whose subject is not among the first 1000) and on its 300 locality prompts.

  usage   python src/mquake_seq.py        (an existing data/benchmarks/mquake_seq.json is kept and only compared)"""
import json
import os
import random

from se.config import benchmark

N_STREAM, N_LOC, N_PROTECT = 3000, 300, 200
d = json.load(open(benchmark("MQuAKE-CF-3k.json")))
seen, stream = set(), []
for c in d:
    for rw in c["requested_rewrite"]:
        key = (rw["subject"], rw["relation_id"])
        if key in seen or "{}" not in rw["prompt"]:
            continue
        seen.add(key)
        stream.append({"subject": rw["subject"], "relation": rw["relation_id"], "prompt": rw["prompt"],
                       "new": rw["target_new"]["str"], "true": rw["target_true"]["str"], "question": rw["question"]})
stream = stream[:N_STREAM]
edited_subjects = {e["subject"] for e in stream}
pool, seen_q = [], set()
for c in d:
    for h in c["single_hops"]:
        subj_in = any(s in h["cloze"] for s in edited_subjects if len(s) > 3)
        if subj_in or h["cloze"] in seen_q:
            continue
        seen_q.add(h["cloze"])
        pool.append({"cloze": h["cloze"], "answer": h["answer"]})
random.Random(0).shuffle(pool)
out = {"stream": stream, "locality": pool[:N_LOC], "protect": pool[N_LOC:N_LOC + N_PROTECT]}
path = benchmark("mquake_seq.json")
if os.path.exists(path):                # never rewritten in place
    same = json.load(open(path)) == out
    print(f"{path} exists and is kept; this build is {'identical to it' if same else 'DIFFERENT from it'}")
else:
    json.dump(out, open(path, "w"), indent=0)
print(f"stream {len(stream)} edits; locality {len(out['locality'])}; protect {len(out['protect'])}; "
      f"unrelated pool {len(pool)}")
print("example edit:", stream[0])
print("example locality:", out["locality"][0])
