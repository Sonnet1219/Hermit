"""Cloze templates about the same subject under other relations (src/subject_locality.py): one subject-first
CounterFact template per relation (its most frequent one), and semantic groups of relations. Relations in the edited
relation's group are never asked about (they may legitimately change with the edit)."""
import collections
import json

from se.config import benchmark

GROUPS = [{"P17", "P131", "P30", "P276", "P159", "P36", "P190"},          # location
          {"P103", "P1412", "P37", "P364", "P407"},                        # language
          {"P27", "P19", "P20", "P495", "P740", "P937"},                   # origin / places of a person
          {"P176", "P178", "P127", "P108", "P264", "P449", "P463"},         # maker / owner / employer
          {"P641", "P413", "P1303", "P136", "P106", "P101", "P39"}]        # occupation / activity
CF = benchmark("multi_counterfact.json")


def _bank():
    cnt = collections.defaultdict(collections.Counter)
    for r in json.load(open(CF)):
        rr = r["requested_rewrite"]
        if rr["prompt"].startswith("{}"):
            cnt[rr["relation_id"]][rr["prompt"]] += 1
    return {rel: c.most_common(1)[0][0] for rel, c in cnt.items()}


BANK = _bank()                                                         # relation id -> template
GROUP = {rel: i for i, g in enumerate(GROUPS) for rel in g}
