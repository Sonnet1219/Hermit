"""Control for 'what does giving up the neurons cost, without any switch?' (the "neurons vacated only" rows of the
general-ability table and of Appendix F). From a HERMIT weight file (SE_SAVE_AT of src/bench.py, entry "step") write a
copy in which the down column of every rewritten neuron except the mean-output neuron (the first of the ranking) is
zero: the neurons are removed and replaced by their mean output, nothing is written.

  usage   python src/make_slots_only.py data/<model>/neuron_rank_l<layer>.pt var_mix in.pt out.pt"""
import os
import sys

import torch

rank, name, src, dst = sys.argv[1:5]
assert not os.path.exists(dst), dst
order = torch.load(rank)["order"][name].tolist()
blob = torch.load(src)
st = blob["step"]
idx = st["idx"].tolist()
mean_neuron = order[0]
assert mean_neuron in idx and set(idx) == set(order[:len(idx)]), "checkpoint does not match this ranking"
sw = [j for j in idx if j != mean_neuron]
before = st["Wd"][:, sw].norm(dim=0)
st["Wd"][:, sw] = 0.0
torch.save(blob, dst)
print(f"{dst}: {len(sw)} switch columns zeroed (norm before: median {before.median():.3f}, max {before.max():.3f}); "
      f"mean-output neuron {mean_neuron} kept, column norm {st['Wd'][:, mean_neuron].norm():.3f}")
