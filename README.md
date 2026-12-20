# HERMIT: Lifelong Knowledge Editing with One Silent Neuron per Subject

Code and run logs for the paper. HERMIT keeps edits apart at a fixed parameter count. Each edited subject takes over
one existing, low-importance neuron of a SwiGLU MLP, and a closed-form solve turns that neuron into a switch that
fires on the subject across phrasings and stays silent elsewhere.

- `src/` holds HERMIT, the baselines, the editing benchmark, the analyses and the data preparation.
- `logs/` holds the log of every run reported in the paper. [logs/README.md](logs/README.md) maps each table, figure
  and number in the text to its files.

## Contents

| Path | What it is |
|---|---|
| `src/se/step.py` | HERMIT, reference implementation |
| `src/se/step_fast.py` | HERMIT as used in every run: the same arithmetic, with earlier switches updated incrementally; `revoke(subject)` takes a subject's edits back |
| `src/se/alphaedit.py`, `src/se/baselines.py` | AlphaEdit, and the baselines as settings of the same linear editor: MEMIT, RECT, PRUNE, NAS, LyapLock, SUIT, ENCORE, NeuralDB |
| `src/se/config.py`, `src/se/model.py`, `src/se/relbank.py` | settings and paths, model access, relation groups of CounterFact |
| `src/bench.py` | sequential editing on CounterFact and zsRE, with the metrics of AlphaEdit's evaluation |
| `src/general_eval.py`, `src/drift_eval.py`, `src/subject_locality.py`, `src/struct_eval.py`, `src/slot_curve.py` | analyses of saved checkpoints: general ability, drift, subject locality, read-out structure, cost of vacating neurons |
| `src/stats_cov.py`, `src/make_ctx.py`, `src/nq_unedited.py`, `src/slot_rank2.py`, `src/nas_prep.py`, `src/suit_prep.py`, `src/mquake_seq.py` | data preparation (below) |
| `src/replicate_cases.py`, `src/make_slots_only.py` | case lists of the replicate runs; the "neurons vacated only" control |
| `logs/` | the run logs |

All settings are environment variables, and their defaults are the paper's setting. `src/se/config.py`,
`src/se/step.py`, `src/se/baselines.py` and `src/bench.py` document them in their headers.

## Setup

```bash
uv sync && source .venv/bin/activate        # Python 3.11, PyTorch 2.8.0 (CUDA 12.8), Transformers 4.57.1
python -m nltk.downloader punkt_tab         # tokenizer of the fluency metric
```

**Models.** Place the three models under `models/`, or symbolic links to local copies:

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir models/Qwen3-4B
hf download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --local-dir models/Llama-3.1-8B-Instruct
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/Qwen2.5-7B-Instruct
```

**Benchmarks.** Download these into `data/benchmarks/`:

| File | Source |
|---|---|
| `multi_counterfact.json`, `zsre_mend_eval.json`, `attribute_snippets.json`, `idf.npy`, `tfidf_vocab.json` | the ROME / MEMIT data release (`https://rome.baulab.info/data/dsets/`) |
| `MQuAKE-CF-3k.json` | the MQuAKE repository; `python src/mquake_seq.py` turns it into `mquake_seq.json`, the held-out question-answering prompts of `src/slot_rank2.py` and `src/slot_curve.py` |

WikiText-103, GLUE and MMLU (`Salesforce/wikitext`, `nyu-mll/glue`, `cais/mmlu`) are loaded through `datasets`.

**Per-model files.** Run these once per model. They go to `data/<model>/`, and no script overwrites an existing file
there.

```bash
M=Qwen3-4B; export SE_MODEL=$M; mkdir -p data/$M out
for l in 6 7 8 9 10; do python src/stats_cov.py $l 100000 data/$M/cov_l$l.npz; done   # LLaMA and Qwen2.5: layers 4-8
python src/make_ctx.py                                               # data/$M/contexts.json (AlphaEdit's context templates)
python src/nq_unedited.py data/$M/nq_unedited.json                   # the unedited model's answers (zsRE specificity)
SE_DS=mcf SE_N=10 SE_BATCH=10 ST_RANK=imp python src/bench.py out/init_$M.jsonl   # writes data/$M/xstats_l<layer>.pt
python src/slot_rank2.py out/rank_$M.json                            # data/$M/neuron_rank_l<layer>.pt (HERMIT's neuron ranking)
python src/nas_prep.py                                               # data/$M/nas_anchor.json (NAS)
SE_BASELINE=suit python src/suit_prep.py                             # data/$M/suit_U.pt (SUIT)
```

The first HERMIT run of a model computes HERMIT's statistics of generic text. It has to use `ST_RANK=imp`, because the
default ranking is computed from those statistics in the next step. Some experiments need more files:

- Layer sensitivity on Qwen3-4B needs `cov_l12`, and HERMIT's statistics and ranking for layers 8 and 12: the
  `ST_RANK=imp` run and `src/slot_rank2.py` above, once with `ST_LAYER=8` and once with `ST_LAYER=12`.
- NAS on Qwen2.5-7B with the authors' layers needs `cov_l9` to `cov_l11` and `SE_AE_LAYERS=7,8,9,10,11 python src/nas_prep.py`.
- zsRE runs over more than 2,000 records need a longer reference: `SE_N=6000 python src/nq_unedited.py
  data/Qwen3-4B/nq_unedited_n6000.json`, and `SE_N=10000` with `nq_unedited_n10000.json` on LLaMA. They are passed
  with `SE_NQREF`.

## Running an editor

```bash
SE_MODEL=Llama-3.1-8B-Instruct SE_DS=mcf python src/bench.py out/run.jsonl > out/run.log 2>&1
```

This makes 2,000 sequential CounterFact edits in batches of 100 with HERMIT. It then writes one JSON record per edited
case and prints the summary. `SE_DS=zsre` selects zsRE. `SE_EDITOR=alphaedit` selects AlphaEdit, and with
`SE_BASELINE` a baseline. `SE_SAVE_AT=1000,2000` saves the weight change after that many edits as
`out/run_dW<n>.pt`.

Peak GPU memory, evaluation included, is about 26 GB for HERMIT and 9-11 GB for the linear editors on Qwen3-4B, and
42 GB and 18-21 GB on LLaMA-3.1-8B. The 10,000-edit HERMIT runs reach 58 GB during the final evaluation and need about
37 GB of host memory. The timings of Table 13 come from one NVIDIA RTX PRO 6000 Blackwell (96 GB).

## Reproducing the paper

Each command writes `out/<run>.jsonl`. Redirect its output to `out/<run>.log`, as in the example above. The run names
are those of `logs/` (explained in [logs/README.md](logs/README.md)). Records are reproduced exactly on the same
hardware and software. On other machines floating-point rounding can change some of them, the sampled generations of
fluency and consistency most of all.

### Main results: Tables 1, 4 and 5

For each model (`SE_MODEL`, default Qwen3-4B) and dataset (`SE_DS=mcf` or `zsre`):

| Row | Settings |
|---|---|
| HERMIT | none (on Qwen3-4B CounterFact also `SE_SAVE_AT=500,1000,2000`, read by `src/struct_eval.py`) |
| AlphaEdit | `SE_EDITOR=alphaedit` |
| MEMIT | `SE_EDITOR=alphaedit SE_BASELINE=memit` |
| RECT | `SE_EDITOR=alphaedit SE_BASELINE=memit SE_RECT_K=0.2` |
| PRUNE | `SE_EDITOR=alphaedit SE_BASELINE=memit SE_PRUNE=log` |
| NAS | `SE_EDITOR=alphaedit SE_BASELINE=nas` (Qwen2.5 zsRE: `SE_AE_LAYERS=7,8,9,10,11`) |
| LyapLock, SUIT, ENCORE | `SE_EDITOR=alphaedit SE_BASELINE=lyaplock` (`suit`, `encore`) |
| NeuralDB | `SE_EDITOR=alphaedit SE_BASELINE=neuraldb SE_AE_LAYERS=9` (7 on LLaMA and Qwen2.5) |
| Unedited | `SE_EDITOR=alphaedit SE_NOEDIT=1` |

AlphaEdit with its published absolute hyper-parameters on LLaMA (Appendix B) adds `SE_SCALE_REF=0`. The NAS runs with
the other layer set (Appendix B) swap `SE_AE_LAYERS`.

### Replicates: Table 10

```bash
python src/replicate_cases.py data/cases
SE_DS=mcf SE_N=4000 SE_CASES=data/cases/rep2_cases_mcf.json python src/bench.py out/cf2k_v3f_mcf_rep2.jsonl
```

This is set 2, records 2,000-3,999. Set 3 uses `SE_N=6000` and `rep3_cases_*.json`. AlphaEdit adds
`SE_EDITOR=alphaedit`. zsRE uses `SE_DS=zsre`, the zsRE case lists and `SE_NQREF` (the 6,000-record reference on
Qwen3-4B, the 10,000-record one on LLaMA).

### Ten thousand edits: Tables 6 and 7, Figures 1 and 4

```bash
export SE_MODEL=Llama-3.1-8B-Instruct
T="SE_N=10000 SE_EVAL_STRIDE=5 SE_GEN_EVERY=50"; C=1000,2000,3000,5000,7500,10000
env SE_DS=mcf $T SE_SAVE_AT=$C ST_FAKE_DUP=1 ST_TIME=1 python src/bench.py out/l10k_step_v2_mcf_c075.jsonl   # HERMIT
env SE_DS=mcf $T SE_SAVE_AT=$C SE_EDITOR=alphaedit python src/bench.py out/l10k_ae_mcf_c075_r2.jsonl
env SE_DS=mcf $T SE_SAVE_AT=$C SE_EDITOR=alphaedit SE_BASELINE=nas python src/bench.py out/l10k_nas_mcf_own.jsonl  # also lyaplock, suit, encore
env SE_DS=mcf $T SE_EDITOR=alphaedit SE_BASELINE=neuraldb SE_AE_LAYERS=7 python src/bench.py out/l10k_neuraldb_mcf_own.jsonl
env SE_DS=mcf $T SE_EDITOR=alphaedit SE_NOEDIT=1 python src/bench.py out/l10k_noedit_mcf.jsonl
```

`ST_FAKE_DUP=1` restores the fake-subject sampler this run was made with (see [logs/README.md](logs/README.md)).
Without it, the command runs the final setting.

The points of the curves evaluate each checkpoint on the first n records. The run must use the editor setting of the
run that saved the checkpoint:

```bash
env SE_DS=mcf SE_N=1000 SE_EVAL_STRIDE=1 SE_GEN_EVERY=10 SE_LOAD_DW=out/l10k_step_v2_mcf_c075_dW1000.pt python src/bench.py out/l10k75_v2_eval_n1000.jsonl
```

- HERMIT and AlphaEdit (`l10k75_v2_eval_n<n>`, `l10k75_ae_eval_n<n>`) use `SE_EVAL_STRIDE` / `SE_GEN_EVERY` = 1/10,
  2/20, 3/30, 5/50 and 5/50 for n = 1,000, 2,000, 3,000, 5,000 and 7,500.
- The baselines (`l10k_<baseline>_own_eval_n<n>`) and Qwen2.5 use 5/50.

zsRE on LLaMA: `SE_DS=zsre $T SE_SAVE_AT=5000,10000 SE_NQREF=data/Llama-3.1-8B-Instruct/nq_unedited_n10000.json`
with the same editor settings (runs `lz10k_*`). Qwen2.5-7B, CounterFact:

```bash
env SE_MODEL=Qwen2.5-7B-Instruct SE_DS=mcf $T SE_SAVE_AT=$C ST_PRIMAL=1 ST_TIME=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/bench.py out/q25_10k_v3f_mcf_c075_primal.jsonl
```

AlphaEdit and the unedited model on Qwen2.5 are made as on LLaMA (`q25_10k_ae_mcf_c075`, `q25_10k_noedit_mcf`).

### Drift, subject locality and general ability: Tables 8 and 9, Figure 4

```bash
export SE_MODEL=Llama-3.1-8B-Instruct; H=out/l10k_step_v2_mcf_c075; A=out/l10k_ae_mcf_c075_r2
python src/drift_eval.py out/drift_l10k_c075.json hermit1000=${H}_dW1000.pt alphaedit1000=${A}_dW1000.pt ...   # every checkpoint
SE_EDITED=10000 SE_STRIDE=25 SE_N=400 SE_M=4 python src/subject_locality.py out/subjloc_l10k75.json ${A}_dW10000.pt ${H}_dW10000.pt
SE_GEN_N=1000 python src/general_eval.py out/gen_l10k75.json ${H}_dW1000.pt ${A}_dW1000.pt ...   # 1,000, 3,000, 5,000, 10,000 edits
```

- The baselines' checkpoints go into `drift_l10k_<baseline>_own.json` (named `nas1000=...` and so on),
  `subjloc_l10k_own.json` and `gen_l10k_own.json`.
- The "neurons vacated only" control zeroes the switches of HERMIT's checkpoints:
  `python src/make_slots_only.py data/$SE_MODEL/neuron_rank_l8.pt var_mix ${H}_dW10000.pt out/l10k_slotsonly_dW10000.pt`.
  It is then evaluated as above (`subjloc_l10k_slots.json`, `gen_l10k_slots.json`).

### Ablations and sensitivity: Tables 11 and 12, Figure 5

Each run is the HERMIT CounterFact command with one change:

| Run | Change |
|---|---|
| `abl2k_eucl`, `labl2k_eucl` | `ST_METRIC=eucl` |
| `abl2k_noneg`, `labl2k_noneg` | `ST_FIRST=0 ST_SUF=0 ST_LATER=0 ST_MINE=0 ST_HIST=0` |
| `abl2k_nomine` | `ST_MINE=0` |
| `abl2k_nohist` | `ST_HIST=0` |
| `abl2k_notpl` | `ST_SUF=0 ST_LATER=0` |
| `abl2k_norag` | `ST_RAG=0` |
| `abl2k_rank_random` | `ST_RANK=random` |
| `sens_t35`, `sens_t55` | `ST_T1=0.35`, `ST_T1=0.55` |
| `sens_a25`, `sens_a100` | `ST_ALPHA=25`, `ST_ALPHA=100` |
| `sens_l8`, `sens_l12` | `ST_LAYER=8 SE_AE_LAYERS=4,5,6,7,8`, `ST_LAYER=12 SE_AE_LAYERS=8,9,10,11,12` |

The read-out rows of Figure 5 swap the read-out rule on frozen checkpoints:

```bash
D=out/cf2k_step_v3f_mcf_c075
python src/struct_eval.py out/struct_qwen_v3f_c075.jsonl flat,ramp,step2,linear 500,${D}_dW500.pt 1000,${D}_dW1000.pt 2000,${D}_dW2000.pt,$D.jsonl
```

On LLaMA (`struct_llama_c075`), the specs are `<n>,out/l10k_step_v2_mcf_c075_dW<n>.pt,out/l10k75_v2_eval_n<n>.jsonl` for
the six checkpoints, with `out/l10k_step_v2_mcf_c075.jsonl` at 10,000.

### Cost of vacating neurons: Figure 6

```bash
NS_N=250,500,1000,2000,3000,4000,6000,8000 python src/slot_curve.py out/slotcurve_qwen.json
SE_MODEL=Llama-3.1-8B-Instruct NS_N=500,1000,2000,3000,5000,7500,10000,12000 python src/slot_curve.py out/slotcurve_llama.json
```

### Efficiency: Table 13

Run these on a GPU that no other job uses. The `timing:` lines of the log hold the figures.

```bash
SE_DS=mcf SE_TIMING=1 SE_EDIT_ONLY=1 ST_TIME=1 python src/bench.py out/eff_q3_step_mcf2k.jsonl             # HERMIT
SE_DS=mcf SE_TIMING=1 SE_EDIT_ONLY=1 SE_EDITOR=alphaedit python src/bench.py out/eff_q3_ae_mcf2k.jsonl     # AlphaEdit
```

On LLaMA, add `SE_MODEL=Llama-3.1-8B-Instruct` (`eff_l_*`).

### Taking edits back: Table 14 and Figure 7

```bash
SE_DS=mcf SE_REVOKE=200 SE_GEN_EVERY=100000 python src/bench.py out/cf2k_step_v3f_rev200_mcf_c075.jsonl                     # HERMIT
SE_DS=mcf SE_REVOKE=200 SE_GEN_EVERY=100000 SE_EDITOR=alphaedit python src/bench.py out/cf2k_ae_rev200_mcf_c075.jsonl       # AlphaEdit
```

After the 2,000 edits and their evaluation, 200 of them are taken back: records whose subject is edited once, drawn
with `SE_REVOKE_SEED` (default 0). HERMIT restores the neurons of their subjects (`StepEditFast.revoke`). A linear
editor edits the 200 facts back to their original answers, and NeuralDB deletes their memory entries.
`out/<run>_revoke.json` scores the revoked facts, the kept edits and the neighbourhood prompts before editing, after
editing and after revocation.

| Run | Settings |
|---|---|
| `cf2k_step_v3f_rev200_mcf_c075`, `cf2k_ae_rev200_mcf_c075` | as above |
| `cf2k_<baseline>_rev200_mcf_*` | `SE_EVAL_STRIDE=1000` and the baseline's settings from the main table (MEMIT, RECT, PRUNE, NAS, LyapLock, SUIT, ENCORE, NeuralDB) |
| `cf2k_ae_replay200_mcf_c075` | `SE_EDITOR=alphaedit SE_REVOKE_MODE=replay SE_EVAL_STRIDE=1000`: the same stream without the 200 edits, timed |

On LLaMA, add `SE_MODEL=Llama-3.1-8B-Instruct` (runs `lcf2k_*`; HERMIT is `lcf2k_v3f_rev200_mcf_c075`).
