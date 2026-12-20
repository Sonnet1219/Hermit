# Run logs

Every measured number in the paper's tables, figures and text comes from a file in this folder. The files are the
original outputs of the runs, unchanged. For each run there are

- `<run>.log`: everything the run printed (its settings, progress and summary);
- `<run>.jsonl`: one JSON record per evaluated case (`src/bench.py`, `src/struct_eval.py`), or
- `<run>.json`: the result of an analysis script (`src/general_eval.py`, `src/drift_eval.py`, `src/subject_locality.py`,
  `src/slot_curve.py`);
- `<run>_revoke.json`, for the runs that take edits back (`src/bench.py` with `SE_REVOKE`): the revoked facts, the kept
  edits and all records scored before editing, after editing and after revocation.

Only the four efficiency runs and the SUIT preparation run have a log alone.

## Run names

| Part | Meaning |
|---|---|
| `cf2k`, `lcf2k`, `q25` | 2,000 sequential edits on Qwen3-4B, LLaMA-3.1-8B-Instruct, Qwen2.5-7B-Instruct |
| `l10k`, `lz10k`, `q25_10k` | 10,000 sequential edits: LLaMA on CounterFact, LLaMA on zsRE, Qwen2.5 on CounterFact |
| `..._eval_n<k>` | the checkpoint saved after k edits of a 10,000-edit run, evaluated on the first k records (`l10k75_v2` and `l10k75_ae` are HERMIT and AlphaEdit of the LLaMA run) |
| `step_v3f`, `v3f` | HERMIT, final setting |
| `step_v2`, `v2` | HERMIT, the earlier setting of the LLaMA 10,000-edit CounterFact run (see [Code versions](#code-versions)) |
| `primal` | HERMIT with detector systems that have more rows than dimensions solved in the D x D form (`ST_PRIMAL=1`) |
| `ae`, `memit`, `rect`, `prune`, `nas`, `lyaplock`, `suit`, `encore`, `neuraldb` | AlphaEdit and the baselines; `aeabs` is AlphaEdit with its published absolute hyper-parameters (`SE_SCALE_REF=0`) |
| `noedit` | the unedited model |
| `mcf`, `zsre` | CounterFact, zsRE |
| `c075`, `own` | the shared edit budget of 0.75 (`SE_CLAMP`); the editor's own published settings (Appendix B) |
| `rep2`, `rep3` | replicate record sets: records 2,000-3,999 and 4,000-5,999 |
| `l7to11` | NAS on layers 7-11 (the authors' layers) instead of 4-8 |
| `abl2k`, `labl2k`, `sens` | ablations on Qwen3-4B and LLaMA, sensitivity on Qwen3-4B |
| `rev200`, `replay200` | 200 of the 2,000 edits taken back (`SE_REVOKE=200`); the stream replayed without them (`SE_REVOKE_MODE=replay`) |
| `_b`, `_r`, `_r2`, `_nq` | a repeated run; the paper uses the run in this folder |

## Where each number comes from

### Tables

| Paper | Folder | Runs |
|---|---|---|
| Table 1 (main results), Table 4 (all metrics, App. D), Table 5 (paired differences, App. D) | `main/` | per model (`cf2k`, `lcf2k`, `q25`) and dataset: `noedit`, `memit`, `rect`, `prune`, `ae`, `nas`, `lyaplock`, `suit`, `encore`, `neuraldb` and HERMIT (`*_v3f_*`; `cf2k_step_v3f_mcf_c075` on Qwen3-4B CounterFact). Names: `<prefix>_<editor>_<dataset>_c075` for MEMIT, RECT, PRUNE and AlphaEdit, `<prefix>_<editor>_<dataset>_own` for the other five; HERMIT `<prefix>_v3f_<dataset>_c075` (`cf2k_step_v3f_mcf_c075` on Qwen3-4B CounterFact); unedited `<prefix>_noedit_<dataset>` (`lcf2k_noedit_mcf_b` on LLaMA CounterFact); exceptions `cf2k_prune_zsre_r2_c075` and `q25_nas_zsre_own_l7to11` |
| Table 6 (10,000 CounterFact edits, App. E) | `scale10k/` | `l10k_noedit_mcf`, `l10k_ae_mcf_c075_r2`, `l10k_{nas,lyaplock,suit,encore,neuraldb}_mcf_own`, `l10k_step_v2_mcf_c075`; `q25_10k_noedit_mcf`, `q25_10k_ae_mcf_c075`, `q25_10k_v3f_mcf_c075_primal` |
| Table 7 (10,000 zsRE edits, App. E) | `scale10k/` | `lz10k_ae_zsre_r2_c075`, `lz10k_{nas,lyaplock,suit,encore,neuraldb}_zsre_own`, `lz10k_v3f_zsre_c075` |
| Table 8 (drift and subject locality, App. F) | `drift/` | passages and far prompts: `drift_l10k_c075.json` (HERMIT, AlphaEdit), `drift_l10k_{lyaplock,nas,encore,suit}_own.json`; subject locality: `subjloc_l10k75.json` (HERMIT, AlphaEdit), `subjloc_l10k_own.json` (the other four), `subjloc_l10k_slots.json` (neurons vacated only). Columns: `passage_kl`, `passage_top_changed`, `far_kl`, `far_top_changed`, `edited_agree`, `edited_kl`, `control_agree`, `control_kl`, at 10,000 edits |
| Table 9 (general ability, App. G) | `general/` | `gen_l10k75.json` (unedited, HERMIT, AlphaEdit), `gen_l10k_own.json` (NAS, LyapLock, SUIT, ENCORE), `gen_l10k_slots.json` (neurons vacated only) |
| Table 10 (replicates, App. H) | `replicates/`, `main/` | sets 2 and 3 in `replicates/`; set 1 is the main-table run |
| Table 11 (ablations, App. I) | `ablation/` | each run paired with `main/cf2k_step_v3f_mcf_c075` (`abl2k_*`) or `main/lcf2k_v3f_mcf_c075` (`labl2k_*`) |
| Table 12 (sensitivity, App. I) | `sensitivity/` | each run paired with `main/cf2k_step_v3f_mcf_c075` |
| Table 13 (efficiency, App. J) | `efficiency/` | `eff_{q3,l}_{step,ae}_mcf2k.log`: the lines that start with `timing:` (and HERMIT's `time per edit` lines) |
| Table 14 (taking edits back, App. K) | `revoke/` | `<run>_revoke.json` of `lcf2k_*` (LLaMA) and `cf2k_*` (Qwen3-4B): HERMIT (`lcf2k_v3f_rev200_mcf_c075`, `cf2k_step_v3f_rev200_mcf_c075`), NeuralDB (`*_neuraldb_rev200_mcf_own`; on Qwen3-4B the restarted `cf2k_neuraldb_rev200_mcf_own_b`), the AlphaEdit replay (`*_ae_replay200_mcf_c075`) and the dense editors (`*_{memit,rect,prune,ae}_rev200_mcf_c075`, `*_{nas,lyaplock,suit,encore}_rev200_mcf_own`). |

Tables 2 and 3 list settings; every other table is computed from the files above. Means are over the evaluated cases.
Paired differences use the cases evaluated by both runs, with 5,000 bootstrap resamples of cases (seed 0) and the 95%
percentile interval. Numbers are rounded half up.

### Figures

| Paper | Runs |
|---|---|
| Figure 1 | `scale10k/` LLaMA CounterFact runs and their checkpoint evaluations, each paired with `l10k_noedit_mcf` on the shared cases; MMLU from `general/` |
| Figure 4 | (a) `scale10k/` LLaMA CounterFact checkpoints; (b) `drift/drift_*.json`; (c) `general/`; (d) `scale10k/q25_10k_*` paired with `q25_10k_noedit_mcf` |
| Figure 5 | read-out rows: `readout/struct_qwen_v3f_c075.jsonl`, `readout/struct_llama_c075.jsonl` at 2,000 edits; detector rows: `ablation/` |
| Figure 6 | `cost/slotcurve_qwen.json`, `cost/slotcurve_llama.json` |
| Figure 7 | `revoke/`: the runs of Table 14, KL on the revoked facts' rewrite prompts after editing and after revocation (`kl_rw`) |

Figures 2 and 3 are diagrams.

### Numbers in the text

| Paper | Number | Source |
|---|---|---|
| Section 2 | the pseudo-bias has a standard deviation of about 0.03 on generic text | `pseudo-bias sd` in the HERMIT logs: 0.027, 0.020 and 0.034 in `main/cf2k_step_v3f_mcf_c075.log`, `main/lcf2k_v3f_mcf_c075.log`, `main/q25_v3f_mcf_c075.log` |
| Introduction, Section 3, Figure 1 and Table 1 captions | NeuralDB stores 18,432 numbers per edit on LLaMA, about 184 million after 10,000 edits | the model's dimensions, not a log: one memory row per edit, a key as wide as the MLP (14,336) and a residual as wide as the model (4,096); `ndb_K`, `ndb_R` in `src/se/alphaedit.py` |
| Section 3, Figure 4 caption, Introduction | AlphaEdit on Qwen2.5 collapses after about 6,000 edits and ends at 50.9% efficacy; HERMIT keeps 99.0% | `scale10k/q25_10k_ae_mcf_c075.log` (`p(train)` per batch: 0.92 after 6,000 edits, 0.00 after 7,000); Table 6 |
| Section 3 | HERMIT used 68.5% of LLaMA's edited layer and 51.9% of Qwen2.5's | `neurons used 9827` at the end of `scale10k/l10k_step_v2_mcf_c075.log` and `scale10k/q25_10k_v3f_mcf_c075_primal.log`; layer widths 14,336 and 18,944 |
| Section 3 | on LLaMA, the growing read-out (ramp) costs 2.7 to 4.6 points of generalization at every checkpoint | `readout/struct_llama_c075.jsonl`: `flat` against `ramp`, six checkpoints from 1,000 to 10,000 edits |
| Section 3 | vacating LLaMA's first 10,000 neurons gives a KL of 0.026 | `cost/slotcurve_llama.json`: ranking `var_mix`, 10,000 neurons, held-out wikitext |
| Section 3.6, Introduction, abstract | HERMIT takes 200 edits back in 18 and 19 ms, ending at a KL of 0.0042 and 0.015; editing back takes the dense editors 141 to 842 s and ends at a KL of 1.9 to 8.0 (over 120 times HERMIT's), with the original answer on 66.5 to 100% of the facts (26.0 and 14.0% unedited); re-running AlphaEdit takes 49 to 66 minutes and leaves 0.87 and 0.49; NeuralDB 0.14 and 0.061 | `revoke/<run>_revoke.json`: `seconds`, and `kl_rw` and `true_str` of the revoked facts (Table 14, Figure 7) |
| App. A | in 22 of 24 cases a dense editor's Spe.tok is above the unedited model's (by up to 10.0), its agreement 13.6 to 31.1 points below; HERMIT and NeuralDB differ from the unedited Spe.tok by -0.02, -0.22, +0.02 and -0.02, -0.06, +0.09 | the zsRE runs in `main/` (`neighborhood`, `neigh_agree`; Table 4), paired with `*_noedit_zsre` |
| App. B | the absolute null-space threshold keeps 14,267 to 14,310 of 14,336 dimensions on LLaMA | `prep/suit_U_llama.log` (projector of the absolute setting, per layer) |
| App. B | AlphaEdit with absolute values: 99.3, 95.2, 73.6 | `main/lcf2k_aeabs_mcf_c075` |
| App. B (Table 2) | NAS on Qwen2.5 with layers 7-11 and 4-8, the better run reported | `main/q25_nas_mcf_own` (reported) and `main/q25_nas_mcf_own_l7to11`; `main/q25_nas_zsre_own_l7to11` (reported) and `main/q25_nas_zsre_own` |
| App. C | the earlier setting gives identical results at 2,000 edits | `main/lcf2k_step_v2_mcf_c075` against `main/lcf2k_v3f_mcf_c075` |
| App. H | per-set specificity leads of HERMIT over AlphaEdit | `replicates/` and the set-1 runs in `main/` |
| App. G | MMLU after 3,000, 5,000 and 10,000 edits: 62.6, 61.9, 60.8 under HERMIT and 62.7, 61.9, 60.9 with the neurons only vacated | `general/gen_l10k75.json`, `general/gen_l10k_slots.json` |
| App. J | the Qwen2.5 10,000-edit run took 3 hours 35 minutes; 0.8 to 1.6 seconds per edit | `time per edit` lines of `scale10k/q25_10k_v3f_mcf_c075_primal.log` |
| App. K | the unedited state differs between runs by at most 0.5 (LLaMA) and 1.0 point (Qwen3-4B) | the `unedited` scores of the `revoke/` runs, compared with each other |
| App. K | after revocation, HERMIT's revoked facts match the unedited model (every paired 95% interval contains zero) and its kept edits move by at most 0.06 points; editing back costs MEMIT and RECT 11.7 and 10.1 points of efficacy on LLaMA's kept edits | `per_record` of `revoke/<run>_revoke.json` (records in editing order, the order of `revoke/cf2k_step_v3f_rev200_mcf_c075.jsonl`), paired over records as above |

## Record fields

`src/bench.py` writes, per evaluated case:

- CounterFact: `rewrite` (efficacy), `paraphrase` (generalization), `neighborhood` (specificity), `rewrite_str` (exact
  rewrite); on every `SE_GEN_EVERY`-th record also `fluency` and `consistency`.
- zsRE: `rewrite`, `paraphrase`, `neighborhood` (token accuracy of the gold NQ answer, "Spe. tok" in the appendix),
  `rewrite_str`, `paraphrase_str`; with the reference file of the unedited model also `neigh_agree` (agreement with the
  unedited model's own answer: the zsRE specificity of the main table), `neigh_agree1` and `neigh_fmt`.
- the editor's diagnostics of the edit: `h_norm`, `max_norm`, `delta_norm`, `at_clamp`, and for HERMIT `n_facts`,
  `realised`, `fire_min`, `fire_max`, `det_norm`, `det_sig`, `neurons`, `mined`, `hist`, `retro`, `merged`, `th1`; for
  the linear editors `p_full` (NAS also `vstar_norm` and `nas_skip`).

`<run>_revoke.json` holds `n_edits`, `n_revoked`, `how`, `seconds` (wall time of the revocation; for the replay, of
editing the other 1,800), `neurons_restored`, `not_found`, `revoked_case_ids`, then for `unedited`, `edited` (none for
the replay) and `after` the means over `revoked`, `kept` and `all` records of `rewrite`, `paraphrase`, `rewrite_str`,
`true_str` (every token of the original answer on top), `new_nll`, `true_nll` and `neighborhood`; for the revoked facts
also `kl_rw`, `kl_pa`, `kl_nb` (mean KL from the unedited model after the rewrite, paraphrase and neighbourhood
prompts), their medians and `top1_*` (same top-1 token). `per_record` holds the per-record values of each state.

Records of runs made with earlier versions of the code also carry `minted`, `s_rest`, `n_tok`, `para_top_minted`,
`para_top_own` or `first_scale`, which the released code no longer writes; no table or figure reads them.

## Code versions

The runs were made while the code was developed. `src/` is the final code, with the options that no reported run uses
removed. With the settings in the top-level README it makes every reported run, with two qualifications:

- The `v2` runs on LLaMA (`scale10k/l10k_step_v2_mcf_c075`, its checkpoint evaluations `scale10k/l10k75_v2_eval_n*`, and
  `main/lcf2k_step_v2_mcf_c075`) were made with first-position terms that the final method dropped (their logs print
  `first-position pair`). These terms only act on a subject at position 0, which never occurs on LLaMA because every
  text starts with the start token.
- The 10,000-edit LLaMA CounterFact run (`l10k_step_v2_mcf_c075`) also predates a fix of the fake-subject sampler, which
  changes 7 of the first 10,000 CounterFact requests (none of the first 2,000). It is reproduced with `ST_FAKE_DUP=1`.

Library warnings in the logs show the absolute paths of the environments the runs were made in.
