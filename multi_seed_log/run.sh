#!/usr/bin/env bash
# One independent Table 1 run. Execute in the repository root.
set -euo pipefail
for v in "${!SE_@}" "${!ST_@}"; do unset "$v"; done
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SE_N=2000 SE_BATCH=100 SE_DTYPE=bf16 SE_GEN_EVERY=10 SE_EVAL_STRIDE=1 SE_CLAMP=0.75 SE_EDITOR=alphaedit
p=$1; method=$2; export SE_DS=$3
case "$p" in
 cf2k) export SE_MODEL=Qwen3-4B; ndb=9; layer=10 ;;
 q25) export SE_MODEL=Qwen2.5-7B-Instruct; ndb=7; layer=8 ;;
 lcf2k) export SE_MODEL=Llama-3.1-8B-Instruct; ndb=7; layer=8 ;;
 *) exit 2 ;;
esac
d=data/$SE_MODEL
test -s "$d/contexts.json"
case $SE_DS in
 mcf) ;;
 zsre) export SE_NQREF=$d/nq_unedited.json
       .venv/bin/python -c 'import json,sys; assert len(json.load(open(sys.argv[1]))["greedy"])==2000' "$SE_NQREF" ;;
 *) exit 2 ;;
esac
name=${p}_${method}_${SE_DS}
case "$method" in
 hermit) export SE_EDITOR=step ST_RANK=var_mix SE_SAVE_AT=2000
         test -s "$d/neuron_rank_l$layer.pt"
         name=${p}_v3f_${SE_DS}_c075
         if [[ $p-$SE_DS == cf2k-mcf ]]; then name=cf2k_step_v3f_mcf_c075; export SE_SAVE_AT=500,1000,2000; fi ;;
 noedit) export SE_NOEDIT=1; if [[ $p-$SE_DS == lcf2k-mcf ]]; then name+=_b; fi ;;
 ae) name+=_c075; export SE_SAVE_AT=2000 ;;
 memit|rect|prune)
     export SE_BASELINE=memit
     if [[ $method == rect ]]; then export SE_RECT_K=0.2; fi
     if [[ $method == prune ]]; then export SE_PRUNE=log; fi
     if [[ $name == cf2k_prune_zsre ]]; then name+=_r2; fi
     name+=_c075 ;;
 nas|suit|lyaplock|encore|neuraldb)
     export SE_BASELINE=$method; name+=_own
     if [[ $name == q25_nas_zsre_own ]]; then name+=_l7to11; export SE_AE_LAYERS=7,8,9,10,11; fi
     if [[ $method == neuraldb ]]; then export SE_AE_LAYERS=$ndb; fi ;;
 *) exit 2 ;;
esac
test -s "logs/main/$name.log"
out=out/a100/runs
mkdir -p "$out"
base=$out/$name
if [[ -e "$base.log" || -e "$base.jsonl" || -e "logs/multi_seed_log/main/$name.log" ]]; then echo "already exists: $name"; exit 1; fi
set -o noclobber
echo "$$ $(date -u +%FT%TZ)" > "$base.start"
env | grep -E '^(SE_|ST_)' | sort > "$base.env"
trap 'rc=$?; echo "$rc $(date -u +%FT%TZ)" > "$base.exit"' EXIT
.venv/bin/python -u src/bench.py "$base.jsonl" > "$base.log" 2>&1
test "$(wc -l < "$base.jsonl")" -eq 2000
grep -q '^done$' "$base.log"
if [[ $SE_DS == zsre ]]; then test "$(grep -c '"neigh_agree"' "$base.jsonl")" -eq 2000; fi
mkdir -p logs/multi_seed_log/main
cp -n "$base.log" "$base.jsonl" logs/multi_seed_log/main/
