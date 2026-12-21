#!/usr/bin/env bash
# Run from the root of the checkout after verifying the model files.
set -eu
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
source .venv/bin/activate
case $1 in
 cf2k) export SE_MODEL=Qwen3-4B; layer=10 ;;
 q25) export SE_MODEL=Qwen2.5-7B-Instruct; layer=8 ;;
 lcf2k) export SE_MODEL=Llama-3.1-8B-Instruct; layer=8 ;;
 *) exit 2 ;;
esac
d=data/$SE_MODEL
test -s models/$SE_MODEL/model.safetensors.index.json
mkdir -p "$d" out/a100
python - "$d" "$1" <<'PY'
import ast,json,sys
from pathlib import Path
d=Path(sys.argv[1])
src=next(Path("logs/main").glob(sys.argv[2]+"_*v3f_mcf_c075.log"))
a=ast.literal_eval(next(l.split("context templates: ",1)[1] for l in src.read_text().splitlines() if l.startswith("context templates: ")))
assert len(a)==6 and all('{}' in x for x in a)
f=d/'contexts.json'
if not f.exists(): f.write_text(json.dumps(a,indent=2))
assert json.loads(f.read_text())==a, "Existing context file differs, review it before use"
print("Template source",src)
PY
case ${2:-edit} in
 edit)
  test -s "$d/cov_l$layer.npz" || python src/stats_cov.py "$layer" 100000 "$d/cov_l$layer.npz"
  test -s "$d/xstats_l$layer.pt" || SE_DS=mcf SE_N=10 SE_BATCH=10 SE_EDIT_ONLY=1 ST_RANK=imp python src/bench.py "out/a100/init_$SE_MODEL.jsonl"
  test -s "$d/neuron_rank_l$layer.pt" || python src/slot_rank2.py "out/a100/rank_$SE_MODEL.json" ;;
 nq)
  test -s "$d/nq_unedited.json" || SE_N=2000 python src/nq_unedited.py "$d/nq_unedited.json" ;;
 linear)
  for ((i=layer-4;i<=layer;i++)); do
   test -s "$d/cov_l$i.npz" || python src/stats_cov.py "$i" 100000 "$d/cov_l$i.npz"
  done ;;
 *) exit 2 ;;
esac
echo "ready: $* $(date -u +%FT%TZ)"
