"""Compare completed A100 jobs to the corresponding upstream cases without changing progress."""
import csv
import json
from statistics import fmean

from progress import ROOT, RESULTS, TRACK, check, matrix, write


def scores(folder, name, dataset):
    keys = ("rewrite", "paraphrase", "neigh_agree" if dataset == "zsre" else "neighborhood")
    with (folder / f"{name}.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    return [100 * fmean(r[k] for r in rows) for k in keys]


def compare():
    with (TRACK / "progress.csv").open(encoding="utf8") as f:
        jobs = {r["run"]: r for r in csv.DictReader(f)}
    runs = matrix()
    if set(jobs) != set(runs.values()):
        raise ValueError("Expected one entry for each Table 1 run")
    body = []
    for (_, method, ds), name in runs.items():
        r = jobs[name]
        if r["state"] != "verified":
            continue
        checked = check(RESULTS, name, ds, method)
        if checked != [r[k] for k in ("eff_pct", "gen_pct", "spe_pct")]:
            raise ValueError(f"Stale progress.csv scores for {name}")
        new = scores(RESULTS, name, ds)
        old = scores(ROOT / "logs/main", name, ds)
        delta = " / ".join(f"{a-b:+.3f}" if abs(a-b) >= 0.0005 else "0.000" for a, b in zip(new, old))
        current = " / ".join(f"{v:.3f}" for v in new)
        reference = " / ".join(f"{v:.3f}" for v in old)
        dataset = "zsRE" if ds == "zsre" else "CounterFact"
        body.append(f"| {r['model']} | {r['method']} | {dataset} | "
                    f"[{current}](../logs/multi_seed_log/main/{name}.log) | "
                    f"[{reference}](../logs/main/{name}.log) | {delta} |")
    header = [
        "# Table 1 · A100 复现对照（seed 0）", "",
        f"已验证 {len(body)}/{len(runs)} 组，每组 2,000 条。未完成的组见[进度表](progress.csv)。", "",
        "三项依次为编辑成功率、泛化性、特异性。分数由两份逐条 JSONL 分别求均值，差值取本次减原版，最后才舍入。点击分数可查看完整日志。", "",
        "| 模型 | 方法 | 数据集 | 本次（%） | 原版（%） | 差值（百分点） |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    notes = [
        "", "两套数据的前两项取 `rewrite`、`paraphrase`。特异性在 CounterFact 取 `neighborhood`，在 zsRE 取 `neigh_agree`。Unedited 的前两项反映原始模型对目标答案的得分，没有执行编辑。", "",
        "本次固定使用原日志中的上下文模板。原始日志含不同版本的实验代码，详见[版本说明](../logs/README.md#code-versions)和[复现设置](README.md)。单次运行的差值不能确定差异的原因。", "",
    ]
    write(TRACK / "RESULTS.md", "\n".join(header + body + notes))


if __name__ == "__main__":
    compare()
