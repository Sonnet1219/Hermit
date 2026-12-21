"""Track Table 1 using only local A100 captures. Author logs supply names and expected IDs, never scores."""
import csv
import io
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "logs/multi_seed_log/main"
WORK = ROOT / "out/a100/runs"
TRACK = ROOT / "multi_seed_log"
MODELS = {"cf2k": "Qwen3-4B", "q25": "Qwen2.5-7B-Instruct", "lcf2k": "Llama-3.1-8B-Instruct"}
METHODS = {"hermit": "HERMIT", "ae": "AlphaEdit", "noedit": "Unedited", "memit": "MEMIT",
           "rect": "RECT", "prune": "PRUNE", "nas": "NAS", "lyaplock": "LyapLock",
           "suit": "SUIT", "encore": "ENCORE", "neuraldb": "NeuralDB"}


def matrix():
    available = {}
    for log in (ROOT / "logs/main").glob("*.log"):
        name = log.stem
        if name in {"lcf2k_step_v2_mcf_c075", "lcf2k_aeabs_mcf_c075",
                    "q25_nas_mcf_own_l7to11", "q25_nas_zsre_own"}:
            continue
        prefix, editor, *_ = name.split("_")
        editor = "hermit" if editor in ("step", "v3f") else editor
        key = (prefix, editor, "zsre" if "_zsre" in name else "mcf")
        if key in available:
            raise ValueError(key)
        available[key] = name
    if len(available) != 66:
        raise ValueError("Expected the 66 Table 1 runs at revision 6c18028")
    return {(p, e, d): available[p, e, d] for e in METHODS for p in MODELS for d in ("mcf", "zsre")}


def check(folder, name, ds, editor):
    log = (folder / (name + ".log")).read_text(encoding="utf8")
    rows = [json.loads(line) for line in (folder / (name + ".jsonl")).read_bytes().splitlines()]
    ids = [x["case_id"] for x in rows]
    expected = [json.loads(line)["case_id"] for line in (ROOT / "logs/main" / (name + ".jsonl")).read_bytes().splitlines()]
    if len(set(ids)) != 2000 or len(ids) != 2000 or ids != expected:
        raise ValueError("case IDs or order")
    if not log.rstrip().endswith("done") or "evaluated 2000" not in log or "Traceback (" in log:
        raise ValueError("log not complete")
    if editor == "noedit":
        if "no edits: evaluation of the unedited model" not in log:
            raise ValueError("noedit")
    elif re.findall(r"^edited (\d+) / 2000", log, re.M) != [str(i) for i in range(100, 2001, 100)]:
        raise ValueError("editing sequence")
    if editor == "hermit" and not ("editor HERMIT:" in log and "neuron ranking var_mix" in log):
        raise ValueError("HERMIT settings")
    keys = ["rewrite", "paraphrase", "neighborhood", "rewrite_str"]
    if ds == "zsre":
        keys += ["neigh_agree", "paraphrase_str", "neigh_agree1", "neigh_fmt"]
    elif [i for i, row in enumerate(rows) if "fluency" in row] != list(range(0, 2000, 10)):
        raise ValueError("generation stride")
    if any(not math.isfinite(r[k]) or not 0 <= r[k] <= 1 for r in rows for k in keys):
        raise ValueError("invalid score")
    summary = next(l for l in log.splitlines() if l.startswith("all "))
    if ds == "mcf":
        keys += ["fluency", "consistency"]
        summary += " " + next(l for l in log.splitlines() if l.startswith("fluency "))
    means = {}
    for k in keys:
        raw = [r[k] for r in rows if k in r]
        means[k] = 100 * statistics.fmean(raw)
        reported = float(re.search(r"\b" + k + r"\s+([0-9.]+)", summary)[1])
        if not math.isfinite(means[k]) or abs(means[k] - reported) > 0.005001:
            raise ValueError(k)
    return [f"{means[k]:.4f}" for k in ("rewrite", "paraphrase", "neigh_agree" if ds == "zsre" else "neighborhood")]


def read(path):
    return path.read_text(encoding="utf8", errors="replace") if path.is_file() else ""


def write(path, content):
    if read(path) != content:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf8", newline="")
        tmp.replace(path)


def report():
    table = TRACK / "progress.csv"
    previous = {row["run"]: row for row in csv.DictReader(io.StringIO(read(table)))}
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(["model", "method", "dataset", "seed", "state", "edits", "evaluated", "eff_pct", "gen_pct",
                  "spe_pct", "run", "start_utc", "end_utc", "local_checkpoint", "command"])
    counts = {}
    active = []
    for (p, e, d), n in matrix().items():
        old = previous.get(n, {})
        completed = (RESULTS / (n + ".jsonl")).is_file() and (RESULTS / (n + ".log")).is_file()
        if old.get("state") == "verified" and not completed:
            raise ValueError(f"Missing verified result pair for {n}. Restore the files before updating.")
        folder = RESULTS if completed else WORK
        log = read(folder / (n + ".log"))
        nedit = (re.findall(r"^edited (\d+) / 2000", log, re.M) or ["0"])[-1]
        neval = (re.findall(r"^evaluated (\d+)", log, re.M) or ["0"])[-1]
        scores = [""] * 3
        start = read(WORK / (n + ".start")).split()
        end = read(WORK / (n + ".exit")).split()
        state = "waiting_weights" if p == "lcf2k" and not (WORK.parent / "llama.verified").exists() else "pending"
        if completed:
            scores = check(RESULTS, n, d, e)
            state = "verified"
            if not start and not end:
                start, end = [old.get("start_utc", "")], [old.get("end_utc", "")]
        elif end or "Traceback (most recent call last)" in log:
            state = "failed" if not end or end[0] != "0" else "check_required"
        elif start or log:
            state = "interrupted" if (WORK / (n + ".interrupted")).exists() else "running"
            active.append(f"{n} {state} {nedit}/{neval}")
        elif old.get("state") in {"interrupted", "check_required", "failed", "running"}:
            # A new checkout has the last snapshot, but no live evidence of a running process.
            state = "check_required" if old["state"] == "running" else old["state"]
            nedit, neval = old["edits"], old["evaluated"]
            start, end = [old["start_utc"]], [old["end_utc"]]
        counts[state] = counts.get(state, 0) + 1
        checkpoints = [str(i) for i in (500,1000,2000) if (WORK / f"{n}_dW{i}.pt").is_file()]
        out.writerow([MODELS[p], METHODS[e], d, 0, state, "" if e == "noedit" else nedit, neval, *scores, n,
                      start[-1] if start else "", end[-1] if end else "", "+".join(checkpoints),
                      f"bash multi_seed_log/run.sh {p} {e} {d}"])
    write(table, stream.getvalue())
    print(counts, *active, flush=True)


if __name__ == "__main__":
    report()
