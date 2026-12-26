"""Part 1: can automatic faithfulness checks be trusted? Every detector scores RAGTruth answers
whose hallucinations were labelled by human annotators.

- dev: 450 answers from RAGTruth train (150 per task), used ONLY to pick each detector's threshold
- test: all 2,700 RAGTruth test answers (900 QA, 900 summaries, 900 data-to-text)

Usage: python -m rageval.metaeval      (SMOKE=1: 30 dev + 60 test answers)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from rageval import detectors as D

SMOKE = os.environ.get("SMOKE") == "1"
DATA = Path(os.environ.get("RAGTRUTH_DIR", "data/data"))
RES = Path("results")
SCORES = RES / ("scores_smoke" if SMOKE else "scores")
TASKS = ("QA", "Summary", "Data2txt")

DETECTORS = {
    "lexical": lambda: D.Lexical(),
    "nli": lambda: D.NLI(),
    "nli_short": lambda: D.NLI(window=96, stride=48, max_windows=150, batch=96),
    "qwen1.5b": lambda: D.LLMJudge("Qwen/Qwen2.5-1.5B-Instruct", name="LLM judge: Qwen2.5 1.5B"),
    "qwen3b": lambda: D.LLMJudge("Qwen/Qwen2.5-3B-Instruct", four_bit=True, name="LLM judge: Qwen2.5 3B (4-bit)"),
    "lettuce": lambda: D.Lettuce(),
}
NAMES = {"lexical": "Lexical overlap", "nli": "NLI, 380-token premises",
         "nli_short": "NLI, 96-token premises", "qwen1.5b": "LLM judge: Qwen2.5 1.5B",
         "qwen3b": "LLM judge: Qwen2.5 3B (4-bit)", "lettuce": "LettuceDetect (trained on RAGTruth)"}


def load(split: str) -> pd.DataFrame:
    d = pd.read_parquet(DATA / f"{split}-00000-of-00001.parquet")
    d["label"] = [int(x["evident_conflict"] > 0 or x["baseless_info"] > 0) for x in d["hallucination_labels_processed"]]
    d["id"] = split + "-" + d["id"].astype(str)
    return d[["id", "query", "context", "output", "task_type", "model", "label"]].reset_index(drop=True)


def splits():
    test, train = load("test"), load("train")
    dev = pd.concat([train[train.task_type == t].sample(150, random_state=0) for t in TASKS]).reset_index(drop=True)
    if SMOKE:
        dev = dev.groupby("task_type").head(10).reset_index(drop=True)
        test = test.groupby("task_type").head(20).reset_index(drop=True)
    return dev, test


def run_detector(key: str, frames: dict[str, pd.DataFrame], chunk: int = 150):
    """Score every answer, saving after each chunk so a crash loses little."""
    path = SCORES / f"{key}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [(r.id, r) for f in frames.values() for r in f.itertuples() if r.id not in done]
    if not todo:
        return done
    det, t0 = DETECTORS[key](), time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        s = det.score([{"context": r.context, "query": r.query, "output": r.output} for _, r in part])
        done.update({k: float(v) for (k, _), v in zip(part, s)})
        path.write_text(json.dumps(done))
        print(f"  {key}: {len(done)} scored, {time.time() - t0:.0f}s", flush=True)
    det.close()
    secs = path.with_suffix(".seconds")
    prev = json.loads(secs.read_text()) if secs.exists() else {"seconds": 0.0, "n": 0}
    secs.write_text(json.dumps({"seconds": prev["seconds"] + time.time() - t0, "n": prev["n"] + len(todo)}))
    return done


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    f1 = [precision_recall_fscore_support(y, s >= c, average="binary", zero_division=0)[2] for c in cands]
    return float(cands[int(np.argmax(f1))])


def boot_auc(y, s, n=1000, seed=0):
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def evaluate(key, scores, dev, test):
    sd, st = dev.id.map(scores).to_numpy(), test.id.map(scores).to_numpy()
    yd, yt = dev.label.to_numpy(), test.label.to_numpy()
    thr = best_threshold(yd, sd)
    pred = st >= thr
    p, r, f, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    out = {"name": NAMES[key], "threshold_from_dev": round(thr, 4),
           "test_auc": round(roc_auc_score(yt, st), 3), "test_auc_95ci": boot_auc(yt, st),
           "test_precision": round(p, 3), "test_recall": round(r, 3), "test_f1": round(f, 3), "by_task": {}}
    for t in TASKS:
        m = (test.task_type == t).to_numpy()
        pt, rt, ft, _ = precision_recall_fscore_support(yt[m], pred[m], average="binary", zero_division=0)
        out["by_task"][t] = {"auc": round(roc_auc_score(yt[m], st[m]), 3), "f1": round(ft, 3),
                             "precision": round(pt, 3), "recall": round(rt, 3)}
    # Can the detector rank the six answer-writing LLMs by how often they hallucinate?
    g = test.assign(pred=pred).groupby("model").agg(human=("label", "mean"), detector=("pred", "mean"))
    out["by_generator"] = {m: {"human_rate": round(v.human, 3), "detector_rate": round(v.detector, 3)}
                           for m, v in g.iterrows()}
    out["generator_rank_spearman"] = round(float(spearmanr(g.human, g.detector).statistic), 3)
    return out


def main():
    RES.mkdir(exist_ok=True)
    SCORES.mkdir(exist_ok=True)
    dev, test = splits()
    out = {"dev_answers": len(dev), "test_answers": len(test),
           "test_hallucination_rate": round(float(test.label.mean()), 3),
           "test_rate_by_task": {t: round(float(test[test.task_type == t].label.mean()), 3) for t in TASKS},
           "detectors": {}}
    keys = os.environ.get("DETECTORS", ",".join(DETECTORS)).split(",")
    for k in keys:
        scores = run_detector(k, {"dev": dev, "test": test})
        out["detectors"][k] = evaluate(k, scores, dev, test)
        t = json.loads((SCORES / f"{k}.seconds").read_text())
        out["detectors"][k]["seconds_per_answer"] = round(t["seconds"] / max(t["n"], 1), 3)
        print(k, json.dumps({x: out["detectors"][k][x] for x in ("test_auc", "test_f1")}), flush=True)
    (RES / ("metaeval_smoke.json" if SMOKE else "metaeval.json")).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
