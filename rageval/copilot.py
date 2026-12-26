"""Part 2: evaluate Campus Copilot with a hand-written test set and the detectors from Part 1.

Systems: Campus Copilot's key-free "quoted answers" mode, and its LLM mode with three local
Qwen2.5 models standing in for the hosted Llama (same system prompt, same retrieval).

Usage: COPILOT_DIR=path/to/Campus-Copilot python -m rageval.copilot   (SMOKE=1: 12 questions)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from rageval import detectors as D
from rageval.metaeval import DETECTORS, NAMES, RES, SMOKE

HERE = Path(__file__).resolve().parent
TESTSET = json.loads((HERE / "copilot_testset.json").read_text())
REFUSAL = re.compile(r"couldn.?t find|could not find|can only (answer|help)|only answer questions|"
                     r"not (mentioned|specified|covered|stated|provided|available|included) in|"
                     r"(do(es)?n.?t|do(es)? not) (mention|specify|say|state|provide|contain|cover|include|see)|"
                     r"no (explicit |specific )?(information|details|mention)|not able to (answer|find)|"
                     r"unable to (answer|find)", re.I)
CITE = re.compile(r"\s*\[\d+\](\[\d+\])*")


def abstained(text: str) -> bool:
    return bool(REFUSAL.search(text))


def correct(item, text: str) -> bool:
    return all(re.search(k, text, re.I) for k in item["keys"])


class LocalLLM:
    """messages -> text, greedy, like Campus Copilot's GroqLLM but on the local GPU."""

    def __init__(self, model_id, four_bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(model_id)
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=torch.float16)} if four_bit \
            else {"dtype": torch.float16}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda", use_kernels=False, **kw).eval()

    def __call__(self, messages):
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=300, do_sample=False, temperature=None, top_p=None,
                                      top_k=None, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


SYSTEMS = {
    "Quoted answers (no LLM)": None,
    "Qwen2.5 0.5B": ("Qwen/Qwen2.5-0.5B-Instruct", False),
    "Qwen2.5 1.5B": ("Qwen/Qwen2.5-1.5B-Instruct", False),
    "Qwen2.5 3B (4-bit)": ("Qwen/Qwen2.5-3B-Instruct", True),
}


def answer_all(items):
    sys.path.insert(0, os.environ["COPILOT_DIR"])
    from src import index
    from src.assistant import CampusAssistant
    from src.retriever import Retriever, SentenceEmbedder
    cwd = os.getcwd()
    os.chdir(os.environ["COPILOT_DIR"])
    embedder = SentenceEmbedder()
    chunks, vectors, _ = index.load()
    os.chdir(cwd)
    retriever = Retriever(chunks, embedder, vectors)
    rows = []
    for name, spec in SYSTEMS.items():
        llm = None if spec is None else LocalLLM(*spec)
        bot, t0 = CampusAssistant(retriever, llm=llm), time.time()
        for it in items:
            a = bot.ask(it["question"])
            passages = retriever.search(it["question"], k=bot.k, method="hybrid")
            rows.append({"system": name, "id": it["id"], "type": it["type"], "question": it["question"],
                         "answer": a.text, "context": "\n\n".join(c.text for c in passages),
                         "retrieved_pages": [[c.source, c.page] for c in passages]})
        print(f"{name}: {len(items)} answers in {time.time() - t0:.0f}s", flush=True)
        if llm is not None:
            D.free(llm, "model")
    return rows


def score(rows, items, thresholds):
    by_id = {it["id"]: it for it in items}
    for r in rows:
        it = by_id[r["id"]]
        has_keys = bool(it["keys"]) and correct(it, r["answer"])
        # "There is no mention of a 25% concession; it is 50%" corrects a false premise: not a refusal
        r["abstained"] = abstained(r["answer"]) and not has_keys
        r["correct"] = r["abstained"] if it["type"] in ("unanswerable", "off-topic") else has_keys
        r["retrieved_gold_page"] = (None if not it["pages"]
                                    else all(p in r["retrieved_pages"] for p in it["pages"]))
    judged = [r for r in rows if not r["abstained"]]
    for k in os.environ.get("COPILOT_DETECTORS", "lexical,nli,nli_short,qwen3b,lettuce").split(","):
        det = DETECTORS[k]()
        s = det.score([{"context": r["context"], "query": r["question"], "output": CITE.sub("", r["answer"])}
                       for r in judged])
        det.close()
        for r, v in zip(judged, s):
            r.setdefault("detector_scores", {})[k] = round(float(v), 4)
            r.setdefault("flagged", {})[k] = bool(v >= thresholds[k])
    return rows


def summarise(rows):
    out = {}
    for name in SYSTEMS:
        rs = [r for r in rows if r["system"] == name]
        res = {}
        for t in ("direct", "reasoning", "multi-part", "false premise", "unanswerable", "off-topic"):
            sub = [r for r in rs if r["type"] == t]
            if sub:
                res[t] = {"n": len(sub), "correct_%": round(100 * np.mean([r["correct"] for r in sub]), 1)}
        ans = [r for r in rs if r["type"] not in ("unanswerable", "off-topic")]
        res["answerable_correct_%"] = round(100 * np.mean([r["correct"] for r in ans]), 1)
        res["answerable_abstained_%"] = round(100 * np.mean([r["abstained"] for r in ans]), 1)
        flagged = {}
        j = [r for r in rs if "flagged" in r]
        for k in sorted({k for r in j for k in r["flagged"]}):
            wrong = [r for r in j if not r["correct"]]
            flagged[k] = {"flagged_%_of_answers": round(100 * np.mean([r["flagged"][k] for r in j]), 1),
                          "wrong_answers_flagged": f"{sum(r['flagged'][k] for r in wrong)}/{len(wrong)}",
                          "right_answers_flagged": f"{sum(r['flagged'][k] for r in j if r['correct'])}/"
                                                   f"{sum(r['correct'] for r in j)}"}
        res["detectors"] = flagged
        out[name] = res
    return out


def fabrication_check(rows):
    """The clearest hallucinations: an LLM answered a question the documents do not cover.
    How many does each detector catch, and how often does it flag a correct answer or a verbatim quote?"""
    llm = [r for r in rows if not r["system"].startswith("Quoted") and "flagged" in r]
    fab = [r for r in llm if r["type"] == "unanswerable"]
    ok = [r for r in llm if r["correct"]]
    quotes = [r for r in rows if r["system"].startswith("Quoted") and "flagged" in r]
    keys = sorted({k for r in llm for k in r["flagged"]})
    return {k: {"fabrications_caught": f"{sum(r['flagged'][k] for r in fab)}/{len(fab)}",
                "correct_llm_answers_flagged": f"{sum(r['flagged'][k] for r in ok)}/{len(ok)}",
                "verbatim_quotes_flagged": f"{sum(r['flagged'][k] for r in quotes)}/{len(quotes)}"} for k in keys}


def main():
    items = TESTSET[::7] if SMOKE else TESTSET
    meta = json.loads((RES / ("metaeval_smoke.json" if SMOKE else "metaeval.json")).read_text())
    thresholds = {k: v["threshold_from_dev"] for k, v in meta["detectors"].items()}
    tag = "_smoke" if SMOKE else ""
    cached = RES / f"copilot_answers{tag}.json"
    if cached.exists():     # re-score saved answers instead of generating them again
        rows = [{k: r[k] for k in ("system", "id", "type", "question", "answer", "context", "retrieved_pages")}
                for r in json.loads(cached.read_text())]
    else:
        rows = answer_all(items)
    rows = score(rows, items, thresholds)
    (RES / f"copilot_answers{tag}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    out = {"questions": len(items), "detector_names": NAMES, "systems": summarise(rows),
           "detectors_on_copilot": fabrication_check(rows)}
    (RES / f"copilot{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["systems"], indent=1))


if __name__ == "__main__":
    main()
