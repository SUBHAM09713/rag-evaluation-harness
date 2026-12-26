"""Hallucination detectors. Each one gets items {context, query, output} and returns one score
per item: higher = more likely that the output says something the context does not support."""
from __future__ import annotations

import gc
import re

import numpy as np

STOP = set("""a an the and or but if of to in on at for with by from as is are was were be been being it its
this that these those he she they them his her their we you our your not no can could will would should may
might also than then there here which who whom whose what when where why how all any each more most other some
such only own same so too very just into over after before about above below up down out off again further once
have has had having do does did said says says""".split())
WORD = re.compile(r"[A-Za-z][A-Za-z\-']+|\d+(?:[.,]\d+)*")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\-*•])|\n+")


def content_words(text: str) -> list[str]:
    out = []
    for w in WORD.findall(text):
        w = w.lower().strip("'-")
        if (w[:1].isdigit() or len(w) > 3) and w not in STOP:
            out.append(w[:-1] if w.endswith("s") and not w[:1].isdigit() else w)
    return out


def sentences(text: str) -> list[str]:
    parts = [p.strip(" -*•\t") for p in SENT.split(text)]
    return [p for p in parts if len(p.split()) >= 3] or ([text.strip()] if text.strip() else [])


def free(owner, *attrs):
    """Drop the owner's references to big models, then give the GPU memory back."""
    import torch
    for a in attrs:
        setattr(owner, a, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Lexical:
    """Share of the output's content words (and numbers) that never appear in the context."""
    name = "Lexical overlap"

    def score(self, items):
        out = []
        for it in items:
            ctx = set(content_words(it["context"] + " " + it["query"]))
            ws = content_words(it["output"])
            out.append(sum(w not in ctx for w in ws) / len(ws) if ws else 0.0)
        return np.array(out)

    def close(self):
        pass


class NLI:
    """Sentence-level natural language inference. Each output sentence is checked against
    overlapping windows of the context; its support = best entailment over the windows.
    Score = 1 - support of the least supported sentence."""
    name = "NLI (DeBERTa-v3)"

    def __init__(self, model_id="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", window=380, stride=280,
                 max_windows=10, batch=48):
        """window/stride in tokens. NLI models are trained on short premises: a sentence copied word
        for word gets 0.996 entailment on its own but ~0.45 inside a 380-token window."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=torch.float16, use_kernels=False).cuda().eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]
        self.window, self.stride, self.max_windows, self.batch = window, stride, max_windows, batch

    def windows(self, context: str) -> list[str]:
        ids = self.tok(context, add_special_tokens=False)["input_ids"]
        starts = list(range(0, max(len(ids) - self.window, 0) + 1, self.stride)) or [0]
        if starts[-1] + self.window < len(ids):
            starts.append(len(ids) - self.window)
        return [self.tok.decode(ids[s:s + self.window]) for s in starts[: self.max_windows]]

    def entail(self, pairs):
        probs = []
        for i in range(0, len(pairs), self.batch):
            p, h = zip(*pairs[i:i + self.batch])
            enc = self.tok(list(p), list(h), truncation="only_first", max_length=512, padding=True,
                           return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                logits = self.model(**enc).logits.float()
            probs += self.torch.softmax(logits, -1)[:, self.ent].tolist()
        return probs

    def score(self, items):
        out = []
        for it in items:
            sents, wins = sentences(it["output"]), self.windows(it["context"])
            if not sents:
                out.append(0.0)
                continue
            probs = np.array(self.entail([(w, s) for s in sents for w in wins])).reshape(len(sents), len(wins))
            out.append(float(1 - probs.max(1).min()))
        return np.array(out)

    def close(self):
        free(self, "model")


JUDGE_PROMPT = """You check AI responses for hallucinations.

Source text:
\"\"\"
{context}
\"\"\"

Task given to the AI: {query}

AI response:
\"\"\"
{output}
\"\"\"

Does the response contain any claim that contradicts the source text or is not supported by it?
Answer with one word: Yes or No."""


class LLMJudge:
    """A local instruction model asked one yes/no question; score = P(Yes) from the next-token
    probabilities (no text is generated, so the score is deterministic and threshold-able)."""

    def __init__(self, model_id: str, four_bit: bool = False, max_context_tokens: int = 3000, name: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.name = name or model_id.split("/")[-1]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=torch.float16)} if four_bit \
            else {"dtype": torch.float16}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda", use_kernels=False, **kw).eval()
        self.max_ctx = max_context_tokens
        self.yes = [self.tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [self.tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]

    def prompt(self, it) -> str:
        ids = self.tok(it["context"], add_special_tokens=False)["input_ids"]
        ctx = self.tok.decode(ids[: self.max_ctx]) + (" [...]" if len(ids) > self.max_ctx else "")
        msg = JUDGE_PROMPT.format(context=ctx, query=it["query"], output=it["output"])
        return self.tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                            add_generation_prompt=True)

    def score(self, items):
        out = []
        for it in items:
            enc = self.tok(self.prompt(it), return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                logits = self.model(**enc).logits[0, -1].float()
            p = self.torch.softmax(logits, -1)
            y, n = p[self.yes].sum().item(), p[self.no].sum().item()
            out.append(y / (y + n) if y + n > 0 else 0.5)
        return np.array(out)

    def close(self):
        free(self, "model")


class Lettuce:
    """LettuceDetect: a ModernBERT token classifier trained on RAGTruth's TRAIN split to tag
    unsupported answer tokens. Score = highest token probability. Supervised and in-domain here,
    so it is a reference point, not a fair zero-shot competitor."""
    name = "LettuceDetect (trained on RAGTruth)"

    def __init__(self, model_id="KRLabsOrg/lettucedect-base-modernbert-en-v1"):
        from lettucedetect.models.inference import HallucinationDetector
        self.det = HallucinationDetector(method="transformer", model_path=model_id)

    def score(self, items):
        out = []
        for it in items:
            toks = self.det.predict(context=[it["context"]], question=it["query"], answer=it["output"],
                                    output_format="tokens")
            out.append(max((float(t.get("prob", 0.0)) for t in toks), default=0.0))
        return np.array(out)

    def close(self):
        free(self, "det")
