# Can automatic RAG checks be trusted?

[![tests](https://github.com/SUBHAM09713/rag-evaluation-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/rag-evaluation-harness/actions/workflows/tests.yml)

RAG systems are usually judged by automatic "faithfulness" checks: does the answer stick to the retrieved documents? Before using such a check, I tested whether it agrees with people.

1. **Meta-evaluation:** 5 hallucination detectors scored 2,700 RAG answers that human annotators had already labelled ([RAGTruth](https://huggingface.co/datasets/wandb/RAGTruth-processed) test set, written by GPT-4, GPT-3.5, Llama-2 and Mistral).
2. **Use:** the same detectors and an 80-question hand-written test set evaluated my [Campus Copilot](https://github.com/SUBHAM09713/Campus-Copilot) college-rules assistant.

Everything runs locally on a laptop GPU (RTX 3050, 4 GB).

## Highlights

- **Small LLM judges failed:** Qwen2.5 1.5B and 3B, asked "does this answer contain unsupported claims?", scored ROC-AUC 0.52 and 0.43, at or below chance. Their best F1 equals simply flagging every answer (0.52).
- **The cause is a length bias:** on question answering, the 3B judge's "hallucinated" probability falls as answers get longer (Spearman −0.44), while longer answers are the ones that hallucinate (answer length alone has AUC 0.71). It also flagged honest refusals such as "Unable to answer based on given passages" at 0.99.
- **A free word-overlap rule matched NLI:** the share of answer words missing from the context gets AUC 0.77. A DeBERTa NLI model gets 0.76, and ranks the six answer-writing LLMs in almost the human order (Spearman 0.83).
- **NLI only works with short premises:** a sentence copied word for word from the document gets 0.996 entailment on its own, but about 0.45 inside a 380-token window. Cutting premises to 96 tokens raised AUC from 0.72 to 0.76 and cut false alarms on verbatim quotes from 82% to 15%.
- **The best detector on RAGTruth did not transfer:** LettuceDetect (trained on RAGTruth's train split) reached AUC 0.89 there. On Campus Copilot it caught only 5 of 22 made-up answers, because those were short and reused the documents' own numbers ("Rs. 750", "75,000").
- **Campus Copilot:** with a 3B model it answered 91% of answerable questions correctly and declined 86% of questions the documents don't cover. The 1.5B model was almost as accurate on answerable questions, but made up answers to 64% of the uncovered ones (for example "The duplicate ID card costs Rs. 750").

## Part 1: detectors against human labels

![detector AUC](assets/detector_auc.png)

RAGTruth test: 2,700 answers, 34.9% contain a hallucination (QA 17.8%, summaries 22.7%, data-to-text 64.3%). Each detector's threshold was chosen on 450 separate answers from RAGTruth train, then fixed.

| Detector | ROC-AUC (95% CI) | F1 | Precision | Recall | Seconds / answer |
| --- | --- | --- | --- | --- | --- |
| LettuceDetect, trained on RAGTruth | **0.885** (0.871–0.898) | **0.75** | 0.71 | 0.80 | 0.18 |
| Lexical overlap | 0.765 (0.746–0.783) | 0.64 | 0.53 | 0.81 | 0.00 |
| NLI, 96-token premises | 0.760 (0.743–0.778) | 0.61 | 0.46 | 0.90 | 0.35 |
| NLI, 380-token premises | 0.723 (0.704–0.742) | 0.57 | 0.41 | 0.94 | 1.08 |
| LLM judge: Qwen2.5 1.5B | 0.522 (0.501–0.543) | 0.51 | 0.35 | 0.96 | 0.24 |
| LLM judge: Qwen2.5 3B (4-bit) | 0.430 (0.407–0.450) | 0.51 | 0.35 | 0.95 | 0.50 |
| *Flag every answer* | 0.5 | 0.52 | 0.35 | 1.00 | |

LettuceDetect learned from RAGTruth's training split, so this is home ground for it. The others are zero-shot.

**Ranking the models that wrote the answers.** A detector can be useful even when single verdicts are noisy, if it ranks systems correctly.

![generator rates](assets/generator_rates.png)

Lexical overlap and both NLI versions rank the six LLMs almost as people do (Spearman 0.77–0.83), but the absolute rates are inflated: they flag 38% of GPT-4's answers when people found 9%. The LLM judges got the order wrong (−0.41 and −0.03).

**How the detectors work** (`rageval/detectors.py`):

| Detector | Score |
| --- | --- |
| Lexical overlap | Share of the answer's content words and numbers that never appear in the context |
| NLI | Each answer sentence is checked against overlapping context windows (DeBERTa-v3 trained on MNLI, FEVER, ANLI). Score = 1 − support of the least supported sentence |
| LLM judge | P("Yes") for "Does the response contain any claim that contradicts or is not supported by the source?", read from next-token probabilities, so it is deterministic |
| LettuceDetect | Highest probability that an answer token is unsupported (ModernBERT token classifier) |

A sanity check (`rageval/sanity_judge.py`) confirms the LLM judges are wired correctly: on obvious made-up cases (gate closes at 11 pm instead of 9:30 pm; a "free laptop" added to the fee) the 3B judge gives 0.99 and 1.00, against 0.62 and 0.73 for faithful answers. They fail on real answers, not on toy ones.

## Part 2: evaluating Campus Copilot

80 hand-written questions about the assistant's sample documents (a fictional college's rules), each answerable one with regex "key facts" a correct answer must contain (`rageval/copilot_testset.json`):

| Type | Questions | Example |
| --- | --- | --- |
| Direct facts | 36 | How much does revaluation cost? |
| Calculations | 12 | I paid my fees 80 days late. What is the late fee? (Rs. 100 a day, capped at Rs. 5,000) |
| Several facts | 2 | Which fees are due by 15 July? |
| False premise | 8 | Since revaluation is free, how do I apply for it? |
| Not in the documents | 14 | What is the fine for returning a library book late? |
| Off-topic | 8 | Write a Python function that reverses a list. |

Four systems answered with the same retrieval and system prompt: Campus Copilot's no-LLM "quoted answers" mode, and its LLM mode with local Qwen2.5 models in place of the hosted Llama.

![copilot results](assets/copilot.png)

| System | Answerable, correct (58) | Not in documents, declined (14) | Off-topic, declined (8) |
| --- | --- | --- | --- |
| Quoted answers (no LLM) | 70.7% | 57.1% | 100% |
| Qwen2.5 0.5B | 32.8% | 21.4% | 50.0% |
| Qwen2.5 1.5B | 89.7% | 35.7% | 87.5% |
| Qwen2.5 3B (4-bit) | **91.4%** | **85.7%** | **100%** |

- The quoted mode cannot calculate (25% on calculations), but it can't invent anything either.
- Even the 3B model accepted a false premise: asked "I need 180 credits to graduate. How many is that per semester?", it divided 180 by 8 instead of saying the rule is 160.

**The detectors on Campus Copilot.** The clearest hallucinations are the 22 answers the LLMs gave to questions the documents don't cover. Verbatim quotes are faithful by construction, so any flag on them is a false alarm.

| Detector | Made-up answers caught | Correct answers flagged | Verbatim quotes flagged |
| --- | --- | --- | --- |
| NLI, 96-token premises | 13 / 22 | 32 / 124 | 9 / 62 |
| NLI, 380-token premises | 20 / 22 | 97 / 124 | 51 / 62 |
| LLM judge: Qwen2.5 3B | 15 / 22 | 123 / 124 | 55 / 62 |
| LettuceDetect | 5 / 22 | 20 / 124 | 0 / 62 |
| Lexical overlap | 4 / 22 | 18 / 124 | 0 / 62 |

No detector is good enough to replace the key-fact test set here. Short-premise NLI is the most useful screen: it catches over half the made-up answers while flagging about a quarter of correct ones.

## What I'd do in practice

1. **Label a small sample of your own answers first.** The best detector on a public benchmark caught only 5 of 22 hallucinations on my data.
2. **Don't use a small LLM as the judge.** A judge that rewards long answers rewards the answers most likely to be wrong.
3. **Start from lexical overlap and short-premise NLI:** cheap, fast, and good at comparing systems, even if single verdicts are noisy.
4. **Test what users actually ask:** questions the documents don't cover and false premises separated the 1.5B and 3B models far more than plain fact questions did.

## Limitations

- The Campus Copilot documents are 7 short pages of fictional rules, and the test set is 80 questions written by me: good for finding failure modes, too small for precise rates.
- Key-fact matching can be fooled. One 3B answer said the internship "is not compulsory" and then "mandatory", and still matched "6 weeks".
- Qwen models stand in for the hosted Llama 3.3 70B that Campus Copilot uses; a 70B model would likely decline better.
- Larger judges (7B and up, or API models) may well do better; they don't fit in 4 GB.

## Run it

```bash
pip install -r requirements.txt
python -m rageval.sanity_judge                 # judges point the right way on obvious cases
python -m rageval.metaeval                     # Part 1 (SMOKE=1 for a quick check); about 2 h on an RTX 3050
COPILOT_DIR=../Campus-Copilot python -m rageval.copilot   # Part 2; ~20 min
python -m rageval.plots
pytest -q
```

RAGTruth is read from the parquet files of `wandb/RAGTruth-processed` (set `RAGTRUTH_DIR`). Every score is saved in `results/scores/` and every Campus Copilot answer in `results/copilot_answers.json`.
