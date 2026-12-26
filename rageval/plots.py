"""Figures for the README. Usage: python -m rageval.plots"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, OUT = Path("results"), Path("assets")
TASKS = ("QA", "Summary", "Data2txt")
TASK_NAMES = {"QA": "Question answering", "Summary": "News summaries", "Data2txt": "Data to text"}
COLORS = ["#9bb8ef", "#2f6fdd", "#1a3f8f"]


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def detector_auc(meta, path):
    dets = sorted(meta["detectors"].items(), key=lambda kv: kv[1]["test_auc"])
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.62 * len(dets)))
    y = np.arange(len(dets))
    for j, (t, c) in enumerate(zip(TASKS, COLORS)):
        ax.scatter([d["by_task"][t]["auc"] for _, d in dets], y + (j - 1) * 0.18, s=22, color=c,
                   label=TASK_NAMES[t], zorder=3)
    auc = [d["test_auc"] for _, d in dets]
    lo = [d["test_auc"] - d["test_auc_95ci"][0] for _, d in dets]
    hi = [d["test_auc_95ci"][1] - d["test_auc"] for _, d in dets]
    ax.errorbar(auc, y, xerr=[lo, hi], fmt="D", color="black", ms=6, capsize=3, label="All 2,700 answers (95% CI)",
                zorder=4)
    for yy, a in zip(y, auc):
        ax.text(a, yy + 0.3, f"{a:.2f}", ha="center", fontsize=8)
    ax.axvline(0.5, color="grey", lw=1, ls="--")
    ax.text(0.5, len(dets) - 0.45, "chance", fontsize=8, color="grey", ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([d["name"] for _, d in dets])
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("ROC-AUC against human hallucination labels (RAGTruth test)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=4)
    ax.grid(axis="x", alpha=0.3)
    clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generator_rates(meta, key, path):
    d = meta["detectors"][key]["by_generator"]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    # GPT-4 and GPT-3.5 sit almost on top of each other: label one above, one below
    offsets = {"gpt-4-0613": (6, -11), "gpt-3.5-turbo-0613": (6, 5)}
    for m, v in d.items():
        ax.scatter(v["human_rate"] * 100, v["detector_rate"] * 100, color=COLORS[1], s=30)
        ax.annotate(m.replace("-0613", "").replace("-chat", "").replace("-instruct", ""),
                    (v["human_rate"] * 100, v["detector_rate"] * 100), xytext=offsets.get(m, (5, 3)),
                    textcoords="offset points", fontsize=8)
    hi = max(max(v["human_rate"], v["detector_rate"]) for v in d.values()) * 100 + 8
    ax.plot([0, hi], [0, hi], color="grey", lw=1, ls="--")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("answers with a hallucination, human labels (%)")
    ax.set_ylabel(f"answers flagged by {meta['detectors'][key]['name'].split(' (')[0]} (%)")
    ax.text(hi * 0.42, hi * 0.36, "flagged = human rate", rotation=45, fontsize=7.5, color="grey", ha="center")
    ax.set_title(f"Spearman rank correlation {meta['detectors'][key]['generator_rank_spearman']:.2f}", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def copilot(cop, path):
    systems = list(cop["systems"])
    types = ["direct", "reasoning", "false premise", "unanswerable", "off-topic"]
    labels = ["Direct facts", "Calculations", "False premise", "Not in the documents", "Off-topic"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.8 / len(systems)
    pal = ["#c9c9c9", "#9bb8ef", "#2f6fdd", "#1a3f8f"]
    for j, s in enumerate(systems):
        v = [cop["systems"][s].get(t, {}).get("correct_%", 0) for t in types]
        ax.bar(np.arange(len(types)) + (j - (len(systems) - 1) / 2) * w, v, w, color=pal[j % 4], label=s)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{l}\n({cop['systems'][systems[0]].get(t, {}).get('n', 0)} questions)"
                        for l, t in zip(labels, types)], fontsize=8.5)
    ax.set_ylabel("handled correctly (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    meta = json.loads((RES / "metaeval.json").read_text())
    detector_auc(meta, OUT / "detector_auc.png")
    best = max((k for k in meta["detectors"] if k != "lettuce"), key=lambda k: meta["detectors"][k]["test_auc"])
    generator_rates(meta, best, OUT / "generator_rates.png")
    if (RES / "copilot.json").exists():
        copilot(json.loads((RES / "copilot.json").read_text()), OUT / "copilot.png")


if __name__ == "__main__":
    main()
