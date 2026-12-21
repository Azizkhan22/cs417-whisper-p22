"""Redraw the result figures from results/*.csv (same plotting code as the notebook).

Usage (repo root):  python scripts/make_figures.py
The notebook draws these figures during the Kaggle run; this script redraws them from the
saved CSVs so the repo's figures always match the committed numbers.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results"); F = R / "figures"; F.mkdir(parents=True, exist_ok=True)
MODELS = ["tiny", "base", "small"]
SNRS_DB = [20, 10, 0]
conditions = ["clean"] + [f"snr{s}" for s in SNRS_DB]
params = {"tiny": 39, "base": 74, "small": 244}

res = pd.read_csv(R / "wer_by_model_lang_noise.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, lang in zip(axes, ["english", "urdu"]):
    for cond in conditions:
        d = res[(res.language == lang) & (res.condition == cond)].set_index("model").loc[MODELS]
        ax.plot([params[m] for m in MODELS], d.wer, marker="o", label=cond)
    ax.set_xscale("log"); ax.set_xticks([params[m] for m in MODELS]); ax.set_xticklabels([f"{m}\n{params[m]}M" for m in MODELS])
    ax.minorticks_off()
    ax.set_title(f"FLEURS {lang}"); ax.set_ylabel("WER (%)"); ax.grid(alpha=.3)
axes[0].legend(title="condition")
plt.tight_layout(); plt.savefig(F / "wer_vs_model_size.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, lang in zip(axes, ["english", "urdu"]):
    for m in MODELS:
        d = res[(res.language == lang) & (res.model == m)].set_index("condition").loc[conditions]
        ax.plot(["clean", "20 dB", "10 dB", "0 dB"], d.wer, marker="o", label=m)
    ax.set_title(f"FLEURS {lang}: WER vs noise"); ax.set_ylabel("WER (%)"); ax.set_xlabel("SNR"); ax.grid(alpha=.3)
axes[0].legend(title="model")
plt.tight_layout(); plt.savefig(F / "wer_vs_noise.png", dpi=200); plt.close()

log = pd.read_csv(R / "finetune_log.csv"); ft_res = pd.read_csv(R / "finetune_wer.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
tr = log.dropna(subset=["loss"]); ev = log.dropna(subset=["eval_loss"])
axes[0].plot(tr.step, tr.loss, label="train"); axes[0].plot(ev.step, ev.eval_loss, marker="o", label="dev")
axes[0].set_xlabel("step"); axes[0].set_ylabel("loss"); axes[0].set_title("Whisper-tiny Urdu fine-tune"); axes[0].legend(); axes[0].grid(alpha=.3)
p = ft_res.pivot(index="condition", columns="model", values="wer").loc[["clean", "snr10"]]
p.plot.bar(ax=axes[1], rot=0); axes[1].set_ylabel("WER (%)"); axes[1].set_title("Urdu WER before vs after"); axes[1].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(F / "finetune.png", dpi=200); plt.close()

ea = pd.read_csv(R / "error_types.csv")
ax = ea.set_index(["language", "model"]).loc[[(l, m) for l in ["english", "urdu"] for m in MODELS]].plot.bar(stacked=True, figsize=(9, 3.8), rot=30)
ax.set_ylabel("% of reference words"); ax.set_title("Error types (clean)"); plt.tight_layout()
plt.savefig(F / "error_types.png", dpi=200); plt.close()

cs_path = R / "codeswitch_prompt.csv"
if cs_path.exists():
    cs_res = pd.read_csv(cs_path); cs_cat = pd.read_csv(R / "codeswitch_by_category.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    cs_res.pivot(index="condition", columns="setting", values="wer").plot.bar(ax=axes[0], rot=0)
    axes[0].set_ylabel("WER (%)"); axes[0].set_title("Code-switched set: WER (whisper-small)")
    cs_res.pivot(index="condition", columns="setting", values="term_acc").plot.bar(ax=axes[1], rot=0)
    axes[1].set_ylabel("%"); axes[1].set_title("Target-term accuracy")
    cs_cat.pivot(index="category", columns="setting", values="wer").plot.bar(ax=axes[2], rot=0)
    axes[2].set_ylabel("WER (%)"); axes[2].set_title("WER by category (clean)")
    for a_ in axes: a_.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(F / "codeswitch_prompt.png", dpi=200); plt.close()
print(sorted(p.name for p in F.iterdir()))
