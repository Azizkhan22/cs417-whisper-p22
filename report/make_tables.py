"""Turn results/*.csv into LaTeX tables and \\newcommand macros for the report.

Run from the repo root:  python report/make_tables.py
Every number in the report comes from these generated files, never typed by hand.
"""
import json
from pathlib import Path
import pandas as pd

R = Path("results")
OUT = Path("report/generated")
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["tiny", "base", "small"]
CONDS = ["clean", "snr20", "snr10", "snr0"]
COND_LABEL = {"clean": "clean", "snr20": "20 dB", "snr10": "10 dB", "snr0": "0 dB"}
macros = []

def mac(name, value, fmt="{:.1f}"):
    macros.append(f"\\newcommand{{\\{name}}}{{{fmt.format(value) if not isinstance(value, str) else value}}}")

# ---- main WER table -------------------------------------------------------
res = pd.read_csv(R / "wer_by_model_lang_noise.csv")
lines = [r"\begin{tabular}{ll" + "r" * len(MODELS) + "}", r"\toprule",
         "Language & Condition & " + " & ".join(f"\\textit{{{m}}}" for m in MODELS) + r" \\", r"\midrule"]
for lang in ["english", "urdu"]:
    for j, c in enumerate(CONDS):
        row = res[(res.language == lang) & (res.condition == c)].set_index("model")
        cells = []
        best = row.loc[MODELS, "wer"].min()
        for m in MODELS:
            v = row.loc[m, "wer"]
            cells.append(f"\\textbf{{{v:.1f}}}" if v == best else f"{v:.1f}")
        lines.append((lang.capitalize() if j == 0 else "") + f" & {COND_LABEL[c]} & " + " & ".join(cells) + r" \\")
    if lang == "english":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "wer_table.tex").write_text("\n".join(lines))

for _, r in res.iterrows():
    key = f"WER{r.language.capitalize()}{r.model.capitalize()}{r.condition.capitalize().replace('Snr', 'Snr')}"
    key = key.replace("0", "Zero").replace("1", "One").replace("2", "Two")  # macro names must be letters
    mac(key, r.wer)
    mac(key.replace("WER", "CER"), r.cer)

# relative degradation clean -> 0 dB for small
for lang in ["english", "urdu"]:
    for m in MODELS:
        d = res[(res.language == lang) & (res.model == m)].set_index("condition")
        mac(f"Ratio{lang.capitalize()}{m.capitalize()}", d.loc["snr0", "wer"] / d.loc["clean", "wer"], "{:.1f}")

# ---- error types ----------------------------------------------------------
ea = pd.read_csv(R / "error_types.csv")
lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"Language & Model & Sub. & Del. & Ins. \\", r"\midrule"]
for lang in ["english", "urdu"]:
    for j, m in enumerate(MODELS):
        r = ea[(ea.language == lang) & (ea.model == m)].iloc[0]
        lines.append((lang.capitalize() if j == 0 else "") + f" & {m} & {r['sub']:.1f} & {r.dele:.1f} & {r.ins:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "error_types.tex").write_text("\n".join(lines))
for _, r in ea.iterrows():
    for k in ["sub", "dele", "ins"]:
        mac(f"Err{r.language.capitalize()}{r.model.capitalize()}{k.capitalize()}", r[k])

# ---- fine-tuning ----------------------------------------------------------
ft = pd.read_csv(R / "finetune_wer.csv")
meta = json.load(open(R / "finetune_meta.json"))
mac("FTsteps", meta["steps"], "{}")
mac("FTtrainClips", meta["train_clips"], "{:,}")
mac("FTminutes", meta["minutes"], "{:.0f}")
for _, r in ft.iterrows():
    tag = "ZS" if "zero" in r.model else "FT"
    mac(f"FT{tag}{r.condition.capitalize().replace('10', 'Ten')}WER", r.wer)
    mac(f"FT{tag}{r.condition.capitalize().replace('10', 'Ten')}CER", r.cer)

# ---- code-switched --------------------------------------------------------
cs_path = R / "codeswitch_prompt.csv"
SET_TAG = {"no prompt": "None", "keyword list": "List", "Roman-Urdu sentence": "Sent"}
if cs_path.exists():
    cs = pd.read_csv(cs_path)
    ch = pd.read_csv(R / "codeswitch_error_changes.csv")
    cat = pd.read_csv(R / "codeswitch_by_category.csv")
    cm = json.load(open(R / "codeswitch_meta.json"))
    mac("CSsize", cm["dataset_size"], "{}")
    mac("CSeval", cm["eval_utts"], "{}")
    mac("CSnTerms", len(cm["terms"]), "{}")
    for n, t in cm["prompt_tokens"].items():
        mac(f"CStok{SET_TAG[n]}", t, "{}")
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Cond. & Prompt & WER & CER & Term acc. & Entity rec. \\", r"\midrule"]
    for j, (_, r) in enumerate(cs.iterrows()):
        if j and r.condition != cs.iloc[j - 1].condition: lines.append(r"\midrule")
        lines.append(f"{COND_LABEL[r.condition]} & {r.setting} & {r.wer:.1f} & {r.cer:.1f} & {r.term_acc:.1f} & {r.entity_recall:.1f} \\\\")
        tag = ("Clean" if r.condition == "clean" else "Ten") + SET_TAG[r.setting]
        mac(f"CS{tag}WER", r.wer); mac(f"CS{tag}CER", r.cer); mac(f"CS{tag}Term", r.term_acc); mac(f"CS{tag}Ent", r.entity_recall)
    mac("CStermOcc", cs.term_occurrences.iloc[0], "{}"); mac("CSentN", cs.entities.iloc[0], "{}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "codeswitch_table.tex").write_text("\n".join(lines))
    for _, r in ch.iterrows():
        tag = ("Clean" if r.condition == "clean" else "Ten") + SET_TAG[r.setting]
        mac(f"CS{tag}Corrected", r.corrected_errors, "{}")
        mac(f"CS{tag}Introduced", r.introduced_errors, "{}")
    names = {"A": "pure Urdu", "B": "pure English", "C": "light CS", "D": "heavy CS", "E": "CS between sent.",
             "F": "commands + entities", "G": "numbers/dates", "H": "trap sentences", "FS": "free speech"}
    piv = cat.pivot(index="category", columns="setting", values="wer")
    n = cat.groupby("category").n.first()
    order = [c for c in ["A", "B", "C", "D", "E", "F", "G", "H", "FS"] if c in piv.index]
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Cat. & Content & $n$ & None & List & Sentence \\", r"\midrule"]
    for c in order:
        vals = [piv.loc[c, k] for k in SET_TAG]
        best = min(vals)
        cells = [f"\\textbf{{{v:.1f}}}" if v == best else f"{v:.1f}" for v in vals]
        lines.append(f"{c} & {names.get(c, c)} & {n[c]} & " + " & ".join(cells) + r" \\")
        for k, v in zip(SET_TAG.values(), vals):
            mac(f"CScat{c.replace('FS', 'Fs')}{k}", v)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "codeswitch_category.tex").write_text("\n".join(lines))
    mac("CShasResults", "1", "{}")
else:
    mac("CShasResults", "0", "{}")

(OUT / "numbers.tex").write_text("\n".join(macros) + "\n")
print(f"wrote {len(macros)} macros and tables to {OUT}")
