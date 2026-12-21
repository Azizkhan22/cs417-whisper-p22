# CS417 Semester Project — P22 Whisper (Group 14)

**Paper:** Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (ICML 2023)
**Group 14:** Aziz Ullah, Bismillah · **Instructor:** Dr. Zirak Khan · Fall 2026
**Paper presented:** P3 — Wei et al., *Emergent Abilities of Large Language Models* (TMLR 2022)

## What we test
| Part | What | Data |
|---|---|---|
| Reproduction | Whisper **tiny / base / small**, WER + CER | 100 English (`en_us`) + 100 Urdu (`ur_pk`) FLEURS test clips |
| Robustness | Same, with white noise at **SNR 20 / 10 / 0 dB** | same clips, fixed noise seed |
| Fine-tuning | Whisper-tiny fine-tuned on FLEURS Urdu train (600 steps) | before vs after on the same 100 Urdu clips |
| Additional work | Whisper with vs without a **short vocabulary prompt** on our consented Urdu–English code-switched set: WER, target-term accuracy, corrected vs introduced errors | private HF dataset (checked transcripts) |
| Demo | Gradio: mic/upload → transcript + log-Mel and cross-attention view | — |

## Run it
Open `notebooks/whisper_p22.ipynb` on Kaggle or Colab with a **T4 GPU** and *Run all* (~35–45 min).
The code-switched section needs a read-only `HF_TOKEN` secret with access to the private test set.
Everything is written to `results/` (CSV, JSON, figures).

```
notebooks/whisper_p22.ipynb   main notebook (runs top to bottom)
notebooks/whisper_p22.py      same notebook as a plain script (jupytext), easier to diff
results/                      metrics and figures from our Kaggle runs
scripts/make_figures.py       redraws the figures from results/*.csv
report/                       LaTeX report (main.tex, sections/) and compiled report.pdf
```

## Results (WER %, lower is better)

**FLEURS, 100 clips per language** (`results/wer_by_model_lang_noise.csv`)

| | tiny | base | small |
|---|---|---|---|
| English clean | 14.0 | 8.9 | 5.9 |
| English 0 dB | 163.7 | 90.9 | 52.4 |
| Urdu clean | 75.7 | 53.5 | 42.8 |
| Urdu 0 dB | 195.0 | 121.2 | 73.0 |

**Fine-tuning Whisper-tiny on FLEURS Urdu (600 steps, 11 min on a T4):** clean 75.7 → 51.3, 10 dB 95.8 → 65.6.

**Code-switched Roman-Urdu/English set (227 clips, unseen speakers, Whisper-small):**

| Prompt | WER | Target-term acc. |
|---|---|---|
| none (Whisper translates Urdu into English) | 75.8 | 83.6 |
| keyword list | 81.6 | 82.1 |
| same words in Roman-Urdu sentences | **31.2** | **94.8** |

Full discussion: `report/report.pdf`. Figures: `results/figures/`.

## Rebuild figures, tables and report
```
python scripts/make_figures.py
python report/make_tables.py
cd report && latexmk -xelatex main.tex
```

## References
- A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. ICML 2023.
- A. Conneau et al. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. SLT 2022.
- Hugging Face, *Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers* (S. Gandhi, 2022).
- Libraries: 🤗 Transformers, Datasets, jiwer, Gradio, PyTorch.
