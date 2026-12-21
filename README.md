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
For the code-switched section add a secret `HF_TOKEN` (read-only) and set `CS_DATASET`.
Everything is written to `results/` (CSV, JSON, figures).

```
notebooks/whisper_p22.ipynb   main notebook (runs top to bottom)
notebooks/whisper_p22.py      same notebook as a plain script (jupytext), easier to diff
results/                      metrics, transcripts and figures from our run
report/                       LaTeX report (main.tex) and compiled PDF
```

## Results
See `results/` and `report/report.pdf`.

## References
- A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. ICML 2023.
- A. Conneau et al. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. SLT 2022.
- Hugging Face, *Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers* (S. Gandhi, 2022).
- Libraries: 🤗 Transformers, Datasets, jiwer, Gradio, PyTorch.
