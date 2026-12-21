# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # P22 — Whisper: Robust Speech Recognition via Large-Scale Weak Supervision
# **CS417 Semester Project — Group 14** (Aziz Ullah, Bismillah) · Instructor: Dr. Zirak Khan
#
# Paper: Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, ICML 2023.
#
# **What this notebook does (runs top to bottom on a free T4 GPU — Kaggle or Colab):**
# 1. **Reproduction** — transcribe 100 English (`en_us`) and 100 Urdu (`ur_pk`) FLEURS test clips with Whisper *tiny*, *base* and *small*; measure WER (and CER).
# 2. **Robustness** — repeat at three additive-noise levels (SNR 20, 10, 0 dB).
# 3. **Fine-tuning** — briefly fine-tune Whisper-tiny on FLEURS Urdu train and re-measure WER on the same 100 Urdu clips.
# 4. **Additional work** — on our own consented Urdu–English code-switched set, compare Whisper with vs without a short vocabulary prompt: WER, target-term accuracy, corrected vs introduced errors.
# 5. **Error analysis + Gradio demo** with a view of the model's internals (log-Mel input and decoder cross-attention).
#
# All results (CSV/JSON/PNG) are written to `results/` so they can be committed and used in the report.

# %% [markdown]
# ## 0. Setup

# %%
# !pip -q install "datasets>=2.19,<4.0" "transformers>=4.44,<4.47" "accelerate>=0.33" jiwer==3.0.4 evaluate soundfile librosa gradio
import importlib, subprocess, sys
def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
_pip("datasets>=2.19,<4.0", "transformers>=4.44,<4.47", "accelerate>=0.33", "jiwer==3.0.4", "soundfile", "librosa", "gradio>=4.40")

# %%
import os, json, time, random, re, math, gc, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import jiwer
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

# Where outputs go. On Kaggle /kaggle/working is persisted with the notebook version.
ON_KAGGLE = Path("/kaggle/working").exists()
ON_COLAB = "google.colab" in sys.modules
OUT = Path("/kaggle/working/results") if ON_KAGGLE else Path("results")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

N_PER_LANG = 100          # clips per language (brief: 100 English + 100 Urdu)
MODELS = ["tiny", "base", "small"]
SNRS_DB = [20, 10, 0]     # three noise levels; "clean" is evaluated separately
BATCH = 16
SR = 16_000

# %% [markdown]
# ### Hugging Face token (only needed for our private code-switched dataset)
# Add a secret named **`HF_TOKEN`** (Kaggle: *Add-ons → Secrets*; Colab: the key icon). Never paste a token into a cell.
# Set `CS_DATASET` to the private dataset id.

# %%
CS_DATASET = os.environ.get("CS_DATASET", "")   # e.g. "username/dataset-name" — filled in below
HF_TOKEN = None
try:
    if ON_KAGGLE:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    elif ON_COLAB:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
except Exception as e:
    print("No HF_TOKEN secret found:", type(e).__name__)
HF_TOKEN = HF_TOKEN or os.environ.get("HF_TOKEN")
print("HF token available:", bool(HF_TOKEN))

# %% [markdown]
# ## 1. Data — FLEURS English and Urdu test clips
# FLEURS (Conneau et al., 2022) has ~12 h of read speech per language, same sentences across languages. We take a fixed random sample of 100 test clips per language (seed 42) so every model sees identical audio.

# %%
def load_fleurs(cfg, split, n=None, seed=SEED):
    ds = load_dataset("google/fleurs", cfg, split=split, trust_remote_code=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=SR))
    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))
    return ds

fleurs = {
    "english": load_fleurs("en_us", "test", N_PER_LANG),
    "urdu":    load_fleurs("ur_pk", "test", N_PER_LANG),
}
for lang, ds in fleurs.items():
    durs = [len(x["array"]) / SR for x in ds["audio"]]
    print(f"{lang}: {len(ds)} clips, {sum(durs)/60:.1f} min total, mean {np.mean(durs):.1f}s")
print(fleurs["english"][0]["transcription"])
print(fleurs["urdu"][0]["transcription"])

# %% [markdown]
# ### Text normalisation
# WER is very sensitive to punctuation/casing. Following the paper (Appendix C), English uses Whisper's `EnglishTextNormalizer`; Urdu uses the `BasicTextNormalizer` (lower-casing, removing punctuation/diacritic marks, collapsing whitespace). We additionally map Arabic-script variants (ي→ی, ك→ک, ہ/ۀ variants) so that spelling-variant differences are not counted as errors.

# %%
en_norm = EnglishTextNormalizer({})
basic_norm = BasicTextNormalizer()
URDU_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ە": "ہ", "ۀ": "ہ", "ة": "ہ", "۔": " ", "،": " ", "؟": " "})

def normalize(text, lang):
    text = text or ""
    if lang == "english":
        return en_norm(text)
    text = unicodedata.normalize("NFKC", text).translate(URDU_MAP)
    return basic_norm(text)

def wer_cer(refs, hyps, lang):
    r = [normalize(x, lang) for x in refs]
    h = [normalize(x, lang) for x in hyps]
    keep = [i for i, x in enumerate(r) if x.strip()]
    r = [r[i] for i in keep]; h = [h[i] for i in keep]
    return 100 * jiwer.wer(r, h), 100 * jiwer.cer(r, h)

# %% [markdown]
# ## 2. Transcription helper
# Language and task are forced (`language=…, task="transcribe"`) so we measure recognition, not language ID. Greedy decoding, fp16 on GPU, batched.

# %%
_model_cache = {}
def get_model(size_or_path):
    name = size_or_path if ("/" in size_or_path or Path(size_or_path).exists()) else f"openai/whisper-{size_or_path}"
    if name not in _model_cache:
        for k in list(_model_cache):          # keep at most one model in GPU memory
            del _model_cache[k]
        gc.collect(); torch.cuda.empty_cache() if DEVICE == "cuda" else None
        proc = WhisperProcessor.from_pretrained(name)
        model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=DTYPE, attn_implementation="eager").to(DEVICE).eval()
        _model_cache[name] = (proc, model)
    return _model_cache[name]

@torch.inference_mode()
def transcribe(size_or_path, audios, lang, batch=BATCH, prompt=None):
    proc, model = get_model(size_or_path)
    lang_code = {"english": "en", "urdu": "ur"}[lang]
    prompt_ids = None
    if prompt:
        prompt_ids = proc.get_prompt_ids(prompt, return_tensors="pt").to(DEVICE)
    out = []
    for i in range(0, len(audios), batch):
        chunk = audios[i:i + batch]
        feats = proc.feature_extractor(chunk, sampling_rate=SR, return_tensors="pt").input_features.to(DEVICE, DTYPE)
        kw = dict(language=lang_code, task="transcribe", max_new_tokens=200)
        if prompt_ids is not None:
            # prompt conditioning is applied per sample; run the batch one by one
            for f in feats:
                ids = model.generate(f[None], prompt_ids=prompt_ids, **kw)
                txt = proc.batch_decode(ids, skip_special_tokens=True)[0]
                out.append(txt[len(prompt):].strip() if txt.strip().startswith(prompt.strip()) else txt.strip())
        else:
            ids = model.generate(feats, **kw)
            out.extend(t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True))
    return out

# %% [markdown]
# ### Noise
# White Gaussian noise added at a target SNR: $\sigma_n^2 = P_{signal} / 10^{SNR/10}$. A fixed RNG seed per clip means every model hears the *same* noisy audio.

# %%
def add_noise(x, snr_db, seed):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    p_sig = np.mean(x ** 2) + 1e-12
    noise = rng.normal(0, math.sqrt(p_sig / 10 ** (snr_db / 10)), size=x.shape).astype(np.float32)
    return x + noise

audio = {lang: [np.asarray(a["array"], dtype=np.float32) for a in ds["audio"]] for lang, ds in fleurs.items()}
refs  = {lang: list(ds["transcription"]) for lang, ds in fleurs.items()}
conditions = {"clean": None, **{f"snr{s}": s for s in SNRS_DB}}

# %% [markdown]
# ## 3. Reproduction + robustness: 3 sizes × 2 languages × 4 noise conditions

# %%
rows, all_hyps = [], []
for size in MODELS:
    for lang in ["english", "urdu"]:
        for cond, snr in conditions.items():
            clips = audio[lang] if snr is None else [add_noise(x, snr, SEED + i) for i, x in enumerate(audio[lang])]
            t0 = time.time()
            hyps = transcribe(size, clips, lang)
            dt = time.time() - t0
            w, c = wer_cer(refs[lang], hyps, lang)
            rows.append(dict(model=size, language=lang, condition=cond, snr_db=snr, wer=w, cer=c,
                             seconds=dt, rtf=dt / sum(len(x) / SR for x in clips)))
            all_hyps += [dict(model=size, language=lang, condition=cond, idx=i, ref=r, hyp=h)
                         for i, (r, h) in enumerate(zip(refs[lang], hyps))]
            print(f"{size:5s} {lang:7s} {cond:6s} WER {w:6.1f}  CER {c:6.1f}  ({dt:.0f}s)")
res = pd.DataFrame(rows)
res.to_csv(OUT / "wer_by_model_lang_noise.csv", index=False)
pd.DataFrame(all_hyps).to_csv(OUT / "transcripts_fleurs.csv", index=False)
res.pivot_table(index=["language", "condition"], columns="model", values="wer")[MODELS].round(1)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
params = {"tiny": 39, "base": 74, "small": 244}
for ax, lang in zip(axes, ["english", "urdu"]):
    for cond in conditions:
        d = res[(res.language == lang) & (res.condition == cond)].set_index("model").loc[MODELS]
        ax.plot([params[m] for m in MODELS], d.wer, marker="o", label=cond)
    ax.set_xscale("log"); ax.set_xticks([params[m] for m in MODELS]); ax.set_xticklabels([f"{m}\n{params[m]}M" for m in MODELS])
    ax.set_title(f"FLEURS {lang}"); ax.set_ylabel("WER (%)"); ax.grid(alpha=.3)
axes[0].legend(title="condition")
plt.tight_layout(); plt.savefig(OUT / "figures/wer_vs_model_size.png", dpi=200); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
xs = ["clean"] + [f"snr{s}" for s in SNRS_DB]
for ax, lang in zip(axes, ["english", "urdu"]):
    for m in MODELS:
        d = res[(res.language == lang) & (res.model == m)].set_index("condition").loc[xs]
        ax.plot(["clean", "20 dB", "10 dB", "0 dB"], d.wer, marker="o", label=m)
    ax.set_title(f"FLEURS {lang}: WER vs noise"); ax.set_ylabel("WER (%)"); ax.set_xlabel("SNR"); ax.grid(alpha=.3)
axes[0].legend(title="model")
plt.tight_layout(); plt.savefig(OUT / "figures/wer_vs_noise.png", dpi=200); plt.show()
