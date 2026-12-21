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
# 4. **Additional work** — on our own consented Urdu–English code-switched set, compare Whisper with no prompt, a keyword-list prompt and a Roman-Urdu sentence prompt: WER, target-term accuracy, entity recall, corrected vs introduced errors.
# 5. **Error analysis + Gradio demo** with a view of the model's internals (log-Mel input and decoder cross-attention).
#
# All results (CSV/JSON/PNG) are written to `results/` so they can be committed and used in the report.

# %% [markdown]
# ## 0. Setup

# %%
# Dependencies (same pins as requirements.txt): pip -q install "datasets>=2.19,<4.0" "transformers>=4.44,<4.47" "accelerate>=0.33" jiwer==3.0.4 evaluate soundfile librosa gradio
import importlib, subprocess, sys
def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
_pip("datasets>=2.19,<4.0", "transformers>=4.44,<4.47", "accelerate>=0.33", "jiwer==3.0.4", "soundfile", "librosa", "gradio>=4.40")

# %%
import os, json, time, random, re, math, gc, unicodedata
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # one GPU: Kaggle's T4 x2 makes Trainer use slow DataParallel for a 39M model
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

# Run switches. With False, the section loads our saved results from the GitHub repo instead of recomputing
# (useful for re-running only the code-switched part without spending another 30 GPU-minutes).
RUN_FLEURS = True
RUN_FINETUNE = True
REPO_RAW = "https://raw.githubusercontent.com/Azizkhan22/cs417-whisper-p22/main/results/"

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
    lang_code = {"english": "en", "urdu": "ur", "roman": "en"}[lang]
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
for size in (MODELS if RUN_FLEURS else []):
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
if RUN_FLEURS:
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "wer_by_model_lang_noise.csv", index=False)
    pd.DataFrame(all_hyps).to_csv(OUT / "transcripts_fleurs.csv", index=False)
else:
    res = pd.read_csv(REPO_RAW + "wer_by_model_lang_noise.csv")
    all_hyps = []   # per-utterance transcripts are large and only produced by a full run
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

# %% [markdown]
# ## 4. Fine-tuning Whisper-tiny on FLEURS Urdu
# Short fine-tune (Hugging Face "Fine-Tune Whisper" tutorial recipe, scaled down for a free GPU): FLEURS `ur_pk` train split, language/task tokens fixed to Urdu/transcribe, AdamW lr 1e-5, warm-up 50 steps, fp16, effective batch 16. We evaluate the same 100 Urdu test clips before and after (clean and 10 dB).

# %%
from dataclasses import dataclass
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

FT_STEPS = 600
FT_DIR = Path("/kaggle/working/whisper-tiny-ur" if ON_KAGGLE else "whisper-tiny-ur")
if RUN_FINETUNE:
    ft_proc = WhisperProcessor.from_pretrained("openai/whisper-tiny", language="urdu", task="transcribe")
    ur_train = load_fleurs("ur_pk", "train")
    ur_dev = load_fleurs("ur_pk", "validation", 100)
    print("Urdu train clips:", len(ur_train))

    def prep(batch):
        a = batch["audio"]
        batch["input_features"] = ft_proc.feature_extractor(a["array"], sampling_rate=SR).input_features[0]
        batch["labels"] = ft_proc.tokenizer(batch["transcription"]).input_ids
        return batch
    keep_cols = ["input_features", "labels"]
    ur_train_p = ur_train.map(prep, remove_columns=[c for c in ur_train.column_names if c not in keep_cols])
    ur_dev_p = ur_dev.map(prep, remove_columns=[c for c in ur_dev.column_names if c not in keep_cols])

    @dataclass
    class Collator:
        processor: WhisperProcessor
        decoder_start_token_id: int
        def __call__(self, feats):
            inp = self.processor.feature_extractor.pad([{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
            lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
            labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
            if (labels[:, 0] == self.decoder_start_token_id).all():
                labels = labels[:, 1:]
            inp["labels"] = labels
            return inp

    ft_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
    ft_model.generation_config.language = "urdu"
    ft_model.generation_config.task = "transcribe"
    ft_model.generation_config.forced_decoder_ids = None

    args = Seq2SeqTrainingArguments(
        output_dir=str(FT_DIR), per_device_train_batch_size=16, gradient_accumulation_steps=1,
        learning_rate=1e-5, warmup_steps=50, max_steps=FT_STEPS, fp16=(DEVICE == "cuda"),
        eval_strategy="steps", eval_steps=100, save_strategy="no", logging_steps=25,
        per_device_eval_batch_size=16, predict_with_generate=False, report_to="none",
        dataloader_num_workers=2, seed=SEED)
    trainer = Seq2SeqTrainer(model=ft_model, args=args, train_dataset=ur_train_p, eval_dataset=ur_dev_p,
                             data_collator=Collator(ft_proc, ft_model.config.decoder_start_token_id))
    t0 = time.time(); trainer.train(); ft_minutes = (time.time() - t0) / 60
    trainer.save_model(str(FT_DIR)); ft_proc.save_pretrained(str(FT_DIR))
    log = pd.DataFrame(trainer.state.log_history); log.to_csv(OUT / "finetune_log.csv", index=False)
    print(f"fine-tune took {ft_minutes:.1f} min")
    del trainer, ft_model; gc.collect(); torch.cuda.empty_cache()


# %%
if RUN_FINETUNE:
    ft_rows = []
    for label, mdl in [("whisper-tiny (zero-shot)", "tiny"), ("whisper-tiny (fine-tuned)", str(FT_DIR))]:
        for cond, snr in [("clean", None), ("snr10", 10)]:
            clips = audio["urdu"] if snr is None else [add_noise(x, snr, SEED + i) for i, x in enumerate(audio["urdu"])]
            hyps = transcribe(mdl, clips, "urdu")
            w, c = wer_cer(refs["urdu"], hyps, "urdu")
            ft_rows.append(dict(model=label, condition=cond, wer=w, cer=c))
            if cond == "clean":
                tag = "zeroshot" if mdl == "tiny" else "finetuned"
                pd.DataFrame(dict(ref=refs["urdu"], hyp=hyps)).to_csv(OUT / f"transcripts_urdu_tiny_{tag}.csv", index=False)
            print(label, cond, round(w, 1), round(c, 1))
    ft_res = pd.DataFrame(ft_rows); ft_res.to_csv(OUT / "finetune_wer.csv", index=False)
    json.dump({"steps": FT_STEPS, "train_clips": len(ur_train), "minutes": ft_minutes}, open(OUT / "finetune_meta.json", "w"), indent=1)
else:
    ft_res = pd.read_csv(REPO_RAW + "finetune_wer.csv")
    log = pd.read_csv(REPO_RAW + "finetune_log.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
tr = log.dropna(subset=["loss"]); ev = log.dropna(subset=["eval_loss"])
axes[0].plot(tr.step, tr.loss, label="train"); axes[0].plot(ev.step, ev.eval_loss, marker="o", label="dev")
axes[0].set_xlabel("step"); axes[0].set_ylabel("loss"); axes[0].set_title("Whisper-tiny Urdu fine-tune"); axes[0].legend(); axes[0].grid(alpha=.3)
p = ft_res.pivot(index="condition", columns="model", values="wer").loc[["clean", "snr10"]]
p.plot.bar(ax=axes[1], rot=0); axes[1].set_ylabel("WER (%)"); axes[1].set_title("Urdu WER before vs after"); axes[1].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(OUT / "figures/finetune.png", dpi=200); plt.show()

# %% [markdown]
# ## 5. Additional work — code-switched Urdu–English with a vocabulary prompt
# **Data:** our private, consented test set `Azizkhan22/roman-urdu-cs-testset` (427 read/free-speech clips from 6 speakers, references checked by hand). References are in **Roman Urdu** with English words in normal spelling; `text_tagged` marks the English words in `[brackets]`, and `entities` lists names that must come out exactly (apps, files, people).
#
# **Set-up:** Whisper-small, decoding forced to `language="en"` so the output is in Latin script like the references (with `language="ur"` Whisper writes Urdu script, which cannot be scored against Roman-Urdu text). We compare **no prompt** with two short prompts passed through `prompt_ids` (the `<|startofprev|>` previous-text slot): a **keyword list** (the vocabulary, comma-separated) and a **Roman-Urdu sentence** that contains the same vocabulary. The second matches how Whisper was trained to use this slot (the previous segment of the *same* transcript), so it can also signal the expected script and style.
#
# **No leakage:** the vocabulary is built only from speakers s01–s03 (their entities and bracketed English words); evaluation uses speakers s04–s06. Scripts are shared across speakers, so this mimics an agent that knows its own app/contact names in advance.
#
# **Metrics:** WER/CER (lower-cased, punctuation stripped, as in the dataset card), **target-term accuracy** (vocabulary words occurring in the reference that also appear in the hypothesis), **entity recall** (whole entity string present in the hypothesis), and per-utterance **corrected vs introduced** word errors when the prompt is added.

# %%
CS_DATASET = CS_DATASET or "Azizkhan22/roman-urdu-cs-testset"
CS_MODEL = "small"
MANUAL_TERMS = []          # optional hand-written vocabulary; overrides the automatic one
cs_ok = False
try:
    cs = load_dataset(CS_DATASET, split="test", token=HF_TOKEN)
    cs = cs.cast_column("audio", Audio(sampling_rate=SR))
    cs_ok = True
    print(cs)
    print(pd.Series(cs["category"]).value_counts().to_dict())
except Exception as e:
    print("Code-switched set not available (add the HF_TOKEN secret):", type(e).__name__, str(e)[:200])

# %%
from collections import Counter
STOP = set("the a an of to and in is it for on be as at by or i you we he she they this that with my me your are was do please".split())

def norm_cs(t):
    return basic_norm(t or "")

def build_vocab(rows, k=24):
    cnt = Counter()
    for r in rows:
        for e in (r["entities"] or "").split(";"):
            for w in norm_cs(e).split():
                if len(w) > 2 and w not in STOP: cnt[w] += 2          # entities weigh more
        for span in re.findall(r"\[([^\]]+)\]", r["text_tagged"] or ""):
            for w in norm_cs(span).split():
                if len(w) > 2 and w not in STOP: cnt[w] += 1
    return [w for w, _ in cnt.most_common(k)]

def edit_ops(ref, hyp):
    ref, hyp = norm_cs(ref), norm_cs(hyp)
    if not ref.strip(): return set()
    out = jiwer.process_words(ref, hyp or "<empty>")
    errs = set()
    for ch in out.alignments[0]:
        if ch.type != "equal":
            errs.add((ch.type, ch.ref_start_idx, " ".join(out.references[0][ch.ref_start_idx:ch.ref_end_idx])))
    return errs

def score_cs(refs_, hyps_, ents_, vocab_set):
    r = [norm_cs(x) for x in refs_]; h = [norm_cs(x) or "<empty>" for x in hyps_]
    keep = [i for i, x in enumerate(r) if x.strip()]
    wer = 100 * jiwer.wer([r[i] for i in keep], [h[i] for i in keep]); cer = 100 * jiwer.cer([r[i] for i in keep], [h[i] for i in keep])
    occ = hit = 0
    for rr, hh in zip(r, h):
        hs = set(hh.split())
        for w in rr.split():
            if w in vocab_set: occ += 1; hit += w in hs
    e_tot = e_hit = 0
    for e, hh in zip(ents_, h):
        for ent in [norm_cs(x) for x in (e or "").split(";") if x.strip()]:
            e_tot += 1; e_hit += f" {ent} " in f" {hh} "
    return dict(wer=wer, cer=cer, term_acc=100 * hit / max(occ, 1), term_occurrences=occ,
                entity_recall=100 * e_hit / max(e_tot, 1), entities=e_tot)

if cs_ok:
    speakers = sorted(set(cs["speaker"]))
    build_spk, eval_spk = speakers[:len(speakers) // 2], speakers[len(speakers) // 2:]
    build_rows = [r for r in cs.remove_columns("audio") if r["speaker"] in build_spk]
    eval_idx = [i for i, s_ in enumerate(cs["speaker"]) if s_ in eval_spk]
    vocab = MANUAL_TERMS or build_vocab(build_rows)
    _proc, _ = get_model(CS_MODEL)
    # (a) keyword list; (b) the same words inside Roman-Urdu carrier sentences (a fixed template, filled in order)
    list_prompt = ", ".join(vocab)
    tmpl = ["Yaar aaj {} aur {} check karna hai.", "Phir {} mein {} open kar do.", "Mujhe {} aur {} ki zaroorat hai.",
            "Kal {} pe {} wala kaam karna hai.", "Zara {} aur {} bhi dekh lena."]
    parts, k = [], 0
    while k + 1 < len(vocab):
        parts.append(tmpl[len(parts) % len(tmpl)].format(vocab[k], vocab[k + 1])); k += 2
    while len(_proc.get_prompt_ids(" ".join(parts))) > 200:   # Whisper allows at most 224 prompt tokens
        parts.pop()
    sentence_prompt = " ".join(parts)
    prompts = {"no prompt": None, "keyword list": list_prompt, "Roman-Urdu sentence": sentence_prompt}
    print(f"build speakers {build_spk}, eval speakers {eval_spk}, eval clips {len(eval_idx)}")
    for name, pr in prompts.items():
        if pr: print(f"{name}: {len(_proc.get_prompt_ids(pr))} tokens\n  {pr}")
    vocab_set = set(vocab)
    ev = cs.select(eval_idx)
    ev_audio = [np.asarray(a["array"], dtype=np.float32) for a in ev["audio"]]
    ev_ref, ev_ent, ev_cat = list(ev["text"]), list(ev["entities"]), list(ev["category"])

    cs_rows, cs_change, cs_detail = [], [], []
    for cond, snr in [("clean", None), ("snr10", 10)]:
        clips = ev_audio if snr is None else [add_noise(x, snr, SEED + i) for i, x in enumerate(ev_audio)]
        hyps = {name: transcribe(CS_MODEL, clips, "roman", prompt=pr) for name, pr in prompts.items()}
        for name, h in hyps.items():
            cs_rows.append(dict(condition=cond, setting=name, **score_cs(ev_ref, h, ev_ent, vocab_set)))
        for name in ["keyword list", "Roman-Urdu sentence"]:
            corrected = introduced = 0
            for r, a_, b_ in zip(ev_ref, hyps["no prompt"], hyps[name]):
                e0, e1 = edit_ops(r, a_), edit_ops(r, b_)
                corrected += len(e0 - e1); introduced += len(e1 - e0)
            cs_change.append(dict(condition=cond, setting=name, corrected_errors=corrected, introduced_errors=introduced))
        for i, r in enumerate(ev_ref):
            cs_detail.append(dict(condition=cond, category=ev_cat[i], ref=r, **{n: hyps[n][i] for n in prompts}))
    cs_res = pd.DataFrame(cs_rows); cs_res.to_csv(OUT / "codeswitch_prompt.csv", index=False)
    pd.DataFrame(cs_change).to_csv(OUT / "codeswitch_error_changes.csv", index=False)
    cs_det = pd.DataFrame(cs_detail); cs_det.to_csv(OUT / "codeswitch_examples.csv", index=False)
    # per-category WER (clean)
    cat_rows = []
    for cat, g in cs_det[cs_det.condition == "clean"].groupby("category"):
        for name in prompts:
            r_ = [norm_cs(x) for x in g.ref]; h_ = [norm_cs(x) or "<empty>" for x in g[name]]
            cat_rows.append(dict(category=cat, setting=name, n=len(g), wer=100 * jiwer.wer(r_, h_)))
    cs_cat = pd.DataFrame(cat_rows); cs_cat.to_csv(OUT / "codeswitch_by_category.csv", index=False)
    json.dump({"dataset": CS_DATASET, "dataset_size": len(cs), "eval_utts": len(eval_idx), "build_speakers": build_spk,
               "eval_speakers": eval_spk, "terms": vocab, "list_prompt": list_prompt, "sentence_prompt": sentence_prompt,
               "prompt_tokens": {n: len(_proc.get_prompt_ids(p_)) for n, p_ in prompts.items() if p_}, "model": CS_MODEL},
              open(OUT / "codeswitch_meta.json", "w"), ensure_ascii=False, indent=1)
    display(cs_res.round(1)); display(pd.DataFrame(cs_change))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    cs_res.pivot(index="condition", columns="setting", values="wer").plot.bar(ax=axes[0], rot=0)
    axes[0].set_ylabel("WER (%)"); axes[0].set_title(f"Code-switched set: WER (whisper-{CS_MODEL})")
    cs_res.pivot(index="condition", columns="setting", values="term_acc").plot.bar(ax=axes[1], rot=0)
    axes[1].set_ylabel("%"); axes[1].set_title("Target-term accuracy")
    cs_cat.pivot(index="category", columns="setting", values="wer").plot.bar(ax=axes[2], rot=0)
    axes[2].set_ylabel("WER (%)"); axes[2].set_title("WER by category (clean)")
    for a_ in axes: a_.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(OUT / "figures/codeswitch_prompt.png", dpi=200); plt.show()

# %%
if cs_ok:
    d = cs_det[cs_det.condition == "clean"].copy()
    def utt_wer(r, h):
        r = norm_cs(r); return 100 * jiwer.wer(r, norm_cs(h) or "<empty>") if r.strip() else 0
    for n in prompts: d[n + " wer"] = [utt_wer(r, h) for r, h in zip(d.ref, d[n])]
    d["gain"] = d["no prompt wer"] - d["Roman-Urdu sentence wer"]
    print("=== largest improvements from the sentence prompt ===")
    for _, r in d.sort_values("gain", ascending=False).head(3).iterrows():
        print(f"[{r.category}] REF : {r.ref}\n     NONE: {r['no prompt']}\n     LIST: {r['keyword list']}\n     SENT: {r['Roman-Urdu sentence']}\n")
    print("=== largest regressions from the sentence prompt ===")
    for _, r in d.sort_values("gain").head(3).iterrows():
        print(f"[{r.category}] REF : {r.ref}\n     NONE: {r['no prompt']}\n     LIST: {r['keyword list']}\n     SENT: {r['Roman-Urdu sentence']}\n")
    d.sort_values("gain", ascending=False).head(10).to_csv(OUT / "codeswitch_best_examples.csv", index=False)
    d.sort_values("gain").head(10).to_csv(OUT / "codeswitch_worst_examples.csv", index=False)

# %% [markdown]
# ## 6. Error analysis (FLEURS)
# Which error types dominate? We break WER into substitutions / deletions / insertions per model and language (clean), and list the worst Urdu utterances for whisper-small — useful for spotting hallucination/repetition loops (a failure mode listed in the paper's limitations).

# %%
if RUN_FLEURS:
    th = pd.DataFrame(all_hyps)
    ea = []
    for (m, lang), g in th[th.condition == "clean"].groupby(["model", "language"]):
        r = [normalize(x, lang) for x in g.ref]; h = [normalize(x, lang) for x in g.hyp]
        o = jiwer.process_words(r, h); n = sum(len(x.split()) for x in r)
        ea.append(dict(model=m, language=lang, sub=100 * o.substitutions / n, dele=100 * o.deletions / n, ins=100 * o.insertions / n))
    ea = pd.DataFrame(ea); ea.to_csv(OUT / "error_types.csv", index=False)
    ax = ea.set_index(["language", "model"]).loc[[(l, m) for l in ["english", "urdu"] for m in MODELS]].plot.bar(stacked=True, figsize=(9, 3.8), rot=30)
    ax.set_ylabel("% of reference words"); ax.set_title("Error types (clean)"); plt.tight_layout()
    plt.savefig(OUT / "figures/error_types.png", dpi=200); plt.show()

    def rep_ratio(t):
        w = t.split(); return 0 if len(w) < 4 else 1 - len(set(w)) / len(w)
    s = th[(th.model == "small") & (th.language == "urdu") & (th.condition == "clean")].copy()
    s["utt_wer"] = [100 * jiwer.wer(normalize(r, "urdu") or "x", normalize(h, "urdu") or "<empty>") for r, h in zip(s.ref, s.hyp)]
    s["repetition"] = s.hyp.map(rep_ratio)
    s.sort_values("utt_wer", ascending=False).head(5)[["ref", "hyp", "utt_wer", "repetition"]].to_csv(OUT / "worst_urdu_small.csv", index=False)
    s.sort_values("utt_wer", ascending=False).head(5)[["ref", "hyp", "utt_wer", "repetition"]]
else:
    print(pd.read_csv(REPO_RAW + "error_types.csv"))

# %% [markdown]
# ## 7. Inside the model — log-Mel input and decoder cross-attention
# Whisper is an encoder–decoder Transformer over 80-channel log-Mel spectrograms (30 s windows, 2 conv layers → 1500 encoder frames). Averaging the decoder's cross-attention over the last layers shows which audio frames each output token "looks at"; a roughly monotonic diagonal means the alignment is healthy.

# %%
@torch.inference_mode()
def internals_figure(wave, size="small", lang="english", path=None):
    proc, model = get_model(size)
    feats = proc.feature_extractor(wave, sampling_rate=SR, return_tensors="pt").input_features.to(DEVICE, DTYPE)
    gen = model.generate(feats, language={"english": "en", "urdu": "ur"}[lang], task="transcribe",
                         max_new_tokens=120, return_dict_in_generate=True)
    toks = gen.sequences[0]
    out = model(input_features=feats, decoder_input_ids=toks[None], output_attentions=True)
    att = torch.stack(out.cross_attentions[-2:])[:, 0].mean(dim=(0, 1)).float().cpu().numpy()  # (dec_len, 1500)
    n_frames = min(1500, int(len(wave) / SR * 50) + 5)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw=dict(height_ratios=[1, 1.4]))
    axes[0].imshow(feats[0, :, :n_frames * 2].float().cpu().numpy(), aspect="auto", origin="lower", cmap="magma")
    axes[0].set_title("log-Mel input (80 channels)"); axes[0].set_ylabel("Mel bin")
    axes[1].imshow(att[:, :n_frames], aspect="auto", cmap="viridis")
    axes[1].set_title("decoder cross-attention (last 2 layers, mean over heads)")
    axes[1].set_xlabel("encoder frame (20 ms)"); axes[1].set_ylabel("output token")
    plt.tight_layout()
    if path: plt.savefig(path, dpi=200)
    text = proc.decode(toks, skip_special_tokens=True)
    return fig, text

fig, txt = internals_figure(audio["english"][0], "small", "english", OUT / "figures/internals_english.png"); plt.show(); print(txt)

# %% [markdown]
# ## 8. Results summary (saved for the report)

# %%
summary = {
    "fleurs_clean_wer": res[res.condition == "clean"].pivot(index="model", columns="language", values="wer").round(2).to_dict(),
    "fleurs_noise_wer": res.pivot_table(index=["language", "model"], columns="condition", values="wer").round(2).reset_index().to_dict(orient="records"),
    "finetune": ft_res.round(2).to_dict(orient="records"),
    "codeswitch": cs_res.round(2).to_dict(orient="records") if cs_ok else None,
    "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False)[:3000])

# %% [markdown]
# ## 9. Gradio demo
# Input panel (microphone or upload), model and language choice, optional vocabulary prompt → transcript + the internals view. Set `LAUNCH_DEMO = True` to run it (it blocks the notebook while running, so it is off for "Run all").

# %%
LAUNCH_DEMO = False
import gradio as gr
def demo_fn(audio_in, size, lang, prompt):
    if audio_in is None: return "", None
    sr, wav = audio_in
    wav = wav.astype(np.float32); wav = wav.mean(1) if wav.ndim > 1 else wav
    if np.abs(wav).max() > 1: wav = wav / 32768.0
    if sr != SR:
        import librosa; wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    mdl = str(FT_DIR) if size == "tiny (Urdu fine-tuned)" else size
    text = transcribe(mdl, [wav], lang, prompt=prompt or None)[0]
    fig, _ = internals_figure(wav, mdl, lang)
    return text, fig
demo = gr.Interface(demo_fn,
    [gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speech"),
     gr.Dropdown(["tiny", "base", "small", "tiny (Urdu fine-tuned)"], value="small", label="Model"),
     gr.Radio(["english", "urdu"], value="urdu", label="Language"),
     gr.Textbox(label="Vocabulary prompt (optional)", placeholder="meeting, deadline, server")],
    [gr.Textbox(label="Transcript"), gr.Plot(label="Model internals")],
    title="Whisper — CS417 Group 14 (P22)")
if LAUNCH_DEMO:
    demo.launch(share=True, debug=True)
