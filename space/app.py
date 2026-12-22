"""CS417 Group 14 (P22 Whisper): live demo.
Input panel -> transcript without / with a prompt -> view inside the model."""
import time

import spaces  # must be imported before torch on ZeroGPU
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SR = 16_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
SIZES = ["tiny", "base", "small"]
# eager attention, because we need the cross-attention weights for the internals view
PROC = {s: WhisperProcessor.from_pretrained(f"openai/whisper-{s}") for s in SIZES}


def load_models(device, dtype):
    return {s: WhisperForConditionalGeneration.from_pretrained(
                f"openai/whisper-{s}", dtype=dtype, attn_implementation="eager").to(device).eval()
            for s in SIZES}


MODEL = load_models(DEVICE, DTYPE)
# second copy on the CPU, used when the visitor's free GPU quota has run out
CPU_MODEL = load_models("cpu", torch.float32) if DEVICE == "cuda" else MODEL

LANGS = {"English": "en", "Urdu (Urdu script)": "ur", "Mixed Urdu-English (Roman script)": "en"}
NOISE = {"None": None, "20 dB (mild)": 20, "10 dB (moderate)": 10, "0 dB (severe)": 0}
SENTENCES = ("Yaar aaj file aur meeting check karna hai. Phir folder mein whatsapp open kar do. "
             "Mujhe code aur open ki zaroorat hai. Kal report pe terminal wala kaam karna hai. "
             "Zara check aur laptop bhi dekh lena.")
KEYWORDS = "file, meeting, folder, whatsapp, code, open, report, terminal, check, laptop"


def load(audio, snr_db):
    sr, wav = audio
    wav = np.asarray(wav)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
    wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    wav = wav[: 30 * SR]  # Whisper reads one 30 s window
    if snr_db is not None:  # white noise at the chosen SNR, as in our experiments
        power = np.mean(wav ** 2) + 1e-12
        noise = np.random.default_rng(42).normal(0, np.sqrt(power / 10 ** (snr_db / 10)), wav.shape)
        wav = wav + noise.astype(np.float32)
    return wav


def decode(proc, model, feats, lang, prompt):
    kw = {}
    if prompt:
        kw["prompt_ids"] = proc.get_prompt_ids(prompt, return_tensors="pt")[-200:].to(feats.device)
    ids = model.generate(feats, language=lang, task="transcribe", max_new_tokens=200, **kw)
    text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    if prompt and text.startswith(prompt.strip()):
        text = text[len(prompt.strip()):].strip()
    return text


@torch.inference_mode()
def run_model(models, device, dtype, wav, size, lang, prompt):
    proc, model = PROC[size], models[size]
    feats = proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
    plain = decode(proc, model, feats, lang, None)
    prompted = decode(proc, model, feats, lang, prompt) if prompt else None
    shown = prompted if prompt else plain
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
    body = tok(" " + shown, add_special_tokens=False).input_ids[:200] if shown else []
    att = None
    if body:
        out = model(input_features=feats, decoder_input_ids=torch.tensor([prefix + body], device=device),
                    output_attentions=True)
        # last two decoder layers, mean over layers and heads; row i predicts token i+1
        att = torch.stack(out.cross_attentions[-2:])[:, 0].float().mean(dim=(0, 1))
        att = att[len(prefix) - 1: len(prefix) - 1 + len(body)].cpu().numpy()
    return plain, prompted, feats[0].float().cpu().numpy(), att, [tok.decode([t]) for t in body]


@spaces.GPU(duration=20)
def run_gpu(wav, size, lang, prompt):
    return run_model(MODEL, DEVICE, DTYPE, wav, size, lang, prompt)


def run(wav, size, lang, prompt):
    """GPU first; if ZeroGPU refuses (quota used up or no GPU free), use the CPU copy."""
    t0 = time.time()
    try:
        res, where = run_gpu(wav, size, lang, prompt), "GPU" if DEVICE == "cuda" else "CPU"
    except Exception as e:
        print("GPU run failed, using CPU:", type(e).__name__, e)
        t0 = time.time()
        res, where = run_model(CPU_MODEL, "cpu", torch.float32, wav, size, lang, prompt), "CPU (free GPU quota used up or busy)"
    return res, f"Ran on {where} in {time.time() - t0:.1f} s"


def internals(wav, mel, att, tokens):
    secs = max(len(wav) / SR, 0.5)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [1, 1.5]})
    ax[0].imshow(mel[:, : int(secs * 100)], aspect="auto", origin="lower", cmap="magma", extent=[0, secs, 0, 80])
    ax[0].set(title="What the model hears: log-Mel spectrogram", ylabel="Mel channel")
    if att is not None:
        a = att[:, : max(int(secs * 50), 1)]
        a = a / (a.max(axis=1, keepdims=True) + 1e-9)
        ax[1].imshow(a, aspect="auto", cmap="viridis", extent=[0, secs, len(tokens), 0])
        # the default plot font has no Urdu joining, so label tokens only when they are Latin
        if len(tokens) <= 30 and all(t.isascii() for t in tokens):
            ax[1].set_yticks(np.arange(len(tokens)) + 0.5, tokens, fontsize=8)
    ax[1].set(title="Where it looks: cross-attention, one row per output token (last 2 layers, all heads)",
              xlabel="Time in the audio (seconds)", ylabel="Output token, first at the top")
    fig.tight_layout()
    return fig


def demo_fn(audio, size, language, noise, prompt):
    if audio is None:
        raise gr.Error("Record or upload some speech first.")
    wav = load(audio, NOISE[noise])
    if len(wav) < SR // 5:
        raise gr.Error("That recording is too short. Please try again.")
    (plain, prompted, mel, att, tokens), status = run(wav, size, LANGS[language], (prompt or "").strip())
    plt.close("all")
    return (plain or "(nothing recognised)",
            prompted if prompted is not None else "(no prompt given)",
            internals(wav, mel, att, tokens),
            status)


with gr.Blocks(title="Whisper demo, CS417 Group 14") as demo:
    gr.Markdown("# Whisper on English, Urdu and mixed speech\n"
                "CS417 Group 14, project P22: Aziz Ullah and Bismillah. Paper: Radford et al., ICML 2023. "
                "[Code and report](https://github.com/Azizkhan22/cs417-whisper-p22)")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speech (up to 30 seconds)")
            language = gr.Radio(list(LANGS), value="Mixed Urdu-English (Roman script)", label="Language")
            size = gr.Radio(SIZES, value="small", label="Whisper size")
            noise = gr.Radio(list(NOISE), value="None", label="Add white noise (SNR)")
            prompt = gr.Textbox(SENTENCES, lines=4, label="Prompt (optional)",
                                info="Best for mixed speech. Clear it when testing English or Urdu script.")
            with gr.Row():
                b1 = gr.Button("Roman-Urdu sentences", size="sm")
                b2 = gr.Button("Keyword list", size="sm")
                b3 = gr.Button("Clear prompt", size="sm")
            go = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            out_plain = gr.Textbox(label="Transcript without prompt", lines=3)
            out_prompt = gr.Textbox(label="Transcript with prompt", lines=3)
            plot = gr.Plot(label="Inside the model")
            status = gr.Markdown()
    b1.click(lambda: SENTENCES, None, prompt)
    b2.click(lambda: KEYWORDS, None, prompt)
    b3.click(lambda: "", None, prompt)
    go.click(demo_fn, [audio, size, language, noise, prompt], [out_plain, out_prompt, plot, status], api_name="transcribe")

if __name__ == "__main__":
    demo.launch()
