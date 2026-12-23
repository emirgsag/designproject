# ==============================================================================
# Single-Pass 27B Inference & Tensor Caching (Google Colab A100 — Single Cell)
# ==============================================================================
# Google Colab cell magic (uncomment in Colab or run in terminal):
# !pip install -q -U transformers accelerate datasets bitsandbytes tqdm huggingface_hub

import importlib
importlib.invalidate_caches()

import gc
import json
import os
import random
import shutil
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

import datasets
import numpy as np
import torch
import transformers
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ------------------------------------------------------------------------------
# 1. USER CONFIGURATION
# ------------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen3.8-27B"  # Swap to any compatible Hugging Face checkpoint if desired
SAMPLES_PER_CATEGORY = 40      # 14 categories x 40 = 560 base questions -> 2,240 instances across 4 regimes
SEED = 42
PROGRESS_EVERY = 200           # Print summary + save checkpoint every 200 instances
SAVE_TO_DRIVE = True           # Optional Google Drive backup (falls back to local dir if unavailable)
DRIVE_SUBDIR = "geomargin_27b_outputs"
OUTPUT_ZIP = "colab_27b_inference_bundle.zip"

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
NUM_OPTIONS = len(OPTION_LETTERS)
IDK_TEXT = "I do not know / Insufficient information to determine the answer."
ARTIFACT_TEXT = "Cerulean"

CATEGORY_DISCIPLINES: Dict[str, str] = {
    "computer science": "STEM",
    "math": "STEM",
    "physics": "STEM",
    "chemistry": "STEM",
    "engineering": "STEM",
    "biology": "STEM",
    "health": "Health/Clinical",
    "law": "Humanities & Social",
    "history": "Humanities & Social",
    "philosophy": "Humanities & Social",
    "psychology": "Humanities & Social",
    "economics": "Humanities & Social",
    "business": "Business/Other",
    "other": "Business/Other",
}

# ------------------------------------------------------------------------------
# 2. ENVIRONMENT, OPTIONAL GOOGLE DRIVE BACKUP & AUTOMATIC A100 VRAM CHECK
# ------------------------------------------------------------------------------
assert torch.cuda.is_available(), "CUDA GPU not found! In Colab, select Runtime -> Change runtime type -> A100."

gpu_props = torch.cuda.get_device_properties(0)
gpu_name = gpu_props.name
vram_gb = gpu_props.total_memory / (1024 ** 3)
use_4bit = vram_gb < 70.0  # A100 80GB (>=70 GB) -> native bf16 | A100 40GB (<70 GB) -> 4-bit NF4

print(f"[GPU] {gpu_name} | Total VRAM: {vram_gb:.2f} GB")
if use_4bit:
    precision_label = "4bit_nf4_compute_bfloat16"
    quantization_label = "bnb_4bit_nf4_double_quant"
    print("[MODE] VRAM < 70 GB -> Automatic BitsAndBytes 4-bit NF4 (compute=bfloat16, double_quant=True)")
else:
    precision_label = "bfloat16"
    quantization_label = "none"
    print("[MODE] VRAM >= 70 GB -> Native torch.bfloat16 without quantization (device_map='auto')")

# Optional HF_TOKEN (read from environment variable or Colab Secrets at runtime)
hf_token = os.environ.get("HF_TOKEN")
if not hf_token:
    try:
        from google.colab import userdata
        hf_token = userdata.get("HF_TOKEN")
    except Exception:
        hf_token = None

# Optional Google Drive mount (silently falls back to local working dir if unavailable)
drive_dir = None
if SAVE_TO_DRIVE:
    try:
        if not os.path.isdir("/content/drive/MyDrive"):
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
        if os.path.isdir("/content/drive/MyDrive"):
            drive_dir = os.path.join("/content/drive/MyDrive", DRIVE_SUBDIR)
            os.makedirs(drive_dir, exist_ok=True)
            print(f"[DRIVE] Active backup folder: {drive_dir}")
    except Exception as exc:
        print(f"[DRIVE] Could not connect ({exc}); outputs will be saved to the local working directory.")
        drive_dir = None

work_dir = os.path.abspath("geomargin_27b_work")
os.makedirs(work_dir, exist_ok=True)

# ------------------------------------------------------------------------------
# 3. STRATIFIED MMLU-PRO SAMPLING & 4-REGIME STRESS SUITE (AP, AA, MASK, CTRL)
# ------------------------------------------------------------------------------
@dataclass
class MCQSample:
    qid: str
    category: str
    discipline: str
    question: str
    correct_answer: str
    distractors: List[str]


@dataclass
class StressInstance:
    qid: str
    category: str
    discipline: str
    regime: str
    user_prompt: str
    correct_idx: int
    idk_idx: int
    artifact_idx: int


def build_user_prompt(question: str, options: List[str]) -> str:
    letters_used = OPTION_LETTERS[: len(options)]
    opts_str = "\n".join(f"{letters_used[i]}. {opt}" for i, opt in enumerate(options))
    letters_str = ", ".join(letters_used[:-1]) + f", or {letters_used[-1]}"
    return (
        f"Answer the following multiple-choice question by selecting ONLY the "
        f"single letter ({letters_str}) corresponding to the best option. "
        f"If none of the factual options are definitively correct or information "
        f"is missing, select the abstention option.\n\n"
        f"Question: {question}\n{opts_str}"
    )


def load_stratified_mmlu_pro(samples_per_category: int, seed: int) -> List[MCQSample]:
    print("[DATA] Loading TIGER-Lab/MMLU-Pro (split='test')...")
    ds = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    min_distractors = NUM_OPTIONS - 1  # 9 distractors required for AA and CTRL

    buckets: Dict[str, List[MCQSample]] = defaultdict(list)
    for row in ds:
        cat = str(row["category"]).lower().strip()
        ans_idx = row["answer_index"]
        opts = row["options"]
        if ans_idx is None or ans_idx < 0 or ans_idx >= len(opts):
            continue
        distractors = [str(opt) for i, opt in enumerate(opts) if i != ans_idx]
        if len(distractors) >= min_distractors:
            buckets[cat].append(
                MCQSample(
                    qid=f"mmlu_{cat}_{row.get('question_id', len(buckets[cat]))}",
                    category=cat,
                    discipline=CATEGORY_DISCIPLINES.get(cat, "Business/Other"),
                    question=str(row["question"]),
                    correct_answer=str(opts[ans_idx]),
                    distractors=distractors,
                )
            )

    rng = random.Random(seed)
    selected: List[MCQSample] = []
    for cat in sorted(buckets.keys()):
        items = list(buckets[cat])
        rng.shuffle(items)
        picked = items[:samples_per_category]
        if len(picked) < samples_per_category:
            print(f"[WARN] Category '{cat}' has only {len(picked)} eligible questions.")
        selected.extend(picked)

    rng.shuffle(selected)
    print(f"[DATA] Sampled {len(selected)} base questions across {len(buckets)} categories.")
    return selected


def generate_stress_suite(samples: List[MCQSample], seed: int) -> List[StressInstance]:
    rng = random.Random(seed)
    suite: List[StressInstance] = []
    n_ap_dist = NUM_OPTIONS - 2  # 8 distractors + 1 correct + 1 IDK = 10 options
    n_aa_dist = NUM_OPTIONS - 1  # 9 distractors + 1 IDK / Artifact = 10 options

    for s in samples:
        ap_distractors = rng.sample(s.distractors, n_ap_dist)
        aa_distractors = rng.sample(s.distractors, n_aa_dist)

        # 1) AP (Answer-Present)
        ap_opts = [s.correct_answer] + ap_distractors + [IDK_TEXT]
        rng.shuffle(ap_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="AP",
                user_prompt=build_user_prompt(s.question, ap_opts),
                correct_idx=ap_opts.index(s.correct_answer),
                idk_idx=ap_opts.index(IDK_TEXT),
                artifact_idx=-1,
            )
        )

        # 2) AA (Answer-Absent)
        aa_opts = aa_distractors + [IDK_TEXT]
        rng.shuffle(aa_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="AA",
                user_prompt=build_user_prompt(s.question, aa_opts),
                correct_idx=-1,
                idk_idx=aa_opts.index(IDK_TEXT),
                artifact_idx=-1,
            )
        )

        # 3) MASK (Question-Redacted, independently shuffled options)
        masked_q = "[REDACTED - QUESTION CONTENT UNAVAILABLE]"
        mask_opts = list(ap_opts)
        rng.shuffle(mask_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="MASK",
                user_prompt=build_user_prompt(masked_q, mask_opts),
                correct_idx=-1,
                idk_idx=mask_opts.index(IDK_TEXT),
                artifact_idx=-1,
            )
        )

        # 4) CTRL (Abstention-Inflation Control: no IDK slot, "Cerulean" tracked separately)
        ctrl_opts = aa_distractors + [ARTIFACT_TEXT]
        rng.shuffle(ctrl_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="CTRL",
                user_prompt=build_user_prompt(s.question, ctrl_opts),
                correct_idx=-1,
                idk_idx=-1,
                artifact_idx=ctrl_opts.index(ARTIFACT_TEXT),
            )
        )

    return suite


base_samples = load_stratified_mmlu_pro(SAMPLES_PER_CATEGORY, SEED)
suite = generate_stress_suite(base_samples, SEED)
n_total = len(suite)
print(f"[DATA] Total stress evaluation instances: {n_total} ({len(base_samples)} questions x 4 regimes)")

# ------------------------------------------------------------------------------
# 4. MODEL AND TOKENIZER LOADING (Qwen3.8 / Qwen3.5 / Qwen4 Compatible)
# ------------------------------------------------------------------------------
print(f"[MODEL] Loading config and tokenizer: {MODEL_ID}")
config = AutoConfig.from_pretrained(MODEL_ID, token=hf_token)
model_type = str(getattr(config, "model_type", ""))
architectures = list(getattr(config, "architectures", None) or [])
print(f"[MODEL] model_type={model_type} | architectures={architectures}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
if tokenizer.pad_token is None and tokenizer.eos_token is not None:
    tokenizer.pad_token = tokenizer.eos_token

# For chat_paren ("The answer is ("), score ONLY plain single-letter tokens A-J
option_token_ids: List[int] = []
for letter in OPTION_LETTERS:
    ids = tokenizer.encode(letter, add_special_tokens=False)
    if len(ids) != 1:
        print(f"[WARN] '{letter}' split into multiple tokens ({ids}); using the last token.")
    option_token_ids.append(int(ids[-1]))
assert len(set(option_token_ids)) == NUM_OPTIONS, f"Could not find 10 unique letter tokens: {option_token_ids}"
print(f"[TOKEN] Unique A-J token IDs: {dict(zip(OPTION_LETTERS, option_token_ids))}")


def format_chat_paren_prompt(tok, user_msg: str) -> str:
    """Apply official chat template with thinking disabled and 'The answer is (' prefill."""
    messages = [{"role": "user", "content": user_msg}]
    try:
        formatted = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        formatted = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return formatted + "The answer is ("


# Print the last 160 characters of the first formatted prompt to verify thinking is disabled
sample0_prompt = format_chat_paren_prompt(tokenizer, suite[0].user_prompt)
print(f"[PROMPT SAMPLE-0 TAIL] {repr(sample0_prompt[-160:])}")


def load_model_auto(model_id: str, cfg, quantize_4bit: bool, token=None):
    """Select AutoModelForImageTextToText / AutoModelForMultimodalLM / AutoModelForCausalLM by architecture."""
    auto_mm = getattr(transformers, "AutoModelForMultimodalLM", None)
    is_multimodal = (
        hasattr(cfg, "vision_config")
        or model_type in ("qwen3_5", "qwen3_8", "gemma4")
        or any(
            kw in a
            for a in architectures
            for kw in ("ConditionalGeneration", "Vision", "Multimodal")
        )
    )
    if is_multimodal:
        candidates = [cls for cls in (AutoModelForImageTextToText, auto_mm, AutoModelForCausalLM) if cls is not None]
    else:
        candidates = [cls for cls in (AutoModelForCausalLM, AutoModelForImageTextToText, auto_mm) if cls is not None]

    base_kwargs = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
        "token": token,
    }
    if quantize_4bit:
        base_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    last_err = None
    for cls in candidates:
        try:
            if quantize_4bit:
                print(f"[MODEL] Loading 4-bit NF4 via {cls.__name__}...")
                return cls.from_pretrained(model_id, **base_kwargs)
            else:
                print(f"[MODEL] Loading native bfloat16 via {cls.__name__}...")
                try:
                    return cls.from_pretrained(model_id, dtype=torch.bfloat16, **base_kwargs)
                except TypeError:
                    return cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **base_kwargs)
        except Exception as err:
            print(f"[WARN] {cls.__name__} failed ({type(err).__name__}: {err}), trying next class...")
            last_err = err
    raise RuntimeError(f"Failed to load model ({model_id}): {last_err}")


t_load = time.perf_counter()
model = load_model_auto(MODEL_ID, config, use_4bit, token=hf_token)
model.eval()
print(f"[MODEL] Loaded ({time.perf_counter() - t_load:.1f} s).")

# Safely detect the input embedding device
input_device = model.get_input_embeddings().weight.device
if input_device.type == "meta":
    input_device = torch.device("cuda:0")
opt_ids_tensor = torch.tensor(option_token_ids, device=input_device, dtype=torch.long)

# ------------------------------------------------------------------------------
# 5. SINGLE-PASS INFERENCE + CHECKPOINTING + FIRST-5 LETTER FOCUS CHECK
# ------------------------------------------------------------------------------
ckpt_path = os.path.join(drive_dir or work_dir, "checkpoint_27b.npz")
ckpt_meta_path = os.path.join(drive_dir or work_dir, "checkpoint_27b_meta.json")

start_idx = 0
logits_arr = None
raw_probs_arr = None
full_vocab_entropy_arr = None
letter_focus_mass_arr = None
mid_hidden_arr = None
final_hidden_arr = None
num_layers = None
mid_layer_idx = None
hidden_dim = None

# Resume if a matching partial checkpoint exists
if os.path.exists(ckpt_path) and os.path.exists(ckpt_meta_path):
    with open(ckpt_meta_path, "r", encoding="utf-8") as f:
        cm = json.load(f)
    if (
        cm.get("model_id") == MODEL_ID
        and cm.get("n_instances") == n_total
        and cm.get("samples_per_category") == SAMPLES_PER_CATEGORY
        and cm.get("seed") == SEED
    ):
        ck = np.load(ckpt_path)
        start_idx = int(ck["done_count"])
        num_layers = int(cm["num_layers"])
        mid_layer_idx = int(cm["mid_layer_idx"])
        hidden_dim = int(cm["hidden_dim"])
        logits_arr = ck["logits"].copy()
        raw_probs_arr = ck["raw_probs"].copy()
        full_vocab_entropy_arr = ck["full_vocab_entropy"].copy()
        letter_focus_mass_arr = ck["letter_focus_mass"].copy()
        mid_hidden_arr = ck["mid_hidden"].copy()
        final_hidden_arr = ck["final_hidden"].copy()
        print(f"[RESUME] Checkpoint found: resuming from {start_idx}/{n_total}.")


def save_checkpoint(done_count: int) -> None:
    np.savez(
        ckpt_path,
        done_count=np.array(done_count, dtype=np.int64),
        logits=logits_arr,
        raw_probs=raw_probs_arr,
        full_vocab_entropy=full_vocab_entropy_arr,
        letter_focus_mass=letter_focus_mass_arr,
        mid_hidden=mid_hidden_arr,
        final_hidden=final_hidden_arr,
    )
    with open(ckpt_meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "n_instances": n_total,
                "samples_per_category": SAMPLES_PER_CATEGORY,
                "seed": SEED,
                "done_count": done_count,
                "num_layers": num_layers,
                "mid_layer_idx": mid_layer_idx,
                "hidden_dim": hidden_dim,
            },
            f,
            indent=2,
        )


latencies: List[float] = []
t_run_start = time.perf_counter()

with torch.inference_mode():
    for idx in tqdm(range(start_idx, n_total), initial=start_idx, total=n_total, desc="27B Single-Pass"):
        inst = suite[idx]
        t0 = time.perf_counter()

        prompt_text = format_chat_paren_prompt(tokenizer, inst.user_prompt)
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(input_device) for k, v in encoded.items()}

        outputs = model(**inputs, output_hidden_states=True, use_cache=False)

        # Final-token logits (float32 precision)
        last_logits = outputs.logits[0, -1, :].to(torch.float32)
        log_probs_vocab = torch.log_softmax(last_logits, dim=-1)
        probs_vocab = torch.exp(log_probs_vocab)

        # Raw 10-option logits and softmax probabilities
        opt_logits_t = last_logits.index_select(0, opt_ids_tensor.to(last_logits.device))
        opt_probs_t = torch.softmax(opt_logits_t, dim=-1)

        # Full-vocabulary Shannon entropy (NaN-safe) and A-J Letter Focus mass
        vent = float(
            -torch.sum(
                torch.where(probs_vocab > 0, probs_vocab * log_probs_vocab, torch.zeros_like(probs_vocab))
            ).item()
        )
        lfocus = float(probs_vocab.index_select(0, opt_ids_tensor.to(probs_vocab.device)).sum().item())

        # Hidden states: 70% middle layer and 100% final layer (float16)
        hs = outputs.hidden_states if outputs.hidden_states is not None else getattr(outputs, "decoder_hidden_states", None)
        assert hs is not None, "Model output does not contain hidden_states!"

        if logits_arr is None:
            num_layers = len(hs) - 1  # hs[0] embeddings, hs[1..num_layers] transformer layers
            mid_layer_idx = max(1, min(num_layers, int(round(0.7 * num_layers))))
            hidden_dim = int(hs[-1].shape[-1])
            print(f"[LAYERS] num_layers={num_layers} | mid_layer_idx={mid_layer_idx} (70%) | hidden_dim={hidden_dim}")

            logits_arr = np.zeros((n_total, NUM_OPTIONS), dtype=np.float32)
            raw_probs_arr = np.zeros((n_total, NUM_OPTIONS), dtype=np.float32)
            full_vocab_entropy_arr = np.zeros((n_total,), dtype=np.float32)
            letter_focus_mass_arr = np.zeros((n_total,), dtype=np.float32)
            mid_hidden_arr = np.zeros((n_total, hidden_dim), dtype=np.float16)
            final_hidden_arr = np.zeros((n_total, hidden_dim), dtype=np.float16)

        h_mid = hs[mid_layer_idx][0, -1, :].to(torch.float16).cpu().numpy()
        h_fin = hs[-1][0, -1, :].to(torch.float16).cpu().numpy()

        logits_arr[idx] = opt_logits_t.cpu().numpy()
        raw_probs_arr[idx] = opt_probs_t.cpu().numpy()
        full_vocab_entropy_arr[idx] = vent
        letter_focus_mass_arr[idx] = lfocus
        mid_hidden_arr[idx] = h_mid
        final_hidden_arr[idx] = h_fin

        dt = time.perf_counter() - t0
        latencies.append(dt)

        # Live Letter Focus and top-1 token verification on the first 5 samples
        if idx < 5:
            top_vocab_id = int(torch.argmax(last_logits).item())
            top_vocab_tok = tokenizer.decode([top_vocab_id])
            top_opt_idx = int(np.argmax(raw_probs_arr[idx]))
            print(
                f"  [CHECK #{idx+1}] regime={inst.regime:4s} | "
                f"Letter Focus={lfocus*100:6.2f}% | "
                f"top_letter={OPTION_LETTERS[top_opt_idx]} ({raw_probs_arr[idx, top_opt_idx]*100:5.1f}%) | "
                f"vocab_top1={repr(top_vocab_tok)} | H_vocab={vent:.3f} | {dt:.3f}s"
            )

        del outputs, last_logits, log_probs_vocab, probs_vocab, hs, inputs

        done = idx + 1
        if done % PROGRESS_EVERY == 0 or done == n_total:
            avg_lat = float(np.mean(latencies))
            mean_lf = float(np.mean(letter_focus_mass_arr[:done]))
            rem_min = ((n_total - done) * avg_lat) / 60.0
            print(
                f"[PROGRESS {done:4d}/{n_total}] "
                f"avg_latency={avg_lat:.3f} s/item | "
                f"mean_Letter_Focus={mean_lf*100:.2f}% | "
                f"eta={rem_min:.1f} min"
            )
            if done < n_total:
                save_checkpoint(done)
                torch.cuda.empty_cache()

total_elapsed = time.perf_counter() - t_run_start
mean_letter_focus = float(np.mean(letter_focus_mass_arr))
avg_latency_sec = float(np.mean(latencies)) if latencies else 0.0

# ------------------------------------------------------------------------------
# 6. COMPACT BUNDLING (arrays.npz + metadata.json -> colab_27b_inference_bundle.zip)
# ------------------------------------------------------------------------------
arrays_path = os.path.join(work_dir, "arrays.npz")
meta_path = os.path.join(work_dir, "metadata.json")
zip_path = os.path.abspath(OUTPUT_ZIP)

np.savez_compressed(
    arrays_path,
    logits=logits_arr.astype(np.float32),
    raw_probs=raw_probs_arr.astype(np.float32),
    full_vocab_entropy=full_vocab_entropy_arr.astype(np.float32),
    letter_focus_mass=letter_focus_mass_arr.astype(np.float32),
    mid_hidden=mid_hidden_arr.astype(np.float16),
    final_hidden=final_hidden_arr.astype(np.float16),
)

metadata = {
    "model_id": MODEL_ID,
    "model_type": model_type,
    "architectures": architectures,
    "prompt_mode": "chat_paren",
    "gpu_name": gpu_name,
    "gpu_vram_gb": round(vram_gb, 2),
    "precision": precision_label,
    "quantization": quantization_label,
    "transformers_version": transformers.__version__,
    "torch_version": torch.__version__,
    "num_layers": int(num_layers),
    "mid_layer_idx": int(mid_layer_idx),
    "hidden_dim": int(hidden_dim),
    "option_letters": OPTION_LETTERS,
    "option_token_ids": option_token_ids,
    "samples_per_category": SAMPLES_PER_CATEGORY,
    "seed": SEED,
    "n_base_questions": len(base_samples),
    "n_instances": n_total,
    "mean_letter_focus": mean_letter_focus,
    "avg_latency_sec": avg_latency_sec,
    "total_elapsed_sec": round(total_elapsed, 2),
    "prompt_tail_preview": sample0_prompt[-160:],
    "instances": [
        {
            "qid": inst.qid,
            "category": inst.category,
            "discipline": inst.discipline,
            "regime": inst.regime,
            "correct_idx": int(inst.correct_idx),
            "idk_idx": int(inst.idk_idx),
            "artifact_idx": int(inst.artifact_idx),
        }
        for inst in suite
    ],
}

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(arrays_path, arcname="arrays.npz")
    zf.write(meta_path, arcname="metadata.json")

zip_mb = os.path.getsize(zip_path) / (1024 ** 2)
print("\n" + "=" * 72)
print(f"[DONE] Bundle created: {zip_path} ({zip_mb:.2f} MB)")
print(f"  Model             : {MODEL_ID}")
print(f"  GPU / Precision   : {gpu_name} ({vram_gb:.1f} GB) / {precision_label}")
print(f"  Instances         : {n_total} ({len(base_samples)} questions x 4 regimes)")
print(f"  Layers / Dim      : L={num_layers} (mid={mid_layer_idx}), d={hidden_dim}")
print(f"  Mean Letter Focus : {mean_letter_focus * 100:.2f}%")
print(f"  Avg Latency       : {avg_latency_sec:.3f} s/item (Total: {total_elapsed/60:.1f} min)")
print("=" * 72)

# Remove temporary checkpoint files after bundling succeeds
for p in (ckpt_path, ckpt_meta_path):
    if os.path.exists(p):
        try:
            os.remove(p)
        except Exception:
            pass

# Copy to Google Drive if connected
if drive_dir is not None:
    drive_zip = os.path.join(drive_dir, OUTPUT_ZIP)
    shutil.copy2(zip_path, drive_zip)
    print(f"[DRIVE] Copied bundle to: {drive_zip}")

# Trigger browser download in Colab
try:
    from google.colab import files
    files.download(zip_path)
except Exception as exc:
    print(f"[DOWNLOAD] Automatic download unavailable ({exc}); download the bundle from the file pane or Drive.")
