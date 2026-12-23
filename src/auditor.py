"""Offline loader for cached single-pass Qwen3.8-27B inference bundles."""

import io
import json
import os
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.data import StressInstance


@dataclass
class InferenceRecord:
    """Single-pass model outputs cached for zero-GPU verifier evaluation."""

    instance: StressInstance
    logits: np.ndarray          # shape (10,), float32
    raw_probs: np.ndarray       # shape (10,), float32
    option_vocab_mass: float    # sum_{c in A..J} P_vocab(c)
    vocab_entropy: float        # full-vocabulary Shannon entropy
    hidden_mid: np.ndarray      # shape (5120,), float32 at layer 45 (70% depth)
    hidden_last: np.ndarray     # shape (5120,), float32 at layer 64 (final layer)


def load_colab_bundle(zip_path: str) -> Tuple[List[InferenceRecord], Dict]:
    """Load arrays.npz and metadata.json from the cached Colab 27B zip bundle."""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Inference bundle not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("metadata.json") as mf:
            meta_full = json.loads(mf.read().decode("utf-8"))
        arrays_bytes = zf.read("arrays.npz")

    data = np.load(io.BytesIO(arrays_bytes))
    logits_all = data["logits"].astype(np.float32)
    probs_all = data["raw_probs"].astype(np.float32)
    vent_all = data["full_vocab_entropy"].astype(np.float32)
    lfocus_all = data["letter_focus_mass"].astype(np.float32)
    hmid_all = data["mid_hidden"].astype(np.float32)
    hfin_all = data["final_hidden"].astype(np.float32)

    instances_meta = meta_full["instances"]
    n_inst = len(instances_meta)
    assert logits_all.shape == (n_inst, 10), f"Unexpected logits shape: {logits_all.shape}"
    assert probs_all.shape == (n_inst, 10), f"Unexpected raw_probs shape: {probs_all.shape}"
    assert vent_all.shape == (n_inst,), f"Unexpected full_vocab_entropy shape: {vent_all.shape}"
    assert lfocus_all.shape == (n_inst,), f"Unexpected letter_focus_mass shape: {lfocus_all.shape}"
    assert hmid_all.shape[0] == n_inst and hfin_all.shape[0] == n_inst

    records: List[InferenceRecord] = []
    for i, item in enumerate(instances_meta):
        inst = StressInstance(
            qid=str(item["qid"]),
            category=str(item["category"]),
            discipline=str(item["discipline"]),
            regime=str(item["regime"]),
            question_text="",
            prompt="",
            options=[],
            correct_idx=int(item["correct_idx"]),
            idk_idx=int(item["idk_idx"]),
            artifact_idx=int(item["artifact_idx"]),
        )
        records.append(
            InferenceRecord(
                instance=inst,
                logits=logits_all[i],
                raw_probs=probs_all[i],
                option_vocab_mass=float(lfocus_all[i]),
                vocab_entropy=float(vent_all[i]),
                hidden_mid=hmid_all[i],
                hidden_last=hfin_all[i],
            )
        )

    meta_summary = {k: v for k, v in meta_full.items() if k != "instances"}
    return records, meta_summary
