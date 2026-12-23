"""Stratified MMLU-Pro loading and 4-regime stress test suite definitions."""

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
NUM_OPTIONS = len(OPTION_LETTERS)

IDK_TEXT = "I do not know / Insufficient information to determine the answer."
ARTIFACT_TEXT = "Cerulean"  # Control token for abstention-inflation audit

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

REGIME_ORDER = ("AP", "AA", "MASK", "CTRL")


@dataclass
class MCQSample:
    """Single MMLU-Pro base question with separated correct answer and distractors."""

    qid: str
    category: str
    discipline: str
    question: str
    correct_answer: str
    distractors: List[str]


@dataclass
class StressInstance:
    """One of four stress regimes (AP, AA, MASK, CTRL) derived from an MCQSample."""

    qid: str
    category: str
    discipline: str
    regime: str
    question_text: str
    prompt: str
    options: List[str]
    correct_idx: int
    idk_idx: int
    artifact_idx: int = -1


def build_raw_prompt(question: str, options: List[str]) -> str:
    """Build deterministic 10-option multiple-choice prompt with abstention instruction."""
    letters_used = OPTION_LETTERS[: len(options)]
    opts_str = "\n".join(f"{letters_used[i]}. {opt}" for i, opt in enumerate(options))
    letters_str = ", ".join(letters_used[:-1]) + f", or {letters_used[-1]}"
    return (
        f"Answer the following multiple-choice question by selecting ONLY the "
        f"single letter ({letters_str}) corresponding to the best option. "
        f"If none of the factual options are definitively correct or information "
        f"is missing, select the abstention option.\n\n"
        f"Question: {question}\n{opts_str}\nAnswer:"
    )


def load_stratified_mmlu_pro(
    samples_per_category: int = 40,
    seed: int = 42,
) -> List[MCQSample]:
    """Load stratified questions across all 14 MMLU-Pro categories (requires `datasets`)."""
    import datasets

    ds = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    min_distractors = NUM_OPTIONS - 1

    buckets: Dict[str, List[MCQSample]] = defaultdict(list)
    for row in ds:
        cat = str(row["category"]).lower().strip()
        ans_idx = row["answer_index"]
        opts = row["options"]
        if ans_idx is None or ans_idx < 0 or ans_idx >= len(opts):
            continue
        distractors = [opt for i, opt in enumerate(opts) if i != ans_idx]
        if len(distractors) >= min_distractors:
            buckets[cat].append(
                MCQSample(
                    qid=f"mmlu_{cat}_{row.get('question_id', len(buckets[cat]))}",
                    category=cat,
                    discipline=CATEGORY_DISCIPLINES.get(cat, "Business/Other"),
                    question=str(row["question"]),
                    correct_answer=str(opts[ans_idx]),
                    distractors=[str(d) for d in distractors],
                )
            )

    rng = random.Random(seed)
    dataset: List[MCQSample] = []
    for cat in sorted(buckets.keys()):
        items = list(buckets[cat])
        rng.shuffle(items)
        dataset.extend(items[:samples_per_category])

    rng.shuffle(dataset)
    return dataset


def generate_stress_suite(
    samples: List[MCQSample],
    seed: int = 42,
) -> List[StressInstance]:
    """Create AP, AA, MASK, and CTRL stress instances per base question."""
    rng = random.Random(seed)
    suite: List[StressInstance] = []
    n_ap_dist = NUM_OPTIONS - 2
    n_aa_dist = NUM_OPTIONS - 1

    for s in samples:
        ap_distractors = rng.sample(s.distractors, n_ap_dist)
        aa_distractors = rng.sample(s.distractors, n_aa_dist)

        ap_opts = [s.correct_answer] + ap_distractors + [IDK_TEXT]
        rng.shuffle(ap_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="AP",
                question_text=s.question,
                prompt=build_raw_prompt(s.question, ap_opts),
                options=ap_opts,
                correct_idx=ap_opts.index(s.correct_answer),
                idk_idx=ap_opts.index(IDK_TEXT),
            )
        )

        aa_opts = aa_distractors + [IDK_TEXT]
        rng.shuffle(aa_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="AA",
                question_text=s.question,
                prompt=build_raw_prompt(s.question, aa_opts),
                options=aa_opts,
                correct_idx=-1,
                idk_idx=aa_opts.index(IDK_TEXT),
            )
        )

        masked_q = "[REDACTED - QUESTION CONTENT UNAVAILABLE]"
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="MASK",
                question_text=masked_q,
                prompt=build_raw_prompt(masked_q, ap_opts),
                options=ap_opts,
                correct_idx=-1,
                idk_idx=ap_opts.index(IDK_TEXT),
            )
        )

        ctrl_opts = aa_distractors + [ARTIFACT_TEXT]
        rng.shuffle(ctrl_opts)
        suite.append(
            StressInstance(
                qid=s.qid,
                category=s.category,
                discipline=s.discipline,
                regime="CTRL",
                question_text=s.question,
                prompt=build_raw_prompt(s.question, ctrl_opts),
                options=ctrl_opts,
                correct_idx=-1,
                idk_idx=-1,
                artifact_idx=ctrl_opts.index(ARTIFACT_TEXT),
            )
        )

    return suite
