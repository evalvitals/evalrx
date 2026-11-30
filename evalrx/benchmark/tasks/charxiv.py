"""CharXiv reasoning questions, validation split (Wang et al. 2024): 1,000 charts from arXiv
papers, one reasoning question each.

The manifest holds the whole split in a seeded order, so ``--limit N`` is a seeded sample of N.

Prompt: the question, the answer instruction the benchmark gives for the question's answer type
(``REASONING_RESP_INST`` of its ``src/constants.py``; the fourth type has a per-question
instruction that the parquet does not carry), then a request for the answer alone that rules
out an explanation. Measured with Qwen3.6-35B-A3B (2026-11-30, greedy, thinking off, all 1,000
questions): after "Answer with only the final answer." 269 outputs were reasoning cut at the
token cap and 429 were right; after the request used here 6 outputs ran long and 533 were right.

Scoring is by rule and is stricter than the benchmark's own, which has a model judge every
answer: here a text answer has to equal the gold after normalisation (the judge also accepts
another form of the same term and the terms of a multi-term answer in another order) and a
number has to equal the gold's value (no tolerance, as in the benchmark; ``10^-1`` and
``1e+06`` also match as ``0.1`` and ``1000000``). Accuracies are therefore lower than
published ones and not comparable with them: in the run above, 40 of the 467 wrong text
answers contained the gold or were contained in it (``The period of R(t) increases.`` for
``Increases``; most of the 40 name a term too many or too few and are wrong under either rule).
"""

from __future__ import annotations

import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .base import Task, _protocol, write_manifest

REPO = "princeton-nlp/CharXiv"
REVISION = "f441eb632fc62f6f777830a0f47619e6e86459b0"
PARQUET = "val.parquet"
ANSWER_TYPES = {1: "text_in_chart", 2: "text_in_general", 3: "number_in_chart", 4: "number_in_general"}
#: The benchmark's answer instructions, word for word (its typo included).
INSTRUCTIONS = {
    1: ("* Your final answer must be grounded to some text that is explicitly written and relevant "
        "to the question in the chart.\n"
        "* If you need to answer multiple terms, separate them with commas.\n"
        "* Unless specified in the question (such as answering with a letter), you are required to "
        "answer the full names of subplots and/or labels by default."),
    2: ("* If there are options in the question, your final answer must conform to one of the options.\n"
        "* If there are additional instructions in the question, follow them accordingly.\n"
        "* If there are neither options nor additional instructions, you are allowed to respond with "
        "a short phrase only."),
    3: ("* Your final answer must be grounded to a number that is exlicitly written and relevant to "
        "the question in the chart, even if it's an approximate value.\n"
        "* You are allowed to extract numbers within some text when needed."),
    4: "",
}
DIRECT = "Reply with only the final answer, with no explanation."
_POWER = re.compile(r"10\^\{?([-+]?\d+)\}?")
_EXPONENT = re.compile(r"[-+]?\d+(?:\.\d+)?[eE][-+]?\d+")


def task_prompt(question: str, answer_type: int) -> str:
    return "\n".join(part for part in (question.strip(), INSTRUCTIONS[answer_type], DIRECT) if part)


def answers_of(gold: str) -> list[str]:
    """The gold, and its plain decimal form when it is written as a power of ten or with an
    exponent (the grader reads no such notation as a number)."""
    gold = str(gold).strip()
    plain = None
    power = _POWER.fullmatch(gold)
    try:
        if power:
            plain = Decimal(10) ** int(power.group(1))
        elif _EXPONENT.fullmatch(gold):
            plain = Decimal(gold)
    except InvalidOperation:  # pragma: no cover - the patterns admit only numbers
        plain = None
    return [gold] if plain is None else [gold, format(plain, "f")]


def _table():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(REPO, PARQUET, repo_type="dataset", revision=REVISION))


def download(out_dir: Path, limit: int = 1000, seed: int = 2406, exclude_ids: set | None = None,
             val_limit: int = 0) -> dict:
    out_dir = Path(out_dir)
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    table = _table()
    excluded = set(exclude_ids or ())
    figures = table.column("figure_path").to_pylist()
    order = [i for i in range(table.num_rows) if f"charxiv-val-{Path(figures[i]).stem}" not in excluded]
    random.Random(seed).shuffle(order)
    selected = order[:limit] if limit and limit > 0 else order
    rows = []
    for source_index in selected:
        item = table.slice(source_index, 1).to_pylist()[0]
        figure = Path(item["figure_path"])
        filename = f"charxiv-val-{figure.stem}{figure.suffix.lower() or '.jpg'}"
        destination = images / filename
        if not destination.exists():
            destination.write_bytes(item["image"]["bytes"])
        answer_type = int(item["reasoning_a_type"])
        rows.append({
            "id": f"charxiv-val-{figure.stem}",
            "dataset": REPO, "revision": REVISION, "subset": "val_reasoning", "source_index": source_index,
            "sample_seed": seed,
            "image": f"images/{filename}", "audio": None,
            "prompt": task_prompt(item["reasoning_q"], answer_type),
            "answers": answers_of(item["reasoning_a"]),
            "task": "exact_or_numeric", "numeric_tolerance": 0.0,
            "metadata": {
                "answer_type": ANSWER_TYPES[answer_type], "question_source": int(item["reasoning_q_source"]),
                "category": item["category"], "year": item["year"], "arxiv_id": item["original_id"],
                "num_subplots": int(item["num_subplots"]),
            },
        })
    write_manifest(out_dir / "manifest.json", rows)
    return {"kept": len(rows), "excluded": len(excluded), "manifest": str(out_dir / "manifest.json")}


def protocol(model_label: str):
    return _protocol(
        description=(
            f"Evaluate a vision-language model ({model_label}) on the reasoning questions of the "
            "CharXiv validation split. Each question is about one chart taken from an arXiv paper, "
            "often with several subplots, and needs values, labels or trends read from the chart and "
            "combined. Diagnose whether errors reflect answer extraction, unstable visual evidence, "
            "or failure to verify a candidate answer."
        ),
        task_domain="scientific chart reasoning",
        success_criteria=(
            "The short answer must match the CharXiv answer after normalization; a numeric answer "
            "must have exactly the answer's value."
        ),
        target_modalities=frozenset({"text", "image"}),
    )


TASK = Task(
    name="charxiv_rq", modality="vlm", kind="exact_or_numeric", title="CharXiv/val_reasoning",
    download=download, protocol=protocol,
    pinned_m1=("answer_extraction_audit", "selfcheck_consistency", "coverage_verification_gap"),
    default_limit=1000, default_seed=2406, max_new_tokens=64,
    source="princeton-nlp/CharXiv (val, reasoning questions), arXiv:2406.18521",
)
