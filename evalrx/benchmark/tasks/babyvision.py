"""BabyVision (Chen et al. 2026): 388 questions on one image each, about what young children
see without language (fine-grained discrimination, visual tracking, spatial perception, visual
pattern recognition).

Two tasks, because a task has one answer kind: ``babyvision_choice`` (the 135 multiple-choice
questions, 2 to 6 options) and ``babyvision_blank`` (the 253 fill-in questions). Each manifest
holds all of its questions in a seeded order, so ``--limit N`` is a seeded sample of N.

Prompt: the question as the benchmark asks it (options listed as ``(A) ...`` under
``Choices:``), then a request for the answer alone. The benchmark itself asks for reasoning and
a final ``\\boxed{}`` answer; ``--reason-first`` is the nearest setting here.

The request names the option letters and rules out an explanation. Measured with
Qwen3.6-35B-A3B (2026-11-30, greedy, thinking off): after "Answer with only the letter of the
correct option." 52 of the 135 choice outputs were reasoning cut at the token cap and 25 were
right; after the request used here every output was one letter and 58 were right. Fill-in
questions: 37 of 238 outputs were cut reasoning before, none after (20 and 27 right).

Scoring is by rule and is stricter than the benchmark's own, which has a model judge every
answer: a choice is right when the output commits to the gold letter, a fill-in when its
items equal the gold's (:func:`~evalrx.benchmark.scoring.sequence_form`: ``(4,7)`` =
``Row 4 Column 7``; pairings in any order; every other list in the gold's order). Accuracies
are not comparable with published ones.

The data is the archive of the benchmark's GitHub repository at a fixed commit, checked against
its SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

from ..scoring import sequence_form
from .base import Task, _protocol, write_manifest

REPO = "UniPat-AI/BabyVision"
COMMIT = "7f92fd4b1dc1c68b7b936a9bc09c68b4a944a55a"
ARCHIVE = "babyvision_data.zip"
ARCHIVE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/{ARCHIVE}"
ARCHIVE_SHA256 = "e5e16e7104b080bac7e67bb98d74bd5057f7151f487cd2f61991106253751e54"
ROOT = "babyvision_data"
BLANK_DIRECT = "Reply with only the final answer, with no explanation."
SUBSETS = {"choice": "choice", "blank": "blank"}     # task suffix -> the benchmark's ``ansType``


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive(out_dir: Path) -> Path:
    """The benchmark archive in *out_dir*: already there, copied from the other BabyVision task
    beside it, or downloaded. Checked against :data:`ARCHIVE_SHA256` either way."""
    target = out_dir / ARCHIVE
    if not target.is_file():
        for sibling in sorted(out_dir.parent.glob(f"babyvision_*/{ARCHIVE}")):
            if _sha256(sibling) == ARCHIVE_SHA256:
                shutil.copy2(sibling, target)
                break
        else:
            request = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    found = _sha256(target)
    if found != ARCHIVE_SHA256:
        target.unlink()
        raise ValueError(f"{ARCHIVE}: SHA-256 {found} is not the pinned {ARCHIVE_SHA256}")
    return target


def format_choices(options: list) -> str:
    return "\n".join(f"({chr(65 + i)}) {option}" for i, option in enumerate(options))


def choice_direct(letters: list) -> str:
    """The request for the letter alone, naming the letters there are: ``(A, B or C)``."""
    return (f"Reply with only the letter of the correct option ({', '.join(letters[:-1])} or {letters[-1]}), "
            "with no explanation.")


def _row(item: dict, seed: int) -> dict:
    """The manifest row of one benchmark record (its reference solution, ``coT``, is left out)."""
    image = Path(str(item["image"])).name
    metadata: dict = {"category": item["type"], "subtype": item["subtype"]}
    row: dict = {
        "id": f"babyvision-{item['taskId']}",
        "dataset": REPO, "revision": COMMIT, "subset": str(item["ansType"]), "sample_seed": seed,
        "image": f"images/{image}", "audio": None, "numeric_tolerance": 0.0, "metadata": metadata,
    }
    question = str(item["question"]).strip()
    if item["ansType"] == "choice":
        options = list(item["options"])
        letters = [chr(65 + i) for i in range(len(options))]
        row.update(prompt=f"{question}\nChoices:\n{format_choices(options)}\n{choice_direct(letters)}",
                   answers=[letters[int(item["choiceAns"])]], choices=letters, task="multiple_choice_letter")
        metadata["options"] = [str(o) for o in options]
    else:
        gold = str(item["blankAns"]).strip()
        if not sequence_form(gold):
            raise ValueError(f"BabyVision {item['taskId']}: the answer {gold!r} has no items to compare")
        row.update(prompt=f"{question}\n{BLANK_DIRECT}", answers=[gold], task="item_sequence")
    return row


def _download(subset: str, out_dir: Path, limit: int, seed: int, exclude_ids: set | None) -> dict:
    out_dir = Path(out_dir)
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    excluded = set(exclude_ids or ())
    with zipfile.ZipFile(_archive(out_dir)) as archive:
        records = [json.loads(line) for line in
                   archive.read(f"{ROOT}/meta_data.jsonl").decode("utf-8").splitlines() if line.strip()]
        records = [r for r in records
                   if r["ansType"] == SUBSETS[subset] and f"babyvision-{r['taskId']}" not in excluded]
        random.Random(seed).shuffle(records)
        selected = records[:limit] if limit and limit > 0 else records
        rows = []
        for item in selected:
            row = _row(item, seed)
            destination = images / Path(row["image"]).name
            if not destination.exists():
                destination.write_bytes(archive.read(f"{ROOT}/images/{destination.name}"))
            rows.append(row)
    write_manifest(out_dir / "manifest.json", rows)
    return {"kept": len(rows), "excluded": len(excluded), "manifest": str(out_dir / "manifest.json")}


def _protocol_for(subset: str):
    def protocol(model_label: str):
        answer = ("the letter of one of the listed options" if subset == "choice"
                  else "a short fill-in answer: a count, a grid position, a list or a set of pairings")
        return _protocol(
            description=(
                f"Evaluate a vision-language model ({model_label}) on the BabyVision questions "
                f"whose answer is {answer}. Each question is about one image and tests visual "
                "abilities that need no language: telling near-identical patterns apart, following "
                "lines and paths, spatial perception of 3D shapes, and completing visual patterns. "
                "Diagnose whether errors come from answer extraction, unstable visual evidence, or "
                "a verification gap."
            ),
            task_domain="early visual perception and reasoning",
            success_criteria=(
                "The output must commit to the option letter of the answer." if subset == "choice" else
                "The items of the answer (numbers, letters, words) must equal the gold answer's, in "
                "its order; pairings may come in any order."
            ),
            target_modalities=frozenset({"text", "image"}),
        )
    return protocol


def _make(subset: str, kind: str, n: int, max_new_tokens: int, pinned: tuple) -> Task:
    def download(out_dir: Path, limit: int = n, seed: int = 2601, exclude_ids: set | None = None,
                 val_limit: int = 0) -> dict:
        return _download(subset, out_dir, limit, seed, exclude_ids)

    return Task(
        name=f"babyvision_{subset}", modality="vlm", kind=kind, title=f"BabyVision/{subset}",
        download=download, protocol=_protocol_for(subset), pinned_m1=pinned,
        default_limit=n, default_seed=2601, max_new_tokens=max_new_tokens,
        source=f"{REPO} ({subset} questions), arXiv:2601.06521",
    )


TASKS = (
    _make("choice", "multiple_choice_letter", 135, 64,
          ("answer_extraction_audit", "termination_audit", "selfcheck_consistency", "format_sensitivity",
           "self_consistency", "calibration", "logprob_entropy", "coverage_verification_gap")),
    _make("blank", "item_sequence", 253, 96,
          ("answer_extraction_audit", "selfcheck_consistency", "coverage_verification_gap")),
)
