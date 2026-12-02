"""The task contract every dataset module fulfils + the shared manifest/case glue.

A task = one frozen dataset slice with its scorer, protocol and pinned M1 set.
``download()`` materialises ``<data-dir>/<task>/manifest.json`` (plus images/
or audio/) — the SAME manifest protocol for every modality::

    {"id", "prompt", "image": "images/..|null", "audio": "audio/..|null",
     "answers": [...], "task": <kind>, "numeric_tolerance", "choices", "metadata", ...}

so ``build_cases`` / ``score_case`` are modality-blind and a model that runs
three modalities runs them through one code path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..scoring import score_output

#: ``--reason-first``: the instruction put before every question, and the output cap it gets when
#: the run names none. Measured on the four PuzzleVQA scenes with Qwen3.5-9B (1270 test questions,
#: greedy, thinking off): the tasks' own prompts 0.443 correct; this instruction under a 1024-token
#: cap 0.588 with 35% of the outputs unfinished; under 4096 tokens 0.761 with 6% unfinished. The
#: model's thinking mode under 4096 tokens: 0.576, 38% unfinished.
REASON_FIRST = "First think through the problem step by step, then answer the question. {prompt}"
REASON_FIRST_TOKENS = 4096


@dataclass(frozen=True)
class Task:
    name: str                                  # registry key; also data/<name>/
    modality: str                              # vlm | llm | alm
    kind: str                                  # exact_or_numeric | multiple_choice_letter | yes_no | llm_graded | short_answer_em | item_sequence
    title: str                                 # human label used in protocols/logs
    download: Callable[..., dict]              # download(out_dir: Path, limit: int, seed: int) -> summary
    protocol: Callable[[str], Any]             # protocol(model_label) -> ExperimentProtocol
    pinned_m1: tuple                           # static M1 analyzer set (ProbeAgent(judge=None))
    default_limit: int = 256                   # rows frozen AND used when --limit is absent
    val_limit: int = 0                         # optional validation manifest size (0 = task has none);
                                               # a FRESH sample, disjoint from the main manifest, frozen
                                               # as manifest_val.json and used only with --held-out
    default_seed: int = 0
    max_new_tokens: int = 64
    output_contract: dict | None = None        # copied into protocol + case metadata when set
    short_answer: bool = True                  # terse EOS answers: mark finish_reason="stop"
    reason_first: bool = False                 # ask every question under REASON_FIRST (see reason_first())
    source: str = ""                           # citation / hub id for the README matrix


def manifest_path(data_dir: Path, task: Task) -> Path:
    return Path(data_dir) / task.name / "manifest.json"


def val_manifest_path(data_dir: Path, task: Task) -> Path:
    """The optional held-out validation manifest beside the main one."""
    return Path(data_dir) / task.name / "manifest_val.json"


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_rows(path: Path, limit: int = 0) -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty or invalid manifest: {path}")
    return rows[:limit] if limit and limit > 0 else rows


def _resolve_media(base: Path, rel: str | None) -> str | None:
    if not rel:
        return None
    path = (base / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing media file {path}")
    return str(path)


def reason_first(task: Task) -> Task:
    """*task* asked reason-first: the same rows, scorer and protocol, every prompt under
    :data:`REASON_FIRST`, room for the reasoning (at least :data:`REASON_FIRST_TOKENS`), and outputs
    that are no longer terse: the answer comes after the reasoning, not as the first generated
    token, and an output can run to the cap (so ``finish_reason`` is measured, not assumed).

    A letter or yes/no task that declares no output contract gets the one of its kind (each case
    with its own options): the output audits then read the answer a reasoned output commits to
    (an "answer is X" marker or a last line that is only the answer) instead of taking the last
    line of the reasoning for it. On the stored reason-first outputs of the four PuzzleVQA scenes
    that took the finished outputs the audits flag from 128 of 1188 to 46."""
    from dataclasses import replace

    contract = task.output_contract
    if contract is None and task.kind in ("multiple_choice_letter", "yes_no"):
        contract = {"kind": task.kind}
    return replace(task, reason_first=True, short_answer=False, output_contract=contract,
                   max_new_tokens=max(int(task.max_new_tokens), REASON_FIRST_TOKENS))


def build_cases(task: Task, manifest: Path, limit: int = 0):
    """``(CaseBatch, rows)`` — unlabeled candidates for the discovery pass."""
    from evalrx.core.case import CaseBatch, FailureCase, Inputs, Provenance, Source

    manifest = Path(manifest)
    rows = load_rows(manifest, limit)
    cases = []
    for row in rows:
        answers = row["answers"] if isinstance(row["answers"], list) else [row["answers"]]
        metadata = dict(row.get("metadata") or {})
        metadata.update({
            "dataset": task.name,
            "task": task.kind,
            "gold": row.get("gold", answers if len(answers) > 1 else answers[0]),
            "numeric_tolerance": float(row.get("numeric_tolerance", 0.0)),
        })
        if row.get("choices"):
            metadata["choices"] = list(row["choices"])
        if task.output_contract:
            metadata["output_contract"] = dict(task.output_contract)
            if task.reason_first and row.get("choices"):
                metadata["output_contract"].setdefault("choices", list(row["choices"]))
        prompt = str(row["prompt"])
        if task.reason_first:
            metadata["prompt_template"] = REASON_FIRST
            prompt = REASON_FIRST.format(prompt=prompt)
        cases.append(FailureCase(
            id=str(row["id"]),
            inputs=Inputs(
                prompt=prompt,
                image=_resolve_media(manifest.parent, row.get("image")),
                audio=_resolve_media(manifest.parent, row.get("audio")),
            ),
            # exact_or_numeric keeps the alias list (ChartQA labels are lists);
            # the letter / yes-no / graded kinds expect one string.
            expected=answers if task.kind == "exact_or_numeric" else answers[0],
            metadata=metadata,
            provenance=Provenance(source=Source.DATASET, metadata={"manifest": str(manifest)}),
        ))
    return CaseBatch(cases), rows


def score_case(case: Any, output: str) -> bool:
    """The one grader for discovery, M1 probes and FixAgent — reads the case's own task."""
    meta = getattr(case, "metadata", None) or {}
    gold = meta.get("gold", getattr(case, "expected", None))
    return score_output(
        str(meta.get("task", "exact_or_numeric")), str(output if output is not None else ""), gold,
        numeric_tolerance=float(meta.get("numeric_tolerance", 0.0)),
        choices=meta.get("choices"), dataset=str(meta.get("dataset", "")),
    )


def answer_key(case: Any, output: str) -> "str | None":
    """The answer *output* commits to for this case's task, without the gold
    (see :func:`~evalrx.benchmark.scoring.answer_key`)."""
    from ..scoring import answer_key as _key

    meta = getattr(case, "metadata", None) or {}
    return _key(str(meta.get("task", "exact_or_numeric")), output, choices=meta.get("choices"))


def same_answer(case: Any, candidate: "str | None", reference: "str | None") -> bool:
    """Whether two answer keys are one answer for this case's task: equal, or within the case's
    numeric tolerance of the reference (see :func:`~evalrx.benchmark.scoring.same_answer`) — the
    rule :func:`score_case` grades with, so a triage check does not call 12.5 and 12.8 two
    answers when the grader would call both right."""
    from ..scoring import same_answer as _same

    meta = getattr(case, "metadata", None) or {}
    return _same(candidate, reference, numeric_tolerance=float(meta.get("numeric_tolerance", 0.0)))


def label_case(case: Any, output: str):
    from evalrx.core.case import Label

    return Label.PASS if score_case(case, output) else Label.FAIL


def _protocol(**kwargs):
    from evalrx.eval_agent import ExperimentProtocol

    return ExperimentProtocol(**kwargs)
