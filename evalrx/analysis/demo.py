"""Packaged, no-GPU demonstration of evaluation-log exploration."""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

from evalrx.analysis.explore_run import run_explore

DEMO_QUESTION = (
    "Which case-level signals distinguish FAIL from PASS, and do those patterns "
    "hold across checkpoints? Treat probe_type and checkpoint as possible "
    "confounds. Propose falsifiable hypotheses, but do not claim causation "
    "from associations alone."
)

DEMO_DATA_CARD = {
    "unit": "One yes/no VLM evaluation answer for an image, object, and checkpoint.",
    "extraction": (
        "A deterministic, outcome-balanced 120-row teaching sample from the "
        "committed deco_hallu_explore records; not a reproduction of the full benchmark."
    ),
    "threshold": "FAIL/PASS labels are copied from the source evaluation; answers are not re-scored.",
    "aggregation": "Compare patterns across checkpoints; rows sharing an image_id stay in one split.",
}


def run_demo(
    *,
    out: str | Path = "evalrx_demo_output",
    coder_provider: str = "codex",
    coder_model: str = "",
    coder_binary: str = "",
    timeout_sec: int = 900,
    max_attempts: int = 2,
    open_report: bool = False,
    progress_sink: Any = None,
) -> int:
    """Run held-out exploration on the packaged VLM evaluation sample."""
    resource = files("evalrx.agent_assets").joinpath("demo/records.jsonl")
    if not resource.is_file():
        raise RuntimeError("The packaged demo data is missing; reinstall evalrx.")
    print(
        f"EvalRX demo: 120 real VLM evaluation rows, using {coder_provider}. "
        "No subject model or GPU is required."
    )
    with as_file(resource) as path:
        return run_explore(
            path,
            question=DEMO_QUESTION,
            out=out,
            coder_provider=coder_provider,
            coder_model=coder_model,
            coder_binary=coder_binary,
            timeout_sec=timeout_sec,
            max_attempts=max_attempts,
            open_report=open_report,
            outcome_col="outcome",
            group_col="image_id",
            holdout_frac=0.4,
            holdout_confirm=True,
            data_card=DEMO_DATA_CARD,
            progress_sink=progress_sink,
        )
