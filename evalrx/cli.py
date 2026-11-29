"""Top-level EvalRX command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import overload

from evalrx.analysis.explore_run import run_explore
from evalrx.analysis.run_codebase import run_codebase_cli


def _langfuse_cache(trace_id: str) -> Path:
    """Stable local cache for a Langfuse-backed static report, not run storage."""
    safe_id = "".join(char for char in trace_id if char.isalnum() or char in "-_")
    if not safe_id:
        raise ValueError("--trace-id must contain at least one letter or number")
    return Path(".evalrx-cache") / safe_id


@overload
def _resolve_report_source(source: str, trace_id: str | None, run_dir: str) -> str: ...
@overload
def _resolve_report_source(source: str, trace_id: str | None, run_dir: str | None) -> str | None: ...
def _resolve_report_source(source: str, trace_id: str | None, run_dir: str | None) -> str | None:
    if source == "auto":
        if trace_id:
            try:
                from evalrx.reporting.langfuse_source import LangfuseRunSource

                return str(LangfuseRunSource().materialize(trace_id, _langfuse_cache(trace_id)))
            except (ImportError, LookupError, RuntimeError):
                pass
        return run_dir
    if source == "local":
        return run_dir
    if not trace_id:
        raise ValueError("--trace-id is required with --source langfuse")
    from evalrx.reporting.langfuse_source import LangfuseRunSource

    return str(LangfuseRunSource().materialize(trace_id, _langfuse_cache(trace_id)))


# Each command is a pair: ``_add_<command>`` declares its arguments and names
# ``_<command>`` as its handler, which runs it and returns the exit code.
# Handlers import what they run, so ``evalrx --help`` stays light and a
# command whose extra is not installed fails only when it is used.

def _add_run(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    from evalrx.benchmark.run import build_parser as benchmark_parser

    benchmark_parser(sub.add_parser(
        "run", help="Evaluate a model and run the M1–M5 diagnosis and repair workflow.",
    )).set_defaults(handler=_run)


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.benchmark.run import run_args

    return run_args(args)


def _add_demo(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    demo = sub.add_parser(
        "demo",
        help="Analyze a packaged VLM evaluation sample with held-out confirmation.",
        description=(
            "Run the default evaluation-log workflow on 120 packaged real VLM rows. "
            "No subject model or GPU is required; the selected coding-agent CLI must "
            "be installed and authenticated separately."
        ),
    )
    demo.add_argument(
        "--backend", "--coder-provider", dest="coder_provider", default="codex",
        choices=["antigravity", "codex", "claude_code", "opencode", "gemini_cli", "kimi_cli"],
        help="Local CLI coding-agent backend (default: codex).",
    )
    demo.add_argument("--model", "--coder-model", dest="coder_model", default="")
    demo.add_argument("--coder-binary", default="", help="Explicit path to the CLI binary.")
    demo.add_argument("--out", default="evalrx_demo_output", help="Demo output directory.")
    demo.add_argument("--timeout-sec", type=int, default=900)
    demo.add_argument("--max-attempts", type=int, default=2)
    demo.add_argument(
        "--serve-report", action="store_true",
        help="Open the generated static HTML report in a browser when done.",
    )
    demo.add_argument(
        "--no-narrate", dest="narrate", action="store_false", default=True,
        help="Do not print live per-stage narration.",
    )
    demo.set_defaults(handler=_demo)


def _demo(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.analysis.demo import run_demo
    from evalrx.analysis.narration import TerminalNarrator

    return run_demo(
        out=args.out,
        coder_provider=args.coder_provider,
        coder_model=args.coder_model,
        coder_binary=args.coder_binary,
        timeout_sec=args.timeout_sec,
        max_attempts=args.max_attempts,
        open_report=args.serve_report,
        progress_sink=TerminalNarrator() if args.narrate else None,
    )


def _add_explore(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    explore = sub.add_parser(
        "explore",
        help="Run a single-shot exploratory analysis over a results directory.",
        description="Run one Lambda-style exploratory analysis (no interactive REPL).",
    )
    explore.add_argument("path", nargs="?", help="File or directory of JSON/JSONL results.")
    explore.add_argument(
        "-q",
        "--question",
        default="Explore this dataset and surface the patterns that matter.",
        help="Natural-language analysis question for the local coding agent.",
    )
    explore.add_argument(
        "--outcome-col",
        default=None,
        help="Name of the target/outcome column, if any (e.g. 'label'). Omit to "
             "auto-detect by name heuristics, or fall back to unsupervised EDA "
             "when the data has no recognizable outcome.",
    )
    explore.add_argument(
        "--group-col",
        default=None,
        help="Column naming the unit rows were cut from (several rows per source "
             "item, one prompt answered by several models). Each group is kept on "
             "one side of the held-out split, and held-out intervals resample "
             "whole groups. Without it rows are treated as independent.",
    )
    explore.add_argument(
        "--time-col",
        default=None,
        help="Name of a time column, when its name does not say so.",
    )
    explore.add_argument(
        "--text-col",
        default=None,
        help="Free-text column to mine for keywords: words over-represented on "
             "either side of the outcome in the exploration half are frozen as "
             "recipes and re-tested on the held-out half. Needs --holdout-frac.",
    )
    explore.add_argument(
        "--data-card", default=None, metavar="FILE",
        help="JSON or YAML file answering four questions about the table: unit "
             "(what a row is), extraction (how it was cut from the raw object), "
             "threshold (how the outcome was set), aggregation (how results are "
             "combined in use). Answers are printed in the report's caveats; "
             "unanswered questions are listed there too.",
    )
    explore.add_argument("--row-unit", default=None,
                         help="Data card: what one row is.")
    explore.add_argument("--row-extraction", default=None,
                         help="Data card: how a row was cut from the raw object.")
    explore.add_argument("--outcome-threshold", default=None,
                         help="Data card: how the outcome or its threshold was set.")
    explore.add_argument("--deployment-aggregation", default=None,
                         help="Data card: how results are combined when the system is used.")
    explore.add_argument(
        "--out",
        default="evalrx_explore_output",
        help="Output directory for report/code/figures/tables.",
    )
    explore.add_argument(
        "--backend",
        "--coder-provider",
        dest="coder_provider",
        default="antigravity",
        choices=["antigravity", "codex", "claude_code", "opencode", "gemini_cli", "kimi_cli"],
        help="Local CLI coding-agent backend.",
    )
    explore.add_argument("--model", "--coder-model", dest="coder_model", default="")
    explore.add_argument("--coder-binary", default="")
    explore.add_argument(
        "--max-rows", type=int, default=2000,
        help="Most rows the host loads (for a held-out split, or for a backend "
             "without file access). Rows beyond it are dropped, with a warning "
             "that says how many (default 2000).",
    )
    explore.add_argument("--max-files", type=int, default=200)
    explore.add_argument("--include-tool-calls", action="store_true")
    explore.add_argument("--timeout-sec", type=int, default=120)
    explore.add_argument("--max-attempts", type=int, default=2)
    explore.add_argument("--serve-report", action="store_true",
                         help="Open the generated static HTML report in a browser when done.")
    explore.add_argument(
        "--skill", action="append", default=[], metavar="DIR",
        help="Agent-Skill directory (with SKILL.md) to style agent-authored "
             "figures (e.g. nature-figure). Repeatable. claude/agy/codex backends.",
    )
    explore.add_argument(
        "--allow-skills", action="store_true",
        help="Enable the Skill tool so ~/.claude/skills are usable too "
             "(implied by --skill).",
    )
    explore.add_argument(
        "--no-skills", dest="use_bundled_skills", action="store_false", default=True,
        help="Do not apply the package's bundled skills (e.g. nature-figure).",
    )
    explore.add_argument(
        "--no-hypotheses", dest="propose_hypotheses", action="store_false", default=True,
        help="Skip M3 (falsifiable hypotheses proposed from the M2 takeaways). "
             "Runs by default after a successful explore.",
    )
    explore.add_argument(
        "--holdout-frac", type=float, default=0.0,
        help="Fraction of rows to hold out BEFORE exploration (outcome-"
             "stratified, deterministic). 0 disables (default).",
    )
    explore.add_argument(
        "--holdout-confirm", action="store_true",
        help="After exploring, re-test the frozen recipes + hypotheses on the "
             "held-out rows (writes confirm_report.json beside the report). "
             "Requires --holdout-frac > 0.",
    )
    explore.add_argument("--holdout-seed", type=int, default=0,
                         help="Seed for the held-out split (default 0).")
    explore.add_argument(
        "--judge-backend", default="same",
        choices=["same", "claude", "antigravity", "codex", "claude_code", "opencode",
                 "gemini_cli", "kimi_cli"],
        help="Backend of the judge grading each hypothesis against the held-out "
             "table (only with --holdout-confirm). 'same' (default) follows "
             "--backend. A judge that is also the proposer is flagged in the report.",
    )
    explore.add_argument(
        "--judge-model", default="",
        help="Model of that judge. Default: claude-opus-4-8 on a Claude backend, "
             "otherwise the model given with --model, otherwise the backend's own default.",
    )
    explore.add_argument(
        "--keep-sandbox", action="store_true",
        help="Keep the temporary working directory (it holds a copy of the data) "
             "instead of deleting it once the artifacts are in --out.",
    )
    explore.add_argument("--progress-path", default="",
                         help="Append durable workbench progress events to this JSONL path.")
    explore.add_argument(
        "--no-narrate", dest="narrate", action="store_false", default=True,
        help="Do not print live per-stage narration (M2/M3/... lines) to the terminal.",
    )
    explore.add_argument("--thread-id", default="", help=argparse.SUPPRESS)
    explore.add_argument("--turn-id", default="", help=argparse.SUPPRESS)
    explore.set_defaults(handler=_explore)


def _explore(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.path:
        parser.error("evalrx explore requires a results path")
    from evalrx.analysis.narration import MultiSink, TerminalNarrator

    event_sink = None
    if args.progress_path:
        from evalrx.analysis.workbench import EventSink

        event_sink = EventSink(
            args.progress_path,
            thread_id=args.thread_id or "standalone",
            turn_id=args.turn_id or "explore",
        )
        event_sink.emit("job", "started", "Analysis worker started")
    # "job" bookkeeping above/below stays workbench-only (event_sink), not
    # narrated -- it wraps the whole process rather than one M-stage.
    progress_sink = MultiSink(TerminalNarrator() if args.narrate else None, event_sink) or None
    data_card: dict[str, str] = {}
    if args.data_card:
        from evalrx.analysis.explore_run import load_data_card

        try:
            data_card = load_data_card(args.data_card)
        except (OSError, ValueError) as exc:
            parser.error(f"--data-card: {exc}")
    for key, value in (("unit", args.row_unit), ("extraction", args.row_extraction),
                       ("threshold", args.outcome_threshold),
                       ("aggregation", args.deployment_aggregation)):
        if value:
            data_card[key] = value
    code = run_explore(
        args.path,
        question=args.question,
        out=args.out,
        coder_provider=args.coder_provider,
        coder_model=args.coder_model,
        coder_binary=args.coder_binary,
        max_rows=args.max_rows,
        max_files=args.max_files,
        include_tool_calls=args.include_tool_calls,
        timeout_sec=args.timeout_sec,
        max_attempts=args.max_attempts,
        open_report=args.serve_report,
        skills=args.skill,
        allow_skills=args.allow_skills,
        use_bundled_skills=args.use_bundled_skills,
        outcome_col=args.outcome_col,
        propose_hypotheses=args.propose_hypotheses,
        holdout_frac=args.holdout_frac,
        holdout_seed=args.holdout_seed,
        holdout_confirm=args.holdout_confirm,
        judge_model=args.judge_model,
        progress_sink=progress_sink,
        group_col=args.group_col,
        time_col=args.time_col,
        text_col=args.text_col,
        data_card=data_card or None,
        judge_backend=args.judge_backend,
        keep_sandbox=args.keep_sandbox,
    )
    if event_sink is not None:
        event_sink.emit(
            "job", "completed" if code == 0 else "failed",
            "Analysis worker completed" if code == 0 else "Analysis worker failed",
        )
    return code


def _add_run_codebase(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run_codebase = sub.add_parser(
        "run-codebase",
        help="Run a user's evaluation codebase, then explore the results it produces.",
        description="A CLI coding agent runs the codebase at PATH inside an isolated copy, "
                    "harvests its per-case records (a records.json/.jsonl output contract), "
                    "and runs `evalrx explore` (M2+M3) over them.",
    )
    run_codebase.add_argument("path", help="Directory containing the codebase to run.")
    run_codebase.add_argument(
        "-q", "--question",
        default="Explore this dataset and surface the patterns that matter.",
        help="Natural-language analysis question, also given to the run agent as task context.",
    )
    run_codebase.add_argument(
        "--outcome-col", default=None,
        help="Name of the target/outcome column, if any (e.g. 'label'). Omit to auto-detect.",
    )
    run_codebase.add_argument("--out", default="evalrx_run_codebase_output",
                              help="Output directory for workspace/records/report/figures/tables.")
    run_codebase.add_argument(
        "--backend", "--coder-provider", dest="coder_provider", default="claude_code",
        choices=["antigravity", "codex", "claude_code", "opencode", "gemini_cli", "kimi_cli"],
        help="Local CLI coding-agent backend used both to run the codebase and to explore it.",
    )
    run_codebase.add_argument("--model", "--coder-model", dest="coder_model", default="")
    run_codebase.add_argument("--coder-binary", default="")
    run_codebase.add_argument("--records-name", default=None,
                              help="Output-contract filename the run agent must write "
                                   "(default: records.json).")
    run_codebase.add_argument("--timeout-sec", type=int, default=1200)
    run_codebase.add_argument("--max-attempts", type=int, default=2)
    run_codebase.add_argument(
        "--no-explore", dest="analyze", action="store_false", default=True,
        help="Only run the codebase and harvest records; skip the explore (M2+M3) step.",
    )
    run_codebase.add_argument("--serve-report", action="store_true",
                              help="Open the generated static HTML report in a browser when done.")
    run_codebase.add_argument(
        "--no-narrate", dest="narrate", action="store_false", default=True,
        help="Do not print live per-stage narration (run/M2/M3/... lines) to the terminal.",
    )
    run_codebase.set_defaults(handler=_run_codebase)


def _run_codebase(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.analysis.explorer import RECORDS_FILENAME
    from evalrx.analysis.narration import TerminalNarrator

    return run_codebase_cli(
        args.path,
        out=args.out,
        coder_provider=args.coder_provider,
        coder_model=args.coder_model,
        coder_binary=args.coder_binary,
        outcome_col=args.outcome_col,
        records_name=args.records_name or RECORDS_FILENAME,
        timeout_sec=args.timeout_sec,
        max_attempts=args.max_attempts,
        question=args.question,
        analyze=args.analyze,
        open_report=args.serve_report,
        progress_sink=TerminalNarrator() if args.narrate else None,
    )


def _add_serve(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    serve = sub.add_parser(
        "serve",
        help="Publish (if needed) and serve the dynamic completed-run UI.",
        description="Generate (if needed) ReportData and serve the agent-composed React UI backed by Langfuse or a local run cache.",
    )
    serve.add_argument("run_dir", nargs="?", default=None, help="Run directory. Omit to start empty and drop a zipped run on the page.")
    serve.add_argument("--port", type=int, default=8501, help="Loopback port (default: 8501).")
    serve.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically.")
    serve.add_argument("--source", choices=["auto", "local", "langfuse"], default="auto", help="Run data source (default: Langfuse when --trace-id is set, otherwise local).")
    serve.add_argument("--trace-id", default=None, help="Langfuse trace id (required for --source langfuse).")
    serve.add_argument("--runs-root", default=None, help="Where the runs panel looks for other experiments (default: run_dir's parent, or the current directory).")
    serve.set_defaults(handler=_serve)


def _serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        source_dir = _resolve_report_source(args.source, args.trace_id, args.run_dir)
    except (ImportError, LookupError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    from evalrx.reporting.server import serve_dynamic_report

    try:
        return serve_dynamic_report(
            source_dir, port=args.port, open_browser=not args.no_browser, runs_root=args.runs_root,
        )
    except ImportError as exc:  # the [ui] extra is not installed
        parser.error(str(exc))


def _add_report(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    report_cmd = sub.add_parser(
        "report",
        help="Explicitly export a portable self-contained HTML snapshot.",
        description="Uses the same React/json-render layout as `serve`; the dynamic UI remains the primary experience.",
    )
    report_cmd.add_argument("run_dir", nargs="?", default="outputs", help="Run directory holding run.json/M1..M5, or logs/")
    report_cmd.add_argument("--out", "-o", default=None, help="Output HTML path (default: <run_dir>/report.html).")
    report_cmd.add_argument("--no-audio", action="store_true", help="Skip audio transcoding.")
    report_cmd.add_argument("--embed-media", choices=["representative", "all", "none"], default="representative", help="Media to inline in the portable export (default: representative).")
    report_cmd.add_argument("--audio-bitrate", default="48k", help="Transcode inlined lossless audio to mono MP3 at this bitrate via ffmpeg (default: 48k; 'none' = inline the original bytes).")
    report_cmd.add_argument("--source", choices=["local", "langfuse"], default="local", help="Run data source.")
    report_cmd.add_argument("--trace-id", default=None, help="Langfuse trace id (required for --source langfuse).")
    report_cmd.set_defaults(handler=_report)


def _report(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.reporting.static_export import export_static_report

    try:
        source_dir = _resolve_report_source(args.source, args.trace_id, args.run_dir)
    except (ImportError, LookupError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    export_static_report(
        run_dir=source_dir,
        out_path=args.out,
        embed_media="none" if args.no_audio else args.embed_media,
        audio_bitrate=None if str(getattr(args, "audio_bitrate", "48k")).lower() == "none" else args.audio_bitrate,
    )
    return 0


def _add_publish_report(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    publish_cmd = sub.add_parser(
        "publish-report",
        help="Compile and cache ReportData plus a validated json-render layout.",
    )
    publish_cmd.add_argument("run_dir", nargs="?", default="outputs", help="Completed run directory.")
    publish_cmd.add_argument("--source", choices=["auto", "local", "langfuse"], default="auto")
    publish_cmd.add_argument("--trace-id", default=None)
    publish_cmd.set_defaults(handler=_publish_report)


def _publish_report(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.reporting.dynamic import publish_report

    try:
        source_dir = _resolve_report_source(args.source, args.trace_id, args.run_dir)
        published = publish_report(source_dir)
    except (ImportError, LookupError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Published report data: {published.data_path}")
    print(f"Published report layout: {published.spec_path} ({published.generated_by})")
    return 0


def _add_export_langfuse(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    langfuse_cmd = sub.add_parser(
        "export-langfuse",
        help="Export a diagnostic run to Langfuse trace JSON format or sync live.",
        description="Map an EvalRX run (M1-M4, fixes, scores) to Langfuse Traces, Spans, and Scores.",
    )
    langfuse_cmd.add_argument("run_dir", nargs="?", default="outputs", help="Run directory.")
    langfuse_cmd.add_argument("--out", "-o", default=None, help="Output JSON path.")
    langfuse_cmd.add_argument("--sync", action="store_true", help="Sync live to Langfuse server.")
    langfuse_cmd.set_defaults(handler=_export_langfuse)


def _export_langfuse(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.observability import export_to_langfuse_bundle, sync_to_langfuse_live

    if args.sync:
        return 0 if sync_to_langfuse_live(args.run_dir) else 1
    out_p = args.out or (Path(args.run_dir) / "langfuse_trace.json")
    export_to_langfuse_bundle(args.run_dir, out_p)
    return 0


def _add_backfill_langfuse(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    backfill_langfuse = sub.add_parser(
        "backfill-langfuse",
        help="Queue an existing run (run.json/M1..M5) for reliable Langfuse ingestion.",
    )
    backfill_langfuse.add_argument("run_dir", help="Run directory holding run.json/M1..M5, or logs/.")
    backfill_langfuse.add_argument("--dry-run", action="store_true", help="Inspect the run without writing an outbox.")
    backfill_langfuse.set_defaults(handler=_backfill_langfuse)


def _backfill_langfuse(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from evalrx.observability import backfill_run_to_langfuse

    summary = backfill_run_to_langfuse(args.run_dir, dry_run=args.dry_run)
    print(
        "Langfuse backfill: "
        f"trace={summary['trace_id']} events={summary['events']} "
        f"published={summary['published']} pending={summary['pending']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evalrx",
        description="EvalRX command-line interface.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print evalrx' internal stage-by-stage narration "
             "(evalrx.enable_console_logging()) to stdout. Applies to any subcommand.",
    )
    sub = parser.add_subparsers(dest="command")
    for add_command in (
        _add_run, _add_demo, _add_explore, _add_run_codebase, _add_serve, _add_report,
        _add_publish_report, _add_export_langfuse, _add_backfill_langfuse,
    ):
        add_command(sub)

    args = parser.parse_args(argv)
    if args.verbose:
        from evalrx.logging_utils import enable_console_logging

        enable_console_logging()
    if args.command is None:
        parser.print_help()
        return 0
    return args.handler(args, parser)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
