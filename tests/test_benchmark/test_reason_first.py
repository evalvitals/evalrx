"""``--reason-first``: the task variant, its cases, and how Stage 0 marks where outputs ended."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from evalrx.benchmark import run as cli
from evalrx.benchmark import runner
from evalrx.benchmark import tasks as T
from evalrx.benchmark.tasks import chartqa, gsm8k, mmau, pope
from evalrx.core.case import CaseBatch, FailureCase, Inputs


def _manifest(tmp_path, rows):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


ROW = {"id": "q1", "prompt": "Which one? A. red B. blue C. green\nAnswer with only the option letter.",
       "image": None, "audio": None, "answers": ["B"], "task": "multiple_choice_letter", "choices": ["A", "B", "C"]}


def test_the_variant_asks_every_question_reason_first_and_makes_room():
    base = mmau.TASK
    task = T.reason_first(base)
    assert (task.reason_first, task.short_answer, task.max_new_tokens) == (True, False, T.REASON_FIRST_TOKENS)
    assert (task.name, task.kind, task.pinned_m1) == (base.name, base.kind, base.pinned_m1)
    assert task.output_contract == base.output_contract                 # a declared contract is kept
    assert T.reason_first(gsm8k.TASK).output_contract is None           # no contract for free-form answers
    assert T.reason_first(pope.TASKS[0]).output_contract == {"kind": "yes_no"}
    assert T.reason_first(replace(base, max_new_tokens=8192)).max_new_tokens == 8192   # a larger cap is kept
    assert (base.reason_first, base.short_answer) == (False, True)       # the registry's task is untouched


def test_cases_carry_the_instruction_and_their_own_options(tmp_path):
    letters = replace(chartqa.TASK, kind="multiple_choice_letter")
    manifest = _manifest(tmp_path, [ROW])
    (plain,), _ = T.build_cases(letters, manifest)
    assert plain.inputs.prompt == ROW["prompt"]
    assert "prompt_template" not in plain.metadata and "output_contract" not in plain.metadata
    (case,), _ = T.build_cases(T.reason_first(letters), manifest)
    assert case.inputs.prompt == ("First think through the problem step by step, then answer the question. "
                                  + ROW["prompt"])
    assert case.metadata["prompt_template"] == T.REASON_FIRST
    assert case.metadata["output_contract"] == {"kind": "multiple_choice_letter", "choices": ["A", "B", "C"]}
    assert (case.id, case.expected) == (plain.id, plain.expected)


def test_the_flag_derives_the_task_before_the_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(runner, "run", lambda args, task, resolved: seen.update(task=task) or 0)
    argv = ["--modality", "vlm", "--model", "qwen3.5-0.8b-vl", "--dataset", "pope_adversarial"]
    assert cli.main(argv) == 0 and seen["task"] is T.get("pope_adversarial")
    assert cli.main([*argv, "--reason-first"]) == 0
    assert seen["task"].reason_first and seen["task"].max_new_tokens == T.REASON_FIRST_TOKENS
    assert runner.generation_settings(seen["task"], cli.build_parser().parse_args(argv))["max_new_tokens"] == 4096
    named = cli.build_parser().parse_args([*argv, "--max-new-tokens", "1024"])
    assert runner.generation_settings(seen["task"], named)["max_new_tokens"] == 1024   # a named cap wins


class _Words:
    """A tokenizer that counts whitespace-separated words."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def _answered(*outputs):
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt="q"), expected="A", observed=o)
                      for i, o in enumerate(outputs)])


def test_stage0_counts_reason_first_outputs_against_the_cap(monkeypatch):
    args = cli.build_parser().parse_args(["--max-new-tokens", "6"])
    task = T.reason_first(mmau.TASK)
    model = SimpleNamespace(_loaded=(None, SimpleNamespace(tokenizer=_Words())))
    cases = _answered("one two three four", "one two three four five", "one two three four five six")
    extra = runner._mark_finish(task, cases, model, args)
    # a finished output lost its end-of-sequence token: cap - 1 tokens of text is a full cap
    assert [c.metadata["finish_reason"] for c in cases] == ["stop", "length", "length"]
    assert [c.metadata["output_tokens"] for c in cases] == [4, 5, 6]
    assert {c.metadata["finish_reason_source"] for c in cases} == {"token_count"}
    assert extra == {"reason_first": True, "prompt_template": T.REASON_FIRST, "n_at_cap": 2}
    rows = runner._case_labels([_labelled(c) for c in cases])
    assert [(r["finish_reason"], r["output_tokens"]) for r in rows] == [("stop", 4), ("length", 5), ("length", 6)]


def _labelled(case):
    from evalrx.core.case import Label

    case.label = Label.FAIL
    return case


def test_stage0_marks_nothing_it_did_not_measure():
    args = cli.build_parser().parse_args([])
    cases = _answered("B")
    assert runner._mark_finish(mmau.TASK, cases, object(), args) == {}        # terse task: assumed, as before
    assert cases[0].metadata == {"finish_reason": "stop"}
    assert "finish_reason" not in runner._case_labels([_labelled(cases[0])])[0]
    free = _answered("so the total is 18")
    assert runner._mark_finish(gsm8k.TASK, free, object(), args) == {}        # free-form task: the heuristic, as before
    assert free[0].metadata == {}
    api = _answered("so the answer is B")
    assert runner._mark_finish(T.reason_first(mmau.TASK), api, object(), args) == {
        "reason_first": True, "prompt_template": T.REASON_FIRST}             # no tokenizer: not counted
    assert api[0].metadata == {}


@pytest.mark.parametrize("dataset", ["pope_adversarial", "chartqa"])
def test_the_default_task_is_what_it_was(dataset):
    task = T.get(dataset)
    assert not task.reason_first and task.max_new_tokens < 100
