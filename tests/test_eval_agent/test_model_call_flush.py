"""A target-model call is written to ``M1/log.json`` on a timer, not each time.

A 256-case ``pass_lens`` took 1594 s early in a run on TML-d24-varloop / CharXiv
and 4851 s in the held-out pass of the same run, with the same time spent in the
model: by then the document was 120 MB, and every one of the analyzer's 1280
calls rewrote it.
"""
from __future__ import annotations

import json

from evalrx.eval_agent.runlog import logger as logger_module
from evalrx.eval_agent.runlog.logger import RunLogger


def _call(log: RunLogger, i: int) -> None:
    log.log_model_call(cycle=0, analyzer="pass_lens", call_index=i, method="forward",
                       inputs=f"q{i}", kwargs={}, output={"tokens": ["a"]},
                       duration_sec=0.5, error=None, case_id=f"c{i}")


def _on_disk(log: RunLogger) -> int:
    path = log.run_dir / "M1" / "log.json"
    return len(json.loads(path.read_text())["model_calls"]) if path.exists() else 0


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def _logger(tmp_path, monkeypatch, **kwargs) -> "tuple[RunLogger, _Clock]":
    clock = _Clock()
    monkeypatch.setattr(logger_module.time, "monotonic", clock.monotonic)
    return RunLogger(tmp_path / "run", **kwargs), clock


def test_calls_within_the_interval_stay_in_memory_and_the_timer_writes_them(tmp_path, monkeypatch):
    log, clock = _logger(tmp_path, monkeypatch)
    _call(log, 1)
    assert _on_disk(log) == 1                      # the first call of a run is written
    for i in range(2, 6):
        clock.now += 1.0
        _call(log, i)
    assert _on_disk(log) == 1
    assert len(log._stage_docs["M1"]["model_calls"]) == 5      # nothing is dropped meanwhile
    clock.now += logger_module.MODEL_CALL_FLUSH_SEC
    _call(log, 6)
    assert _on_disk(log) == 6


def test_the_next_m1_event_and_close_write_what_is_pending(tmp_path, monkeypatch):
    log, clock = _logger(tmp_path, monkeypatch)
    for i in range(1, 4):
        _call(log, i)
    assert _on_disk(log) == 1
    log.log_probe(0, {})                           # the entry that closes an analyzers' run
    assert _on_disk(log) == 3
    _call(log, 4)
    _call(log, 5)
    assert _on_disk(log) == 3
    log.close()
    assert _on_disk(log) == 5
    _call(log, 6)                                  # a closed logger has no later write to wait for
    assert _on_disk(log) == 6


def test_a_run_that_never_closes_writes_its_last_calls_at_exit(tmp_path, monkeypatch):
    log, _clock = _logger(tmp_path, monkeypatch)
    _call(log, 1)
    _call(log, 2)
    assert _on_disk(log) == 1 and log._m1_unwritten
    log._at_exit()
    assert _on_disk(log) == 2 and not log._m1_unwritten


def test_an_interval_of_zero_writes_every_call(tmp_path, monkeypatch):
    log, _clock = _logger(tmp_path, monkeypatch, model_call_flush_sec=0)
    for i in range(1, 4):
        _call(log, i)
        assert _on_disk(log) == i


def test_a_slow_write_is_spaced_out_further(tmp_path, monkeypatch):
    """At most about a tenth of the time goes into writing, however large the document."""
    log, clock = _logger(tmp_path, monkeypatch)
    real_flush = RunLogger._flush_stage

    def slow_flush(self, stage):                   # a write of the document takes 8 s
        real_flush(self, stage)
        if stage == "M1":
            self._m1_flush_cost = 8.0

    monkeypatch.setattr(RunLogger, "_flush_stage", slow_flush)
    _call(log, 1)
    clock.now += 40.0                              # past the 30 s interval, short of 10 x 8 s
    _call(log, 2)
    assert _on_disk(log) == 1
    clock.now += 41.0
    _call(log, 3)
    assert _on_disk(log) == 3
