# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import torch

from examples.ascend_rsi import candidates, cps, run


def test_cpu_only_verifies(capsys):
    assert run.cpu_smoke() == 0
    events = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(events) == 2 ** len(candidates.SWITCHES) - 1
    assert all(e["status"] == "verified" and "aba_ms" not in e for e in events)


def test_wrong_backward_is_rejected():
    def bad(*inputs):
        mean, logp = cps.reference(*inputs)
        return mean, logp.detach() + 0 * logp

    assert "grad" in cps.check(bad, "cpu")


def test_small_logp_error_that_changes_clip_decision_is_rejected():
    def bad(*inputs):
        mean, logp = cps.reference(*inputs)
        # Below the relative tolerance, but enough to cross the lower boundary.
        return mean, torch.where(logp < -0.4, logp + 1.5e-6, logp)

    assert "clip_low" in cps.check(bad, "cpu")


def test_failed_checks_never_reach_timing(monkeypatch):
    events = []
    monkeypatch.setattr(run, "emit", lambda **event: events.append(event))
    monkeypatch.setattr(cps, "check", lambda *args: "wrong logp")
    run.search("cpu")
    assert len(events) == len(candidates.SWITCHES) + 1
    assert all(e["status"] == "incorrect" for e in events[:-1])
    assert events[-1]["selected"] == []


def test_noise_or_drift_does_not_win():
    assert not run.wins([[10, 9.9, 10]] * 5)
    assert not run.wins([[10, 9, 8]] * 5)
    assert not run.wins([[10, 8, 10]] * 3 + [[10, 11, 10]] * 2)
    assert run.wins([[10, 8, 10]] * 4 + [[10, 11, 10]])


def test_winner_becomes_parent_but_must_beat_original_again(monkeypatch):
    events = []
    monkeypatch.setattr(run, "emit", lambda **event: events.append(event))
    monkeypatch.setattr(candidates, "SWITCHES", ("factor", "late_neg"))
    monkeypatch.setattr(cps, "check", lambda *args: None)
    samples = iter((8, 8, 11, 11))
    monkeypatch.setattr(run, "measure", lambda *args: [[10, next(samples), 10]] * 5)
    run.search("cpu")
    assert events[1]["parent"] == ["factor"]
    assert events[1]["candidate"] == ["factor", "late_neg"]
    assert events[-2]["status"] == "recheck"
    assert events[-1] == {"status": "done", "selected": []}
