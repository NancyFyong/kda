# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-card hill climbing for CPS actor replay. CPU is verification only."""

import argparse
import itertools
import json
import time

import torch

from kda.gpu_locks import try_lock_card, unlock_card

from . import candidates, cps


def emit(**event):
    print(json.dumps(event, allow_nan=False), flush=True)


def block_ms(replay, inputs, repeats=20):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        cps.step(replay, inputs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000 / repeats


def measure(parent, candidate, inputs):
    for replay in (parent, candidate):
        block_ms(replay, inputs, repeats=10)
    return [
        [block_ms(fn, inputs) for fn in (parent, candidate, parent)] for _ in range(5)
    ]


def wins(triples):
    # Beat the faster bracketing measurement by at least 3% in four blocks.
    return sum(0 < b <= 0.97 * min(a1, a2) for a1, b, a2 in triples) >= 4


def search(device):
    inputs, _ = cps.probe(device, cps.TIMED_SHAPE, 41, 0.8)
    best = frozenset()
    parent = cps.reference
    seen = {best}
    while True:
        neighbors = (best ^ {flag} for flag in candidates.SWITCHES)
        trial = next((flags for flags in neighbors if flags not in seen), None)
        if trial is None:
            break
        seen.add(trial)
        candidate = candidates.build(trial)
        event = {"parent": sorted(best), "candidate": sorted(trial)}
        error = cps.check(candidate, device)
        if error:
            emit(**event, status="incorrect", reason=error)
            continue
        triples = measure(parent, candidate, inputs)
        accepted = wins(triples)
        emit(**event, status="promote" if accepted else "keep", aba_ms=triples)
        if accepted:
            best, parent = trial, candidate

    if best:
        # Reconfirm against the original, not a chain of relative speedups.
        triples = measure(cps.reference, parent, inputs)
        emit(status="recheck", candidate=sorted(best), aba_ms=triples)
        if not wins(triples):
            best = frozenset()
    emit(status="done", selected=sorted(best))


def cpu_smoke():
    failures = 0
    for size in range(1, len(candidates.SWITCHES) + 1):
        for flags in itertools.combinations(candidates.SWITCHES, size):
            error = cps.check(candidates.build(flags), "cpu")
            failures += int(error is not None)
            emit(
                candidate=flags,
                status="incorrect" if error else "verified",
                reason=error,
            )
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "npu"))
    args = parser.parse_args()
    if args.device == "cpu":
        return cpu_smoke()

    try:
        import torch_npu
    except ImportError as exc:
        raise SystemExit(
            f"NPU mode needs a working torch_npu installation: {exc}"
        ) from exc
    if not torch.npu.is_available():
        raise SystemExit("No Ascend NPU available; refusing to time on CPU.")
    lock = try_lock_card("npu-0")
    if lock is None:
        raise SystemExit("Another RSI run holds the NPU lock.")
    try:
        torch.npu.set_device(0)
        emit(
            status="start",
            device=torch.npu.get_device_name(0),
            torch=torch.__version__,
            torch_npu=torch_npu.__version__,
            shape=cps.TIMED_SHAPE,
        )
        search("npu:0")
    finally:
        unlock_card(lock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
