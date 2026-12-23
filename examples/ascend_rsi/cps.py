# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CPS reference adapted from verl-omni, Copyright 2026 Bytedance Ltd. and/or its affiliates.
# See README.md for the source revision and scope.

"""Fixed actor-replay reference and synthetic correctness probes."""

import math

import torch

from kda.harness.verify import make_verify_fn

CLIP = 1e-4
TIMED_SHAPE = (2, 4096, 128)


def reference(x, velocity, recorded, sigma, prev, sin_noise):
    std = prev * sin_noise
    original = x - sigma * velocity
    noise = x + velocity * (1 - sigma)
    mean = original * (1 - prev) + noise * torch.sqrt(prev**2 - std**2)
    logp = -((recorded.detach() - mean) ** 2)
    return mean, logp.mean(dim=(1, 2))


def probe(device, shape, seed, level):
    """Simulate a rollout, BF16 trajectory storage and a small actor update."""
    rng = torch.Generator().manual_seed(seed)

    def rand():
        return torch.randn(shape, generator=rng, dtype=torch.float32).to(device)

    x, velocity = rand(), rand()
    sigma = torch.linspace(0.95, 0.25, shape[0]).view(-1, 1, 1).to(device)
    prev = sigma - 0.1
    sin_noise = math.sin(level * math.pi / 2)
    with torch.no_grad():
        mean, _ = reference(x, velocity, x, sigma, prev, sin_noise)
        sampled = mean + (prev * sin_noise) * rand()
        old_logp = (-((sampled - mean) ** 2)).mean((1, 2))
        recorded = sampled.bfloat16().float()
        actor = velocity + 0.01 * rand()
    return (x, actor.requires_grad_(), recorded, sigma, prev, sin_noise), old_logp


def step(replay, inputs):
    mean, logp = replay(*inputs)
    (grad,) = torch.autograd.grad(logp.sum(), inputs[1])
    return mean.detach(), logp.detach(), grad


def outputs(replay, inputs, old_logp):
    mean, logp, grad = step(replay, inputs)
    ratio = torch.exp(logp - old_logp)
    return mean, logp, grad, ratio, ratio - 1 > CLIP, 1 - ratio > CLIP


verify = make_verify_fn(
    output_names=("mean", "logp", "grad", "ratio", "clip_high", "clip_low"),
    atol=1e-6,
    rtol=1e-5,
    max_rel_l2=1e-4,
    scale_atol_by_rms=False,
)


def check(replay, device):
    for case, shape, seed, level in (
        ("deterministic", (1, 17, 13), 17, 0.0),
        ("clip", (4, 127, 64), 23, 0.8),
        ("timed", TIMED_SHAPE, 41, 0.8),
    ):
        inputs, old_logp = probe(device, shape, seed, level)
        if case == "clip":
            # Probe both sides of each clip boundary, not just ratios near one.
            _, logp, _ = step(reference, inputs)
            old_logp = logp - logp.new_tensor([-1.01, -0.99, 0.99, 1.01]) * CLIP
        expected = outputs(reference, inputs, old_logp)
        snapshots = [t.detach().clone() for t in inputs[:-1]]
        got = outputs(replay, inputs, old_logp)
        if not all(
            torch.equal(t, s) for t, s in zip(inputs[:-1], snapshots, strict=True)
        ):
            return f"{case}: modified input"
        if not all(torch.isfinite(t).all().item() for t in got[:4]):
            return f"{case}: non-finite output"
        ok, _, _, _, note = verify(got, expected, entry={})
        if not ok:
            return f"{case}: {note}"
    return None
