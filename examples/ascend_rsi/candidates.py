# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed PyTorch rewrites; each switch can be toggled independently."""

import torch

SWITCHES = ("factor", "addcmul", "late_neg")


def build(switches):
    factor = "factor" in switches
    addcmul = "addcmul" in switches
    late_neg = "late_neg" in switches

    def replay(x, velocity, recorded, sigma, prev, sin_noise):
        weight = torch.sqrt(prev**2 - (prev * sin_noise) ** 2)
        if factor:
            # Collect coefficients before broadcasting over tokens and channels.
            base = x * (1 - prev + weight)
            left = velocity
            right = (1 - sigma) * weight - sigma * (1 - prev)
        else:
            base = (x - sigma * velocity) * (1 - prev)
            left = x + velocity * (1 - sigma)
            right = weight
        mean = torch.addcmul(base, left, right) if addcmul else base + left * right
        square = (recorded.detach() - mean) ** 2
        logp = -square.mean((1, 2)) if late_neg else (-square).mean((1, 2))
        return mean, logp

    return replay
