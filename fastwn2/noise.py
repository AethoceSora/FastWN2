"""Partitionable Threefry2x32 keys used by the WeatherNext v0.3.0 rollout."""

import numpy as np
import torch

_MASK = (1 << 32) - 1


def threefry(key, high, low):
    keys = [int(key[0]), int(key[1]), int(key[0]) ^ int(key[1]) ^ 0x1BD11BDA]
    rotations = (13, 15, 26, 6, 17, 29, 16, 24)
    x = np.asarray(high, dtype=np.uint64) + keys[0]
    y = np.asarray(low, dtype=np.uint64) + keys[1]
    for i in range(20):
        rotation = rotations[i % 8]
        x = (x + y) & _MASK
        y = (((y << rotation) | ((y & _MASK) >> (32 - rotation))) ^ x) & _MASK
        if (i + 1) % 4 == 0:
            inject = (i + 1) // 4
            x = (x + keys[inject % 3]) & _MASK
            y = (y + keys[(inject + 1) % 3] + inject) & _MASK
    return x, y


def member_key(seed, member):
    # The release uses JAX with x64 disabled: PRNGKey keeps the low 32 bits.
    return threefry((0, seed & _MASK), 0, member & _MASK)


def step_noise(key, batch_size=1):
    """Return the next rollout key and one 32-dimensional noise vector per batch item."""
    carry = threefry(key, 0, 0)
    step = threefry(key, 0, 1)
    normal_key = threefry(step, 0, 1)
    hi, lo = threefry(normal_key, 0, np.arange(batch_size * 32, dtype=np.uint64))
    bits = ((hi ^ lo).astype(np.uint32) >> 9) | np.uint32(0x3F800000)
    uniform = torch.from_numpy(bits.view(np.float32) - 1)
    lower = float(np.nextafter(np.float32(-1), np.float32(0)))
    centered = torch.clamp_min(uniform * (1 - lower) + lower, lower)
    return carry, (torch.erfinv(centered) * np.sqrt(2.0).item()).reshape(batch_size, 32)
