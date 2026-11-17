"""Global-norm clip and AdamW on the device, for the gradients that a TrainStep leaves in `grads`.

The update is ManualAdamW of train/optim.py with the clip of torch's clip_grad_norm_ folded into
the gradient scale. No gradient or parameter crosses to the host: the norm takes one small
partial sum per workgroup of each parameter, about 10 KB for run F, and the rest stays in place.
"""
from __future__ import annotations

import math

import numpy as np

from .trainops import record, sumsq_groups
from .trainstep import TrainStep

# The same guard as torch's clip_grad_norm_, so a zero gradient does not divide by zero.
CLIP_EPS = 1e-6


def _number(name: str, value, ok, why: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={value!r} must be {why}") from None
    if not (math.isfinite(x) and ok(x)):
        raise ValueError(f"{name}={value!r} must be {why}")
    return x


class DeviceAdamW:
    """`step(lr, clip)` clips the gradients of `step.grads` to the norm `clip` and updates `step.params`.

    The moments `m` and `v` live on the device, one float32 buffer per parameter, zero at the start.
    `t` counts the steps. Weight decay applies to the parameters with ndim >= 2, as
    train/model.py param_groups does. Everything is validated before a buffer exists.

    Each `norm()` and each `step()` submits one command buffer. The norm one is recorded once. The
    update one is recorded again by every step, because lr, the clip scale and the bias corrections
    are push constants and change each time.
    """

    def __init__(self, step: TrainStep, weight_decay: float, betas: tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8):
        if not isinstance(step, TrainStep):
            raise ValueError(f"step must be a TrainStep, got {type(step).__name__}")
        self.weight_decay = _number("weight_decay", weight_decay, lambda x: x >= 0, "a finite number, at least 0")
        try:
            b1, b2 = betas
        except (TypeError, ValueError):
            raise ValueError(f"betas={betas!r} must be two numbers") from None
        self.betas = (_number("beta1", b1, lambda x: 0 <= x < 1, "in [0, 1)"),
                      _number("beta2", b2, lambda x: 0 <= x < 1, "in [0, 1)"))
        self.eps = _number("eps", eps, lambda x: x > 0, "a finite number above 0")

        ctx = step.ctx
        self.model, self.t = step, 0
        self.names = list(step.params)
        self.sizes = {n: math.prod(s) for n, s in step.shapes.items()}
        self.m = {n: ctx.zeros(4 * k) for n, k in self.sizes.items()}
        self.v = {n: ctx.zeros(4 * k) for n, k in self.sizes.items()}
        self.nbytes = sum(b.nbytes for b in (*self.m.values(), *self.v.values()))
        self._groups = {n: sumsq_groups(k) for n, k in self.sizes.items()}
        self._partial = {n: ctx.buffer(4 * g) for n, g in self._groups.items()}
        self._slots = sum(self._groups.values())
        self._host = ctx.buffer(4 * self._slots, host=True)
        self._norm_cmd = self._record_norm()
        self._update_cmd = ctx.cmd()

    def _record_norm(self):
        cmd = self.model.ctx.cmd().begin()
        for n in self.names:
            record(cmd, "sumsq", [self.model.grads[n], self._partial[n]], {"n": self.sizes[n]})
        at = 0
        for n in self.names:
            cmd.copy_to_host(self._partial[n], self._host, 4 * self._groups[n], 0, at)
            at += 4 * self._groups[n]
        return cmd.end()

    def norm(self) -> float:
        """The L2 norm of every gradient together. The partial sums are added in float64."""
        self._norm_cmd.submit()
        sums = self._host.read(np.float32, self._slots)
        return math.sqrt(float(sums.astype(np.float64).sum()))

    def step(self, lr: float, clip: float) -> float:
        """Clips to `clip`, applies one AdamW step with learning rate `lr`, and returns the norm before the clip."""
        lr = _number("lr", lr, lambda x: x >= 0, "a finite number, at least 0")
        clip = _number("clip", clip, lambda x: x > 0, "a finite number above 0")
        norm = self.norm()
        if not math.isfinite(norm):
            raise FloatingPointError(f"the gradient norm is {norm}, no parameter was changed")
        scale = min(1.0, clip / (norm + CLIP_EPS))
        t = self.t + 1
        (b1, b2), md = self.betas, self.model
        c1, c2 = 1 - b1 ** t, 1 - b2 ** t
        cmd = self._update_cmd.begin()
        for n in self.names:
            wd = self.weight_decay if len(md.shapes[n]) >= 2 else 0.0
            record(cmd, "adamw", [md.params[n], md.grads[n], self.m[n], self.v[n]],
                   {"n": self.sizes[n], "lr": lr, "wd": wd, "scale": scale, "b1": b1, "b2": b2,
                    "c1": c1, "c2": c2, "eps": self.eps})
        cmd.end().submit()
        self.t = t
        return norm
