"""Global-norm clip and AdamW on the device, for the gradients that a TrainStep leaves in `grads`.

The update is ManualAdamW of train/optim.py with the clip of torch's clip_grad_norm_ folded into
the gradient scale. No gradient or parameter crosses to the host: the norm takes one small
partial sum per workgroup of each parameter, about 10 KB for run F, and the rest stays in place.
"""
from __future__ import annotations

import math

import numpy as np

from .trainops import record, sumsq_groups
from .trainstep import F32_MAX, F32_MIN, TrainStep, _Probe

# The same guard as torch's clip_grad_norm_, so a zero gradient does not divide by zero.
CLIP_EPS = 1e-6
# Placeholders for the push constants of one adamw record. Only n decides the grid.
ADAMW_PROBE = {"lr": 0.0, "wd": 0.0, "scale": 1.0, "b1": 0.0, "b2": 0.0, "c1": 1.0, "c2": 1.0, "eps": 1.0}


def _in_f32(x: float) -> bool:
    return F32_MIN <= x <= F32_MAX


_F32_WHY = f"a number in {F32_MIN:.3g}..{F32_MAX:.3g}"


def _number(name: str, value, ok, why: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={value!r} must be {why}") from None
    if not (math.isfinite(x) and ok(x)):
        raise ValueError(f"{name}={value!r} must be {why}")
    return x


def _check_grids(sizes: dict[str, int], accumulate: bool) -> None:
    """Records each op that a parameter needs into a probe, so a size that an op rejects raises here."""
    probe = _Probe()
    for name, n in sizes.items():
        try:
            record(probe, "sumsq", [None] * 2, {"n": n})
            record(probe, "adamw", [None] * 4, {"n": n, **ADAMW_PROBE})
            if accumulate:
                record(probe, "axpy", [None] * 2, {"n": n, "a": 1.0})
        except ValueError as exc:
            raise ValueError(f"parameter {name!r}: {exc}") from None


class DeviceAdamW:
    """`step(lr, clip)` clips the gradients of `step.grads` to the norm `clip` and updates `step.params`.

    The moments `m` and `v` live on the device, one float32 buffer per parameter, zero at the start.
    `t` counts the steps. Weight decay applies to the parameters with ndim >= 2, as
    train/model.py param_groups does. Everything is validated before a buffer exists, including the
    size of each parameter: one that needs more than 65535 workgroups in an adamw or axpy dispatch
    raises ValueError that names it.

    Each `norm()` and each `step()` submits one command buffer. The norm one is recorded once. The
    update one is recorded again by every step, because lr, the clip scale and the bias corrections
    are push constants and change each time.

    `state_dict()` reads `t`, `m` and `v` to the host. `load_state_dict()` checks them whole, then
    writes them, so a bad state changes nothing.

    With `accumulate=True` the optimizer owns one zero buffer per parameter, the accumulator.
    `accumulate_grads(weight)` adds `weight * step.grads` to it in one submit. `norm()` and `step()`
    then read the accumulator, and `step()` empties it in the same submit as the update. The caller
    sets the weights so that they sum to 1, which makes the accumulator the mean gradient. With
    `accumulate=False` there is no accumulator and nothing else changes.
    """

    def __init__(self, step: TrainStep, weight_decay: float, betas: tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8, accumulate: bool = False):
        if not isinstance(step, TrainStep):
            raise ValueError(f"step must be a TrainStep, got {type(step).__name__}")
        if not isinstance(accumulate, bool):
            raise ValueError(f"accumulate={accumulate!r} must be True or False")
        self.weight_decay = _number("weight_decay", weight_decay, lambda x: x >= 0, "a finite number, at least 0")
        try:
            b1, b2 = betas
        except (TypeError, ValueError):
            raise ValueError(f"betas={betas!r} must be two numbers") from None
        self.betas = (_number("beta1", b1, lambda x: 0 <= x < 1, "in [0, 1)"),
                      _number("beta2", b2, lambda x: 0 <= x < 1, "in [0, 1)"))
        self.eps = _number("eps", eps, _in_f32, _F32_WHY)

        ctx = step.ctx
        self.model, self.t = step, 0
        self.names = list(step.params)
        self.sizes = {n: math.prod(s) for n, s in step.shapes.items()}
        # The moments and the accumulator need no byte check: each is as large as a parameter, and
        # TrainStep has checked those. The partial sums take at most 256 bytes per parameter.
        _check_grids(self.sizes, accumulate)
        self.m = {n: ctx.zeros(4 * k) for n, k in self.sizes.items()}
        self.v = {n: ctx.zeros(4 * k) for n, k in self.sizes.items()}
        self.acc = {n: ctx.zeros(4 * k) for n, k in self.sizes.items()} if accumulate else None
        self._grads = self.acc if accumulate else step.grads
        self.nbytes = sum(b.nbytes for b in (*self.m.values(), *self.v.values(), *(self.acc or {}).values()))
        # Passes added since the last step, and the weight that _acc_cmd was recorded with.
        self._pending, self._acc_weight = 0, None
        self._acc_cmd = ctx.cmd() if accumulate else None
        self._clear_cmd = self._record_clear() if accumulate else None
        self._groups = {n: sumsq_groups(k) for n, k in self.sizes.items()}
        self._partial = {n: ctx.buffer(4 * g) for n, g in self._groups.items()}
        self._slots = sum(self._groups.values())
        self._host = ctx.buffer(4 * self._slots, host=True)
        self._norm_cmd = self._record_norm()
        self._update_cmd = ctx.cmd()

    def _record_norm(self):
        cmd = self.model.ctx.cmd().begin()
        for n in self.names:
            record(cmd, "sumsq", [self._grads[n], self._partial[n]], {"n": self.sizes[n]})
        cmd.transfer_barrier(after=False)
        at = 0
        for n in self.names:
            cmd.copy_buf(self._partial[n], self._host, 4 * self._groups[n], 0, at)
            at += 4 * self._groups[n]
        cmd.transfer_barrier(after=True)
        return cmd.end()

    def _record_clear(self):
        cmd = self.model.ctx.cmd().begin()
        cmd.transfer_barrier(after=False)
        for b in self.acc.values():
            cmd.fill_buf(b, 0)
        cmd.transfer_barrier(after=True)
        return cmd.end()

    def _need_accumulate(self) -> None:
        if self.acc is None:
            raise ValueError("accumulate_grads needs DeviceAdamW(..., accumulate=True)")

    def accumulate_grads(self, weight: float) -> None:
        """Adds `weight * step.grads` to the accumulator in one submit."""
        self._need_accumulate()
        weight = _number("weight", weight, _in_f32, _F32_WHY)
        if weight != self._acc_weight:
            # The weight is a push constant. A run uses one weight, so this records once.
            cmd = self._acc_cmd.begin()
            for n in self.names:
                record(cmd, "axpy", [self.model.grads[n], self.acc[n]], {"n": self.sizes[n], "a": weight})
            cmd.end()
            self._acc_weight = weight
        self._acc_cmd.submit()
        self._pending += 1

    def clear_accumulated(self) -> None:
        """Drops the accumulated gradients. `step()` does this itself after the update."""
        self._need_accumulate()
        self._clear_cmd.submit()
        self._pending = 0

    def norm(self) -> float:
        """The L2 norm of every gradient together. The partial sums are added in float64."""
        self._norm_cmd.submit()
        sums = self._host.read(np.float32, self._slots)
        return math.sqrt(float(sums.astype(np.float64).sum()))

    def step(self, lr: float, clip: float) -> float:
        """Clips to `clip`, applies one AdamW step with learning rate `lr`, and returns the norm before the clip.

        With an accumulator the step needs at least one `accumulate_grads` call (ValueError otherwise)
        and leaves the accumulator empty, also when it raises FloatingPointError.
        """
        lr = _number("lr", lr, lambda x: x >= 0, "a finite number, at least 0")
        clip = _number("clip", clip, lambda x: x > 0, "a finite number above 0")
        t = self.t + 1
        (b1, b2), md = self.betas, self.model
        c1, c2 = 1 - b1 ** t, 1 - b2 ** t
        # The same constants as _adamw folds. A float32 lr can still push them past the float32 range.
        for what, x in (("lr / (1 - beta1 ** t)", lr / c1), ("1 - lr * weight_decay", 1 - lr * self.weight_decay)):
            if abs(x) > F32_MAX:
                raise ValueError(f"{what}={x:.3g} is over the float32 range, lower lr={lr!r}")
        if self.acc is not None and not self._pending:
            raise ValueError("step needs gradients: call accumulate_grads first")
        norm = self.norm()
        if not math.isfinite(norm):
            if self.acc is not None:
                self.clear_accumulated()
            raise FloatingPointError(f"the gradient norm is {norm}, no parameter was changed")
        scale = min(1.0, clip / (norm + CLIP_EPS))
        cmd = self._update_cmd.begin()
        for n in self.names:
            wd = self.weight_decay if len(md.shapes[n]) >= 2 else 0.0
            record(cmd, "adamw", [md.params[n], self._grads[n], self.m[n], self.v[n]],
                   {"n": self.sizes[n], "lr": lr, "wd": wd, "scale": scale, "b1": b1, "b2": b2,
                    "c1": c1, "c2": c2, "eps": self.eps})
        if self.acc is not None:
            # acc += -1 * acc is exactly 0 for a finite acc. It costs no submit, where Buf.fill costs
            # one per parameter. Each thread reads and writes its own element, so the alias is safe.
            cmd.barrier()
            for n in self.names:
                record(cmd, "axpy", [self.acc[n], self.acc[n]], {"n": self.sizes[n], "a": -1.0})
        cmd.end().submit()
        self.t, self._pending = t, 0
        return norm

    def state_dict(self) -> dict:
        """`t` and the moments `m` and `v`, as float32 arrays with the shape of each parameter."""
        if self._pending:
            raise ValueError("gradients are accumulated and not yet stepped; call step or clear_accumulated first")
        shapes = self.model.shapes
        return {"t": self.t,
                **{key: {n: b.read(np.float32, self.sizes[n]).reshape(shapes[n])
                         for n, b in getattr(self, key).items()} for key in ("m", "v")}}

    def load_state_dict(self, sd: dict) -> None:
        """Sets `t`, `m` and `v` from a `state_dict()`. A bad state raises ValueError and changes nothing."""
        if not isinstance(sd, dict) or sd.keys() != {"t", "m", "v"}:
            got = sorted(sd) if isinstance(sd, dict) else type(sd).__name__
            raise ValueError(f"state must be a dict with the keys m, t, v, got {got}")
        t, shapes = sd["t"], self.model.shapes
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t < 0:
            raise ValueError(f"t={t!r} must be an integer, at least 0")
        arrays = {}
        for key in ("m", "v"):
            moments = sd[key]
            if not isinstance(moments, dict):
                raise ValueError(f"{key} must be a dict of arrays, got {type(moments).__name__}")
            missing, extra = shapes.keys() - moments.keys(), moments.keys() - shapes.keys()
            if missing or extra:
                raise ValueError(f"{key} has the wrong names: missing {sorted(missing)}, unknown {sorted(extra)}")
            for n, a in moments.items():
                try:
                    x = np.asarray(a, dtype=np.float32)
                except (TypeError, ValueError):
                    raise ValueError(f"{key}[{n!r}] must hold numbers") from None
                if x.shape != shapes[n]:
                    raise ValueError(f"{key}[{n!r}] is {x.shape}, expected {shapes[n]}")
                arrays[key, n] = x
        for (key, n), x in arrays.items():
            getattr(self, key)[n].write(x)
        self.t = int(t)
