"""Sparse, non-uniform evaluation schedule in optimizer steps.

Grammar: comma-separated phases ``<every>x<until>``; the last phase may omit ``x<until>`` and then runs to the
end. ``"2x30,5x100,10x200,25"`` evaluates every 2 steps up to 30, every 5 up to 100, every 10 up to 200 and every
25 afterwards. A bare integer ``"10"`` means "every 10". Step 0 (the initial model) and ``total_steps`` (the final
model) are always evaluation points. A closed last phase keeps its cadence after its ``until``.

A trailing ``@<period>`` repeats the inner spec every ``period`` steps: ``"2x30,10@150"`` evaluates
0, 2, ..., 30, 40, ..., 150, 152, ..., 180, 190, ... Multiples of the period are always evaluation points.

``steps_covered(step)`` is the distance to the previous evaluation point (0 for step 0); summed over all
evaluation points it gives ``total_steps``. GGW is counted in these units.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

Phase = Tuple[Optional[int], int]  # (until_step or None for open-ended, every)

_PHASE = re.compile(r"^\s*(\d+)\s*(?:x\s*(\d+))?\s*$")


class EvalSchedule:
    def __init__(self, phases: Sequence[Phase], total_steps: Optional[int] = None,
                 period: Optional[int] = None) -> None:
        cleaned: List[Phase] = []
        prev_until = 0
        for i, (until, every) in enumerate(phases):
            every = int(every)
            if every < 1:
                raise ValueError(f"phase {i}: every must be >= 1, got {every}")
            if until is not None:
                until = int(until)
                if until <= prev_until:
                    raise ValueError(f"phase {i}: until={until} must exceed the previous until={prev_until}")
                prev_until = until
            elif i != len(phases) - 1:
                raise ValueError("only the last phase may be open-ended")
            cleaned.append((until, every))
        if not cleaned:
            raise ValueError("a schedule needs at least one phase")
        if cleaned[-1][0] is not None:
            cleaned.append((None, cleaned[-1][1]))
        self.phases: List[Phase] = cleaned
        self.total_steps = int(total_steps) if total_steps is not None else None
        if self.total_steps is not None and self.total_steps < 0:
            raise ValueError("total_steps must be >= 0")
        if period is not None and int(period) < 1:
            raise ValueError(f"period must be >= 1, got {period}")
        self.period = int(period) if period is not None else None

    @classmethod
    def parse(cls, spec: str, total_steps: Optional[int] = None) -> "EvalSchedule":
        text, period = str(spec), None
        if "@" in text:
            text, raw = text.rsplit("@", 1)
            if not raw.strip().isdigit() or int(raw) < 1:
                raise ValueError(f"bad schedule period {raw!r}; expected a positive integer")
            period = int(raw)
        phases: List[Phase] = []
        for token in text.split(","):
            if not token.strip():
                continue
            found = _PHASE.match(token)
            if not found:
                raise ValueError(f"bad schedule phase {token!r}; expected '<every>x<until>' or '<every>'")
            every, until = int(found.group(1)), found.group(2)
            phases.append((int(until) if until is not None else None, every))
        return cls(phases, total_steps, period)

    def spec(self) -> str:
        base = ",".join(f"{every}x{until}" if until is not None else str(every) for until, every in self.phases)
        return f"{base}@{self.period}" if self.period else base

    def _every_at(self, step: int) -> int:
        for until, every in self.phases:
            if until is None or step <= until:
                return every
        return self.phases[-1][1]

    def should_eval(self, step: int) -> bool:
        step = int(step)
        if step < 0:
            return False
        if step == 0:
            return True
        if self.total_steps is not None:
            if step == self.total_steps:
                return True
            if step > self.total_steps:
                return False
        if self.period:
            local = step % self.period
            return local == 0 or local % self._every_at(local) == 0
        return step % self._every_at(step) == 0

    def previous_eval_step(self, step: int) -> Optional[int]:
        """The evaluation point strictly before ``step`` (``None`` for step 0)."""
        for candidate in range(int(step) - 1, -1, -1):
            if self.should_eval(candidate):
                return candidate
        return None

    def steps_covered(self, step: int) -> int:
        previous = self.previous_eval_step(step)
        return 0 if previous is None else int(step) - previous

    def eval_steps(self) -> List[int]:
        if self.total_steps is None:
            raise ValueError("eval_steps() needs total_steps")
        return [s for s in range(self.total_steps + 1) if self.should_eval(s)]


__all__ = ["EvalSchedule"]
