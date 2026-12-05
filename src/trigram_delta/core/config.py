"""M4: IndexConfig dataclass (tau, min_compact_entries, auto_compact, cache_text)."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

__all__ = ["IndexConfig"]


@dataclass(frozen=True, slots=True)
class IndexConfig:
    """Engine configuration shared by every engine (DESIGN.md §6 M4).

    Attributes:
        tau: Compaction ratio, with ``0 < tau < 1``. Compaction runs when
            ``buffer_entries >= compaction_threshold(main_entries)``.
        min_compact_entries: Floor on the trigger (≥ 1), so a small index does not compact
            after nearly every edit.
        auto_compact: If False, compaction happens only when ``compact()`` is called.
        cache_text: If True, the line store caches each file's joined text (DESIGN.md §6 M3).
    """

    tau: float = 0.10
    min_compact_entries: int = 64
    auto_compact: bool = True
    cache_text: bool = True
    # Exact rational form of tau, so the threshold has no floating-point rounding error
    # (0.1 * 30 == 3.0000000000000004 in floating point).
    _tau_num: int = field(init=False, repr=False, compare=False)
    _tau_den: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.tau, bool) or not isinstance(self.tau, (int, float)):
            raise TypeError(f"tau must be a number, got {type(self.tau).__name__}")
        if not 0 < self.tau < 1:
            raise ValueError(f"tau must satisfy 0 < tau < 1, got {self.tau}")
        if isinstance(self.min_compact_entries, bool) or not isinstance(
            self.min_compact_entries, int
        ):
            raise TypeError("min_compact_entries must be an int")
        if self.min_compact_entries < 1:
            raise ValueError(f"min_compact_entries must be >= 1, got {self.min_compact_entries}")
        frac = Fraction(str(self.tau))
        object.__setattr__(self, "_tau_num", frac.numerator)
        object.__setattr__(self, "_tau_den", frac.denominator)

    def compaction_threshold(self, main_entries: int) -> int:
        """Return ``max(min_compact_entries, ceil(tau * main_entries))``, computed exactly. O(1)."""
        scaled = -(-main_entries * self._tau_num // self._tau_den)  # exact integer ceiling
        return max(self.min_compact_entries, scaled)

    def should_compact(self, buffer_entries: int, main_entries: int) -> bool:
        """The shared auto-compaction rule (DESIGN.md §6 M4). O(1)."""
        return (
            self.auto_compact
            and buffer_entries > 0
            and buffer_entries >= self.compaction_threshold(main_entries)
        )
