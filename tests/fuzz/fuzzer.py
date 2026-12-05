"""Seeded differential-fuzz operation generator and checker (DESIGN.md §10.3).

Every engine under test receives the same random operation sequence as the brute-force oracle
and a plain-string model. The run fails on the first divergence, and the failure message names
the seed, the step and the last 20 operations, so it can be replayed exactly with::

    python tests/fuzz/fuzzer.py --seed 42 --steps 3000

Checks:
    * every step: the touched file's text and line count equal the model in every engine (this
      is the canonical-splice postcondition, checked end to end);
    * after every compaction: ``buffer_entries == 0`` and ``audit()`` (INV-06);
    * every ``checkpoint_every`` steps: the live fids, every file's text, ``queries_per_checkpoint``
      queries against the oracle, and ``audit()`` on every engine;
    * at the end: a forced ``compact()``, then ``audit()`` and one last round of queries.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.engines import create_engine

__all__ = ["FuzzFailure", "FuzzReport", "run_fuzz"]

EngineFactory = Callable[[IndexConfig], TrigramIndex]

DEFAULT_ENGINES: tuple[str, ...] = ("delta", "baseline")

# Operation mix (DESIGN.md §10.3): cumulative upper bounds on rng.random().
_OP_MIX: tuple[tuple[str, float], ...] = (
    ("update_lines", 0.75),
    ("update_file_full", 0.85),
    ("add_file", 0.93),
    ("delete_file", 0.98),
    ("compact", 1.00),
)

# A small alphabet plus tokens, so duplicate trigrams and line-boundary collisions are common.
# Includes CRLF and lone CR (normalized away) and non-LF separators (not line breaks, TC-13).
_TOKENS: tuple[str, ...] = (
    *"ab \t:()_\n",
    "\n",
    "\n\n",
    "return",
    "re",
    "turn",
    "x",
    "\r\n",
    "\r",
    "\x0b",
    "\x0c",
    "\N{LINE SEPARATOR}",
)

_LAST_OPS = 20


class FuzzFailure(AssertionError):
    """An engine diverged from the oracle or the model, or raised. Carries the repro context."""


@dataclass(slots=True)
class FuzzReport:
    """Summary of a successful run."""

    seed: int
    steps: int
    ops: Counter[str] = field(default_factory=Counter)
    queries_checked: int = 0
    audits: int = 0
    compactions: dict[str, int] = field(default_factory=dict)


def _random_text(rng: random.Random, max_tokens: int) -> str:
    return "".join(rng.choice(_TOKENS) for _ in range(rng.randint(0, max_tokens)))


def _initial_corpus(rng: random.Random) -> list[str]:
    """8 files: empty, 1 char, blank lines only, code-like, with and without a final LF."""
    return [
        "",
        "a",
        "\n\n\n",
        "def f(x):\n    return x\n\n\ndef g():\n    return f(1)\n",
        "class A:\r\n    pass\r\nreturn",  # CRLF, no final newline
        "x\x0by\x0cz\N{LINE SEPARATOR}w\nreturn (a)\n",
        _random_text(rng, 30),
        _random_text(rng, 30) + "\n",
    ]


class _Run:
    """One fuzz run. Holds the engines, the oracle, the model and the recent-operation log."""

    def __init__(
        self,
        seed: int,
        config: IndexConfig,
        factories: Mapping[str, EngineFactory],
    ) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.oracle = create_engine("oracle", config)
        self.engines = {name: make(config) for name, make in factories.items()}
        self.model: dict[int, str] = {}
        self.next_fid = 0
        self.step = -1  # -1 during the initial load; == total_steps during the final checks
        self.total_steps = 0
        self.last_ops: deque[str] = deque(maxlen=_LAST_OPS)
        self.report = FuzzReport(seed=seed, steps=0)

    # ------------------------------------------------------------------ helpers

    def all_engines(self) -> list[TrigramIndex]:
        return [self.oracle, *self.engines.values()]

    def fail(self, message: str) -> FuzzFailure:
        ops = "\n".join(f"    {op}" for op in self.last_ops) or "    (none)"
        return FuzzFailure(
            f"{message}\n  seed={self.seed} step={self.step}\n"
            f"  last {len(self.last_ops)} operations (oldest first):\n{ops}\n"
            f"  reproduce: python tests/fuzz/fuzzer.py --seed {self.seed} "
            f"--steps {min(self.step + 1, self.total_steps)}"
        )

    def apply(self, description: str, call: Callable[[TrigramIndex], object]) -> list[object]:
        """Apply one operation to every engine. Any exception becomes a FuzzFailure."""
        self.last_ops.append(description)
        before = {name: eng.stats.compactions for name, eng in self.engines.items()}
        results: list[object] = []
        for eng in self.all_engines():
            try:
                results.append(call(eng))
            except Exception as exc:
                raise self.fail(f"{eng.name}: {description} raised {exc!r}") from exc
        for name, eng in self.engines.items():
            if eng.stats.compactions != before[name]:
                self.after_compaction(eng)
        return results

    def after_compaction(self, eng: TrigramIndex) -> None:
        """INV-06: a compaction is the last thing an operation does, so B must now be empty."""
        if eng.buffer_entries != 0:
            raise self.fail(f"{eng.name}: buffer_entries={eng.buffer_entries} after compaction")
        self.audit(eng)

    def audit(self, eng: TrigramIndex) -> None:
        try:
            eng.audit()
        except Exception as exc:
            raise self.fail(f"{eng.name}: audit failed: {exc}") from exc
        self.report.audits += 1

    def check_file(self, fid: int) -> None:
        expected = self.model[fid]
        lines = len(split_lines_lf(expected))
        for eng in self.all_engines():
            if eng.file_text(fid) != expected:
                raise self.fail(f"{eng.name}: text of file {fid} differs from the model")
            if eng.line_count(fid) != lines:
                raise self.fail(f"{eng.name}: line count of file {fid} is not {lines}")

    def live_fid(self) -> int:
        return self.rng.choice(sorted(self.model))

    # ------------------------------------------------------------------ operations

    def bulk_load(self) -> None:
        corpus = _initial_corpus(self.rng)
        results = self.apply(f"bulk_load({corpus!r})", lambda e: e.bulk_load(corpus))
        expected = list(range(len(corpus)))
        if any(r != expected for r in results):
            raise self.fail(f"bulk_load returned {results}, expected {expected}")
        self.model = {fid: normalize(text) for fid, text in enumerate(corpus)}
        self.next_fid = len(corpus)

    def do_update_lines(self) -> None:
        fid = self.live_fid()
        lines = split_lines_lf(self.model[fid])
        start = self.rng.randint(0, len(lines))
        span = len(lines) if self.rng.random() < 0.1 else 3  # mostly local, sometimes large
        end = self.rng.randint(start, min(len(lines), start + span))
        new = [_random_text(self.rng, 6) for _ in range(self.rng.randint(0, 3))]
        self.apply(
            f"update_lines({fid}, {start}, {end}, {new!r})",
            lambda e: e.update_lines(fid, start, end, new),
        )
        self.model[fid] = "".join(lines[:start]) + normalize("".join(new)) + "".join(lines[end:])
        self.check_file(fid)

    def do_update_file_full(self) -> None:
        fid = self.live_fid()
        old_lines = split_lines_lf(self.model[fid])
        roll = self.rng.random()
        if roll < 0.2:  # unchanged text, sometimes with CRLF line ends (TC-15)
            text = self.model[fid].replace("\n", "\r\n") if roll < 0.1 else self.model[fid]
        elif roll < 0.8 and old_lines:  # one local change: watcher mode's common case
            s = self.rng.randint(0, len(old_lines))
            e = self.rng.randint(s, min(len(old_lines), s + 2))
            text = "".join(old_lines[:s]) + _random_text(self.rng, 6) + "".join(old_lines[e:])
        else:  # a completely new text
            text = _random_text(self.rng, 30)
        self.apply(f"update_file_full({fid}, {text!r})", lambda e: e.update_file_full(fid, text))
        self.model[fid] = normalize(text)
        self.check_file(fid)

    def do_add_file(self) -> None:
        text = _random_text(self.rng, 30)
        results = self.apply(f"add_file({text!r})", lambda e: e.add_file(text))
        if any(r != self.next_fid for r in results):
            raise self.fail(f"add_file returned {results}, expected {self.next_fid}")
        self.model[self.next_fid] = normalize(text)
        self.check_file(self.next_fid)
        self.next_fid += 1

    def do_delete_file(self) -> None:
        fid = self.live_fid()
        self.apply(f"delete_file({fid})", lambda e: e.delete_file(fid))
        del self.model[fid]

    def do_compact(self) -> None:
        self.apply("compact()", lambda e: e.compact())
        for eng in self.engines.values():
            if eng.buffer_entries != 0:
                raise self.fail(f"{eng.name}: buffer_entries={eng.buffer_entries} after compact()")

    # ------------------------------------------------------------------ checkpoints

    def sample_queries(self, n: int) -> list[str]:
        """About half positive substrings (some spanning lines), plus random and short ones."""
        rng = self.rng
        texts = [self.model[fid] for fid in sorted(self.model) if len(self.model[fid]) >= 3]
        queries: list[str] = []
        n_positive = n // 2
        for i in range(n_positive):
            if not texts:
                break
            text = rng.choice(texts)
            newlines = [j for j, ch in enumerate(text) if ch == "\n"]
            if i % 3 == 0 and newlines:  # multi-line: straddle a random line break
                j = rng.choice(newlines)
                start = max(0, j - rng.randint(0, 6))
                queries.append(text[start : j + 1 + rng.randint(0, 6)])
            else:
                start = rng.randrange(len(text) - 2)
                queries.append(text[start : start + rng.randint(3, 12)])
        n_short = max(1, (n - len(queries)) // 2)
        for _ in range(n_short):
            queries.append(rng.choice(["", "a", "\n", "re", "x\n", "\r\n", "  "]))
        while len(queries) < n:
            queries.append(_random_text(rng, 4))
        return queries

    def check_queries(self, queries: Sequence[str]) -> None:
        for pattern in queries:
            expected_model = {fid for fid, text in self.model.items() if normalize(pattern) in text}
            for eng in self.all_engines():
                got = eng.query(pattern)
                if got != expected_model:
                    raise self.fail(
                        f"{eng.name}: query({pattern!r}) returned {sorted(got)}, "
                        f"expected {sorted(expected_model)}"
                    )
            self.report.queries_checked += 1

    def checkpoint(self, n_queries: int) -> None:
        live = sorted(self.model)
        for eng in self.all_engines():
            if eng.file_ids() != live:
                raise self.fail(f"{eng.name}: file_ids()={eng.file_ids()}, expected {live}")
        for fid in live:
            self.check_file(fid)
        self.check_queries(self.sample_queries(n_queries))
        for eng in self.all_engines():
            self.audit(eng)

    # ------------------------------------------------------------------ driver

    def run(self, steps: int, checkpoint_every: int, n_queries: int) -> FuzzReport:
        self.total_steps = steps
        self.bulk_load()
        self.checkpoint(n_queries)
        ops: dict[str, Callable[[], None]] = {
            "update_lines": self.do_update_lines,
            "update_file_full": self.do_update_file_full,
            "add_file": self.do_add_file,
            "delete_file": self.do_delete_file,
            "compact": self.do_compact,
        }
        for step in range(steps):
            self.step = step
            roll = self.rng.random()
            op = next(name for name, bound in _OP_MIX if roll < bound)
            if not self.model and op in ("update_lines", "update_file_full", "delete_file"):
                op = "add_file"  # nothing to edit: keep the corpus alive
            ops[op]()
            self.report.ops[op] += 1
            if (step + 1) % checkpoint_every == 0:
                self.checkpoint(n_queries)

        self.step = steps
        self.do_compact()
        for eng in self.all_engines():
            self.audit(eng)
        self.checkpoint(n_queries)
        self.report.steps = steps
        self.report.compactions = {n: e.stats.compactions for n, e in self.engines.items()}
        return self.report


def run_fuzz(
    seed: int,
    steps: int = 3000,
    *,
    engines: Sequence[str] = DEFAULT_ENGINES,
    factories: Mapping[str, EngineFactory] | None = None,
    tau: float = 0.05,
    min_compact_entries: int = 8,
    checkpoint_every: int = 30,
    queries_per_checkpoint: int = 12,
) -> FuzzReport:
    """Run one seeded differential fuzz and return its report.

    Args:
        seed: Seed for the single ``random.Random`` that drives the whole run.
        steps: Number of random operations after the initial ``bulk_load``.
        engines: Registered engine names to test against the oracle.
        factories: Optional ``label → factory`` map used instead of ``engines`` (for example to
            check that the fuzzer catches a deliberately broken engine).
        tau, min_compact_entries: Engine config. The small defaults make compactions frequent.
        checkpoint_every: Steps between full checkpoints.
        queries_per_checkpoint: Queries checked at each checkpoint.

    Raises:
        FuzzFailure: on the first divergence or exception, with the seed, the step and the last
            20 operations in the message.
    """
    config = IndexConfig(tau=tau, min_compact_entries=min_compact_entries)
    if factories is None:
        factories = {name: (lambda cfg, n=name: create_engine(n, cfg)) for name in engines}
    run = _Run(seed, config, factories)
    return run.run(steps, checkpoint_every, queries_per_checkpoint)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for reproducing a failing seed."""
    parser = argparse.ArgumentParser(description="Differential fuzz: engines against the oracle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--engines", default=",".join(DEFAULT_ENGINES))
    args = parser.parse_args(argv)
    report = run_fuzz(args.seed, args.steps, engines=args.engines.split(","))
    print(
        f"seed={report.seed} steps={report.steps} ops={dict(report.ops)} "
        f"queries={report.queries_checked} audits={report.audits} "
        f"compactions={report.compactions}: 0 mismatches"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
