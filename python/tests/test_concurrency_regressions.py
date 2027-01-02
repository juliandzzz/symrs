"""Run each pool configuration in a fresh process so a deadlock cannot hang pytest."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from typing import TypeVar

import symrs as sr
from symrs import distributed, hep, special

T = TypeVar("T")


def _cross_section(callback: Callable[[hep.PhaseSpacePoint], float]) -> None:
    # Two 1024-event chunks force the Rayon path even in the one-worker pool.
    result = hep.integrate_cross_section(hep.Rambo(10.0, [0.0, 0.0]), callback, samples=2048)
    assert result.value > 0


def _with_workers_in_python(operation: Callable[[], T]) -> T:
    ready = Barrier(3)
    release = Event()

    def callback(_point: hep.PhaseSpacePoint) -> float:
        if not release.is_set():
            ready.wait()
            release.wait()
        return 1.0

    with ThreadPoolExecutor(max_workers=1) as pool:
        integration = pool.submit(_cross_section, callback)
        ready.wait()
        # Both Rayon workers now need the GIL to return from Event.wait().
        release.set()
        result = operation()
        integration.result()
    return result


def _polynomial_operations() -> None:
    x, y = sr.symbols("x", "y")
    # The shared degree and two active axes exceed the modular GCD parallel threshold.
    common = x**48 + y**48 + 1
    left = (common * (x + 1)).to_polynomial()
    right = (common * (y + 1)).to_polynomial()
    gcd = _with_workers_in_python(lambda: left.gcd(right))
    assert gcd.to_expr() == common

    # Repeated factors force square-free decomposition through the same parallel GCD.
    factored = (x + y + 1) ** 16
    source = factored.expand()
    assert _with_workers_in_python(source.to_polynomial().factor) == factored
    assert _with_workers_in_python(sr.Matrix([[source]]).factor) == sr.Matrix([[factored]])


def _nested_local_cluster() -> None:
    batch = [sr.Symbol("x")] * 8
    expanded: list[list[sr.Expr]] = []

    def callback(_point: hep.PhaseSpacePoint) -> float:
        if not expanded:
            for ranks in (1, 2):
                expanded.append(distributed.distributed_expand_batch(batch, ranks=ranks))
        return 1.0

    _cross_section(callback)
    assert expanded == [batch, batch]


def _symbolic_kernels() -> None:
    x = sr.Symbol("x")
    word = hep.HyperlogWord([0, 1])
    expression = hep.HyperlogExpr.from_word(word)
    operations = [
        lambda: special.chebyshev_t(24, x),
        lambda: special.associated_laguerre(8, 2, x),
        lambda: expression.differentiate(x),
    ]
    # Disable interpreter timeslicing: only a native GIL release lets the observer run.
    sys.setswitchinterval(60)
    for operation in operations:
        ready, start, observed = Event(), Event(), Event()

        def observe(ready: Event, start: Event, observed: Event) -> None:
            ready.set()
            start.wait()
            observed.set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            observer = pool.submit(observe, ready, start, observed)
            ready.wait()
            start.set()
            for _ in range(128):
                operation()
                if observed.is_set():
                    break
            assert observed.is_set(), operation
            observer.result()


def _run_in_subprocess(scenario: str, threads: int) -> None:
    result = subprocess.run(
        [sys.executable, __file__, scenario],
        env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_polynomial_operations_release_gil_for_rayon_callbacks() -> None:
    _run_in_subprocess("polynomial", threads=2)


def test_nested_local_cluster_does_not_starve_single_rayon_worker() -> None:
    _run_in_subprocess("cluster", threads=1)


def test_symbolic_kernels_release_gil() -> None:
    _run_in_subprocess("symbolic", threads=2)


if __name__ == "__main__":
    {
        "polynomial": _polynomial_operations,
        "cluster": _nested_local_cluster,
        "symbolic": _symbolic_kernels,
    }[sys.argv[1]]()
