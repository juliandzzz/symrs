"""Tests for cooperative cancellation, timeouts, unbounded limits, and SIGINT."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable

import pytest
import symrs as sr
from symrs import commutative, holonomic


def test_cancellation_token_and_context_manager() -> None:
    token = sr.CancellationToken()
    assert not token.is_cancelled
    assert not sr.is_cancelled()
    with sr.with_cancellation(token) as scope:
        assert not scope.is_cancelled
        assert not sr.is_cancelled()
        token.cancel()
        assert token.is_cancelled
        assert scope.is_cancelled
        assert sr.is_cancelled()
    assert not sr.is_cancelled()


def test_failed_entry_does_not_leave_a_retained_scope_active() -> None:
    cancelled = sr.CancellationToken()
    cancelled.cancel()
    expired = sr.timeout(0)
    aborted = sr.with_cancellation(cancelled)
    outer = sr.CancellationToken()
    with sr.with_cancellation(outer):
        for scope, error in [(expired, TimeoutError), (aborted, RuntimeError)]:
            with pytest.raises(error):
                scope.__enter__()
            assert not sr.is_cancelled()
        outer.cancel()
        assert sr.is_cancelled()
    assert not sr.is_cancelled()


@pytest.mark.parametrize("count", [1, 128])
def test_batches_preserve_caller_cancellation(count: int) -> None:
    token = sr.CancellationToken()
    x = sr.Symbol("x")
    with sr.with_cancellation(token):
        token.cancel()
        with pytest.raises(RuntimeError, match="cancelled"):
            sr.batch_diff([x] * count, x)
        with pytest.raises(RuntimeError, match="cancelled"):
            sr.RationalPolynomial.parse_batch(["x"] * count, [x])
    assert not sr.is_cancelled()


def test_out_of_order_cancel_scopes_do_not_corrupt_stack() -> None:
    t1 = sr.CancellationToken()
    t2 = sr.CancellationToken()
    s1 = sr.with_cancellation(t1)
    s2 = sr.with_cancellation(t2)
    s1.__enter__()
    s2.__enter__()
    try:
        t1.cancel()
        assert sr.is_cancelled()
        s1.__exit__(None, None, None)
        assert not sr.is_cancelled()
        t2.cancel()
        assert sr.is_cancelled()
    finally:
        s2.__exit__(None, None, None)
    assert not sr.is_cancelled()


def test_timeout_checks_the_deadline_on_entry() -> None:
    with pytest.raises(TimeoutError), sr.timeout(0.0):
        pytest.fail("an expired deadline must prevent entry")
    with sr.timeout(5.0):
        assert sr.partition_number(10) == 42
    with pytest.raises(ValueError), sr.timeout(-1.0):
        pytest.fail("a negative timeout must prevent entry")


def test_cross_thread_token_cancels_active_kernel() -> None:
    token = sr.CancellationToken()
    with sr.with_cancellation(token), pytest.raises(RuntimeError, match="cancelled"):
        _interrupt_partition(token.cancel)
    assert token.is_cancelled
    assert not sr.is_cancelled()
    assert sr.partition_number(10) == 42


def test_unbounded_limit_constructors_and_no_silent_clamps() -> None:
    h_unb = holonomic.HolonomicLimits.unbounded()
    assert h_unb.terms > 65_536
    h_custom = holonomic.HolonomicLimits(terms=100_000, degree=2_048)
    assert h_custom.terms == 100_000
    assert h_custom.degree == 2_048
    nc_unb = commutative.NcGroebnerLimits.unbounded()
    xx = commutative.NcPolynomial([(('x', 'x'), 1)])
    basis = commutative.nc_groebner_basis([xx], limits=nc_unb)
    assert basis.contains(xx)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGINT test")
def test_sigint_interrupts_rust_kernel_with_keyboard_interrupt() -> None:
    proc = subprocess.run(
        [sys.executable, __file__],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def _interrupt_partition(interrupt: Callable[[], None]) -> None:
    started = threading.Event()

    def request_interrupt() -> None:
        started.wait()
        interrupt()

    worker = threading.Thread(target=request_interrupt)
    worker.start()
    try:
        # Arm the worker only at kernel entry. The partition call releases the GIL.
        started.set()
        sr.partition_number(1_000_000)
    finally:
        worker.join()


if __name__ == "__main__":
    with pytest.raises(KeyboardInterrupt):
        _interrupt_partition(lambda: os.kill(os.getpid(), signal.SIGINT))
    assert not sr.is_cancelled()
    assert sr.partition_number(10) == 42
    print("OK")
