"""Local assumptions, cooperative deadlines and lossless rational construction."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from time import sleep

import pytest
import symrs as sr


def test_exact_rational_shorthand() -> None:
    assert sr.Q("3/4") == sr.Q(Fraction(3, 4)) == sr.Q(3, 4)
    assert sr.Q("-3/7", 2) == sr.Q(-3, 14)
    assert sr.Q(2**200, 3) * 3 == 2**200
    with pytest.raises(TypeError):
        sr.Q(0.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        sr.Q("x/2")


def test_nested_assumptions_restore_and_isolate_facts() -> None:
    x, y = sr.symbols("x y")
    root = sr.sqrt(x**2)
    with sr.assuming(x > 0) as outer:
        assert sr.simplify(root) == x
        with sr.assuming(y < 0, sr.Ne(x, y)) as inner:
            assert inner.decide("positive", x)
            assert inner.decide("negative", y)
            assert inner.decide("not_equal", x, y)
        assert outer.decide("negative", y) is None
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(sr.simplify, root).result() != x
        with pytest.raises(TypeError), sr.assuming(True):  # ty: ignore[invalid-argument-type]
            pass
        assert sr.simplify(root) == x
    assert sr.simplify(root) != x


def test_timeout_exit_restores_parent_and_preserves_body_errors() -> None:
    with sr.timeout(10) as outer:
        with pytest.raises(TimeoutError), sr.timeout(0):
            pytest.fail("deadline should have failed on entry")
        assert not sr.is_cancelled()
        with pytest.raises(TimeoutError), sr.timeout(0.005):
            sleep(0.01)
        assert not outer.is_cancelled
        with pytest.raises(LookupError), sr.timeout(1):
            raise LookupError
    assert not sr.is_cancelled()


def test_timeout_is_local_to_the_worker_thread() -> None:
    def expire() -> None:
        with pytest.raises(TimeoutError), sr.timeout(0):
            pytest.fail("an expired scope cannot be entered")
        assert not sr.is_cancelled()

    with sr.timeout(10), ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(expire).result()
        assert not sr.is_cancelled()
