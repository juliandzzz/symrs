"""Large Boolean connectives must reach the native n-ary constructors."""

from __future__ import annotations

import pytest
import symrs as sr
from symrs.verify import SmtFormula


@pytest.mark.parametrize("count", [1500, 2047, 4096])
@pytest.mark.parametrize("conjunction", [True, False])
def test_wide_connective_converts_both_backends(count: int, conjunction: bool) -> None:
    x = sr.Symbol("x")
    combine = sr.And if conjunction else sr.Or
    formula = combine(*(x > i for i in range(count)))
    threshold = count - 1 if conjunction else 0
    real = formula.to_real_formula()
    assert not real.evaluate({"x": threshold})
    assert real.evaluate({"x": threshold + 1})
    # Native SMT handles wide connectives well beyond the legacy 2048-node cap.
    assert isinstance(formula.to_smt_formula(), SmtFormula)


def test_chained_connectives_preserve_nested_opposite_group() -> None:
    x = sr.Symbol("x")
    formula = (x < 0) | (x > 1500)
    for i in range(1500):
        formula = formula & (x > i)
    real = formula.to_real_formula()
    assert not real.evaluate({"x": 1500})
    assert real.evaluate({"x": 1501})
    assert isinstance(formula.to_smt_formula(), SmtFormula)
