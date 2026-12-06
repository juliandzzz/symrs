"""Domain modules add import paths without replacing the flat public API."""

from importlib import import_module

import pytest
import symrs


@pytest.mark.parametrize(
    ("domain", "exports"),
    [
        ("algebra", ("Matrix", "Polynomial", "groebner")),
        ("calculus", ("StepOverview", "integrate_rules", "summation")),
        ("core", ("E", "Expr", "Expression", "S", "Symbol")),
        ("numerics", ("CompiledExpr", "CompiledRealEvaluator", "Evaluator", "InstructionProgram", "NativeEvaluator")),
        ("ode", ("OdeSolution", "dsolve", "solve_second_order_ode")),
        ("pde", ("PdeSolution", "pdsolve", "solve_transport_pde")),
        ("simplification", ("batch_expand", "simplify", "trigsimp")),
        ("solvers", ("real_roots", "solve", "solveset")),
        ("special", ("gamma", "sin", "sqrt")),
    ],
)
def test_domain_exports_are_the_same_objects_as_legacy_exports(domain, exports):
    module = import_module(f"symrs.{domain}")

    for name in exports:
        assert name in symrs.__all__
        assert getattr(symrs, name) is getattr(module, name)


def test_flat_export_list_has_no_collisions():
    assert len(symrs.__all__) == len(set(symrs.__all__))
