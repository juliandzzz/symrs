"""Access compiled evaluators, instruction programs, and VEGAS integration.

Use `Evaluator` for batch evaluation of one or more expressions,
or `NativeEvaluator` to load a generated shared library.
Use `NumericalIntegrator` for adaptive VEGAS sampling.
Use `RealBall` and `ComplexBall` for exact enclosures and the radii-polynomial
certifiers for polynomial systems and initial-value problems.

Examples
--------
>>> from symrs import E, S
>>> evaluator = E("x^2 + 1").evaluator([S("x")])
>>> print(evaluator.evaluate([[2.0]])[0][0])
5.0
"""

from typing import TYPE_CHECKING

from ._native import CompiledComplexEvaluator, CompiledRealEvaluator, NativeEvaluator
from ._symrs import (
    CompiledExpr,
    Evaluator,
    FunctionDefinition,
    Instruction,
    InstructionProgram,
    IterationEstimate,
    NumericalIntegrator,
    Sample,
    SubEvaluator,
    VegasResult,
)

if TYPE_CHECKING:
    from ._math_ext_stubs import (
        ChebyshevIvpCertificate,
        ComplexBall,
        FiniteRootCertificate,
        RadiiPolynomialCertificate,
        RealBall,
        certify_finite_fixed_point,
        certify_polynomial_ivp,
        certify_radii_polynomial,
        evaluate_ball,
        interval_newton_step,
    )
else:
    from ._symrs import (
        ChebyshevIvpCertificate,
        ComplexBall,
        FiniteRootCertificate,
        RadiiPolynomialCertificate,
        RealBall,
        certify_finite_fixed_point,
        certify_polynomial_ivp,
        certify_radii_polynomial,
        evaluate_ball,
        interval_newton_step,
    )


__all__ = [
    "ChebyshevIvpCertificate",
    "CompiledComplexEvaluator",
    "CompiledExpr",
    "CompiledRealEvaluator",
    "ComplexBall",
    "Evaluator",
    "FiniteRootCertificate",
    "FunctionDefinition",
    "Instruction",
    "InstructionProgram",
    "IterationEstimate",
    "NativeEvaluator",
    "NumericalIntegrator",
    "RadiiPolynomialCertificate",
    "RealBall",
    "Sample",
    "SubEvaluator",
    "VegasResult",
    "certify_finite_fixed_point",
    "certify_polynomial_ivp",
    "certify_radii_polynomial",
    "evaluate_ball",
    "interval_newton_step",
]
