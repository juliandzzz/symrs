"""Access compiled evaluators, instruction programs, and VEGAS integration.

Use `Evaluator` for batch evaluation of one or more expressions,
or `NativeEvaluator` to load a generated shared library.
Use `NumericalIntegrator` for adaptive VEGAS sampling.

Examples
--------
>>> from symrs import E, S
>>> evaluator = E("x^2 + 1").evaluator([S("x")])
>>> print(evaluator.evaluate([[2.0]])[0][0])
5.0
"""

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

__all__ = [
    "CompiledComplexEvaluator",
    "CompiledExpr",
    "CompiledRealEvaluator",
    "Evaluator",
    "FunctionDefinition",
    "Instruction",
    "InstructionProgram",
    "IterationEstimate",
    "NativeEvaluator",
    "NumericalIntegrator",
    "Sample",
    "SubEvaluator",
    "VegasResult",
]
