"""Lower parsed Rubi rules to typed patterns and bounded stack programs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

from rubi_syntax import Ast, Rule


class LoweringError(ValueError):
    """The active IR cannot express a source rule without changing its meaning."""


class PatKind(StrEnum):
    VAR = "Var"
    BLANK = "Blank"
    INTEGRATION_VAR = "IntegrationVar"
    OPT_VAR = "OptVar"
    OPTIONAL = "Optional"
    INT = "Int"
    RAT = "Rat"
    SYM = "Sym"
    VALUE = "Value"
    ADD = "Add"
    MUL = "Mul"
    POW = "Pow"
    CALL = "Call"
    CALL_SLOT = "CallSlot"
    ALTERNATIVES = "Alternatives"
    TEST = "PatternTest"
    CONDITION = "Condition"
    CAPTURE = "Capture"


class OpCode(StrEnum):
    SLOT = "PushSlot"
    VAR = "PushVar"
    INT = "PushInt"
    RAT = "PushRat"
    SYM = "PushSym"
    ADD = "Add"
    MUL = "Mul"
    POW = "Pow"
    CALL = "Call"
    CALL_VALUE = "CallValue"
    BUILTIN = "Builtin"
    PRED = "Pred"
    MATCH = "MatchQ"
    FINITE_SUM = "FiniteSum"
    FRESH = "FreshSymbol"
    AND = "And"
    OR = "Or"
    NOT = "Not"
    IF = "IfElse"
    EVAL = "Eval"
    BIND = "BindLocal"
    DROP = "Drop"
    DIST = "Dist"
    SUBST = "Subst"
    RECURSE = "RecurseInt"
    FAIL = "Unintegrable"
    REJECT = "Reject"


class DefaultKind(StrEnum):
    ADD = "Add"
    MUL = "Mul"
    POW = "Pow"
    EXPLICIT = "Explicit"


@dataclass(frozen=True, slots=True)
class Op:
    code: OpCode
    args: tuple[int | str | Pat | Program, ...] = ()


Program = tuple[Op, ...]


@dataclass(frozen=True, slots=True)
class Default:
    kind: DefaultKind
    expression: Program = ()


@dataclass(frozen=True, slots=True)
class Pat:
    kind: PatKind
    args: tuple[int | str | None | Pat | tuple[Pat, ...] | Program | Default, ...] = ()


@dataclass(frozen=True, slots=True)
class Requirements:
    predicates: frozenset[str]
    builtins: frozenset[str]


@dataclass(frozen=True, slots=True)
class LoweredRule:
    pattern: Pat
    guard: Program | None
    rhs: Program
    host: Requirements
    terminal: bool


ACTIVE_HEADS = {
    head: head.lower()
    for head in (
        "Exp", "Log", "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
        "Sech", "Csch",
    )
}
INERT_HEADS = {head: "rubi::" + head for head in ("sin", "cos", "tan", "cot", "sec", "csc")}
MATH_HEADS = ACTIVE_HEADS.keys() | INERT_HEADS.keys() | {
    "ArcSin", "ArcCos", "ArcTan", "ArcCot", "ArcSec", "ArcCsc", "ArcSinh", "ArcCosh", "ArcTanh",
    "ArcCoth", "ArcSech", "ArcCsch", "SinhIntegral", "CoshIntegral", "SinIntegral",
    "CosIntegral", "LogIntegral", "Erf", "Erfc", "Erfi", "FresnelS", "FresnelC", "ExpIntegralEi",
    "ExpIntegralE", "Gamma", "LogGamma", "PolyGamma", "Zeta", "PolyLog", "ProductLog", "BesselJ",
    "BesselY", "BesselI", "BesselK", "Complex", "Hypergeometric2F1", "HypergeometricPFQ",
    "AppellF1", "EllipticF", "EllipticE", "EllipticPi", "List", "Integral", "Derivative",
}

# These operations require host semantics, not an unevaluated function named after the source.
PREDICATES = frozenset({
    "FreeQ", "EqQ", "NeQ", "IntegerQ", "IntegersQ", "IGtQ", "ILtQ", "IGeQ", "ILeQ", "GtQ", "LtQ",
    "GeQ", "LeQ", "PosQ", "NegQ", "RationalQ", "RationalsQ", "FractionQ", "HalfIntegerQ", "OddQ",
    "EvenQ", "TrueQ", "FalseQ", "Equal", "Unequal", "SameQ", "UnsameQ", "Greater",
    "GreaterEqual", "Less", "LessEqual", "AtomQ", "PolyQ", "PolynomialQ", "LinearQ",
    "QuadraticQ", "BinomialQ", "TrinomialQ", "IntBinomialQ", "IntLinearQ", "IntQuadraticQ",
    "LinearMatchQ", "BinomialMatchQ", "TrinomialMatchQ", "QuadraticMatchQ", "PowerOfLinearQ",
    "PowerOfLinearMatchQ", "PolynomialInQ", "RationalFunctionQ", "SumQ", "NonsumQ", "ProductQ",
    "PowerQ", "MonomialQ", "FractionalPowerFactorQ", "IntegralFreeQ", "GeneralizedBinomialQ",
    "GeneralizedBinomialMatchQ", "GeneralizedTrinomialQ", "GeneralizedTrinomialMatchQ",
    "AlgebraicFunctionQ", "PiecewiseLinearQ", "KnownSecantIntegrandQ", "KnownSineIntegrandQ",
    "KnownTangentIntegrandQ", "KnownCotangentIntegrandQ", "NiceSqrtQ", "PerfectSquareQ",
    "SimplerSqrtQ", "SimplerQ", "SumSimplerQ", "SimplerIntegrandQ", "InertTrigFreeQ",
    "FunctionOfQ", "FunctionOfExponentialQ", "IndependentQ", "ComplexFreeQ",
    "InverseFunctionFreeQ", "InverseFunctionQ", "QuotientOfLinearsQ", "QuadraticProductQ",
    "PseudoBinomialPairQ", "LinearPairQ", "TrigSimplifyQ", "EulerIntegrandQ",
    "SubstForFractionalPowerQ", "TrigQ", "HyperbolicQ", "InertTrigQ", "FunctionOfTrigOfLinearQ",
    "MemberQ", "CalculusFreeQ",
})
BUILTINS = frozenset({
    "Simp", "Simplify", "FullSimplify", "Rt", "IntPart", "FracPart", "IntegerPart",
    "FractionalPart", "Abs", "Floor", "Ceiling", "Mod", "Quotient", "GCD", "Sign", "Factorial",
    "Binomial", "Denom", "Numer", "Denominator", "Numerator", "Coeff", "Coefficient", "Expon",
    "Exponent", "BinomialDegree", "GeneralizedBinomialDegree", "GeneralizedTrinomialDegree",
    "PolynomialQuotient", "PolynomialRemainder", "PolynomialDivide", "RationalFunctionExponents",
    "ExpandToSum", "ExpandIntegrand", "SimplifyIntegrand", "FreeFactors", "NonfreeFactors",
    "SplitProduct", "ActivateTrig", "ExpandTrigReduce", "ExpandTrig", "ExpandTrigToExp",
    "TrigExpand", "TrigSimplify", "D", "DerivativeDivides", "SubstFor", "RemoveContent",
    "Divides", "IntHide", "Together", "Factor", "NormalizePowerOfLinear",
    "RationalFunctionExpand", "Expand", "NormalizeIntegrand", "ExpandLinearProduct",
    "TryPureTanSubst", "Cancel", "PolynomialInSubst", "SubstPower", "Identity", "Apart",
    "FunctionExpand", "FunctionOfTrig", "FunctionOfLinear", "QuotientOfLinearsParts", "PolyGCD",
    "NormalizePseudoBinomial", "ExpandExpression", "Part", "LeafCount", "PowerVariableExpn",
    "Star", "ReplaceAll", "SubstForFractionalPowerOfLinear",
    "SubstForFractionalPowerOfQuotientOfLinears", "FunctionOfSquareRootOfQuadratic", "IntSum",
    "Discriminant", "FunctionOfLog",
    "DeactivateTrig", "ExpandTrigExpand", "InverseFunctionOfLinear", "SubstForInverseFunction",
    "Head", "FunctionOfExponential", "FunctionOfExponentialFunction",
})

def lower(rule: Rule) -> LoweredRule:
    match rule.lhs:
        case ("call", "Int", (integrand, ("blank", variable, False, None | "Symbol"))) if variable:
            pass
        case _:
            raise LoweringError("expected Int[integrand, named symbol blank]")
    lowering = _Lowering(variable)
    captures = lowering.declare_captures(integrand, except_name=variable)
    external = {name: _Local(slot) for name, slot in captures.items()}
    pattern = lowering.pattern(integrand, _PatternScope(captures, external, variable))
    guard = lowering.expression(rule.guard, external) if rule.guard is not None else None
    rhs = lowering.expression(rule.rhs, external)
    terminal = (rule.guard is None and integrand[:1] == ("blank",)
                and integrand[2:] == (False, None))
    terminal = terminal and rule.rhs == _call(
        "CannotIntegrate", (("name", integrand[1]), ("name", variable))
    )
    return LoweredRule(pattern, guard, rhs, Requirements(
        frozenset(lowering.predicates), frozenset(lowering.builtins),
    ), terminal)


@dataclass(frozen=True, slots=True)
class _Local:
    slot: int
    mutable: bool = False
    fresh: bool = False


@dataclass(frozen=True, slots=True)
class _PatternScope:
    captures: dict[str, int]
    expressions: dict[str, _Local]
    integration_var: str | None = None


class _Lowering:
    def __init__(self, variable: str):
        self.variable = variable
        self.slot_count = 0
        self.predicates: set[str] = set()
        self.builtins: set[str] = set()

    def declare_captures(self, node: Ast, *, except_name: str | None = None) -> dict[str, int]:
        captures: dict[str, int] = {}

        def declare(name: str) -> None:
            if name and name != except_name and name not in captures:
                captures[name] = self.allocate_slot()

        def visit(node: Ast) -> None:
            match node:
                case ("blank", name, _, _):
                    declare(name)
                case ("call", "Pattern", (("name", name), child)):
                    declare(name)
                    visit(child)
                case ("call", head, children):
                    if isinstance(head, tuple):
                        visit(head)
                    if head in {"PatternTest", "Condition", "Optional"}:
                        children = children[:1]
                    for child in children:
                        visit(child)

        visit(node)
        return captures

    def pattern(self, node: Ast, scope: _PatternScope, parent: str = "") -> Pat:
        if (value := _constant(node)) is not None:
            kind = PatKind.INT if value.denominator == 1 else PatKind.RAT
            return Pat(kind, _exact(value))
        match node:
            case ("blank", name, optional, type_name):
                return self._blank(name, optional, type_name, parent, scope)
            case ("name", name):
                if scope.integration_var is None and (name in scope.expressions or name == self.variable):
                    return self._pattern_value(node, scope)
                return Pat(PatKind.SYM, (name,))
            case ("call", "Optional", (child, default)):
                program = self.expression(default, scope.expressions)
                return Pat(PatKind.OPTIONAL, (self.pattern(child, scope, parent), Default(DefaultKind.EXPLICIT, program)))
            case ("call", "Pattern", (("name", name), child)) if name != scope.integration_var:
                return Pat(PatKind.CAPTURE, (scope.captures[name], self.pattern(child, scope, parent)))
            case ("call", "PatternTest", (child, ("name", predicate))):
                self._predicate(predicate)
                return Pat(PatKind.TEST, (self.pattern(child, scope, parent), predicate))
            case ("call", "Condition", (child, test)):
                return Pat(PatKind.CONDITION, (self.pattern(child, scope, parent), self.expression(test, scope.expressions)))
            case ("call", "Alternatives", children):
                return Pat(PatKind.ALTERNATIVES, (tuple(self.pattern(x, scope, parent) for x in children),))
            case ("call", "Blank", ()):
                return Pat(PatKind.BLANK, (None, "Any"))
            case ("call", "Blank", (("name", type_name),)):
                return self._blank("", False, type_name, parent, scope)
            case ("call", ("call", ("call", "Derivative", (order,)), (function,)), (argument,)):
                return Pat(PatKind.CALL, ("Derivative", self._patterns((order, function, argument), scope)))
            case ("call", head, children) if isinstance(head, tuple):
                if head[:1] == ("blank",) and head[1] and head[2:] == (False, None):
                    return Pat(PatKind.CALL_SLOT, (scope.captures[head[1]], self._patterns(children, scope)))
                raise LoweringError("computed pattern head other than a named blank")
            case ("call", "Power", (base, exponent)):
                if _constant(exponent) == 1:
                    return self.pattern(base, scope, parent)
                return Pat(PatKind.POW, (self.pattern(base, scope), self.pattern(exponent, scope, "Power")))
            case ("call", ("Plus" | "Times") as head, _):
                parts = _ac_parts(node, head, pattern=True)
                if len(parts) == 1:
                    return self.pattern(parts[0], scope, parent)
                return Pat(PatKind.ADD if head == "Plus" else PatKind.MUL, (self._patterns(parts, scope, head),))
            case ("call", head, _) if (normalized := _arithmetic(node, pattern=True)) != node:
                return self.pattern(normalized, scope, parent)
            case ("call", head, children) if scope.integration_var is None and head in scope.expressions:
                return Pat(PatKind.CALL_SLOT, (scope.expressions[head].slot, self._patterns(children, scope)))
            case ("call", head, children) if head in MATH_HEADS or head == "Factorial":
                return Pat(PatKind.CALL, (_canonical(head), self._patterns(children, scope)))
            case ("call", head, _) if scope.integration_var is None and head in BUILTINS:
                return self._pattern_value(node, scope)
            case ("call", head, _):
                raise LoweringError(f"unsupported pattern form {head}")
            case _:
                raise LoweringError(f"unsupported pattern literal {node[0]}")

    def expression(self, node: Ast, scope: dict[str, _Local]) -> Program:
        if (value := _constant(node)) is not None:
            return (Op(OpCode.INT if value.denominator == 1 else OpCode.RAT, _exact(value)),)
        match node:
            case ("name", name):
                return self._name(name, scope)
            case ("call", ("With" | "Module" | "Block") as head, (("call", "List", bindings), body)):
                return self._scope(head, bindings, body, scope)
            case ("call", "CompoundExpression", _):
                return self._compound(node, scope)
            case ("call", "MatchQ", (subject, pattern)):
                return self._match_q(subject, pattern, scope)
            case ("call", "Sum", (body, ("call", "List", (("name", index), lower, upper)))):
                return self._finite_sum(index, lower, upper, body, scope)
            case ("call", "Root", (polynomial, index)):
                args = (polynomial, ("name", self.variable), index)
                self.builtins.add("Root")
                return self._arguments(args, scope) + (Op(OpCode.BUILTIN, ("Root", 3)),)
            case ("call", "If", (test, yes, *no)) if len(no) <= 1:
                return self.expression(test, scope) + (Op(OpCode.IF, (
                    self.expression(yes, scope.copy()),
                    self.expression(no[0] if no else ("name", "Null"), scope.copy()),
                )),)
            case ("call", "Condition", (body, test)):
                return self.expression(test, scope) + (Op(OpCode.IF, (
                    self.expression(body, scope.copy()), (Op(OpCode.REJECT),),
                )),)
            case ("call", ("And" | "Or") as head, args) if len(args) >= 2:
                first, *rest = args
                second = rest[0] if len(rest) == 1 else _call(head, tuple(rest))
                return (Op(OpCode.AND if head == "And" else OpCode.OR, (
                    self.expression(first, scope.copy()), self.expression(second, scope.copy()),
                )),)
            case ("call", "Not", (child,)):
                return self.expression(child, scope) + (Op(OpCode.NOT),)
            case ("call", "Int", (integrand, variable)):
                return self._arguments((integrand, variable), scope) + (Op(OpCode.RECURSE),)
            case ("call", "Dist", args) if len(args) in {2, 3}:
                return self._arguments(args, scope) + (Op(OpCode.DIST, (len(args),)),)
            case ("call", "Subst", (expr, ("call", "Rule", (var, value)))):
                return self._arguments((expr, var, value), scope) + (Op(OpCode.SUBST),)
            case ("call", "Subst", args) if len(args) == 3:
                return self._arguments(args, scope) + (Op(OpCode.SUBST),)
            case ("call", "CannotIntegrate" | "Unintegrable", (_, _)):
                return (Op(OpCode.FAIL),)
            case ("call", "Power", (("name", "E"), exponent)):
                return self.expression(exponent, scope) + (Op(OpCode.CALL, ("exp", 1)),)
            case ("call", "Power", (base, exponent)):
                return self._arguments((base, exponent), scope) + (Op(OpCode.POW),)
            case ("call", ("Plus" | "Times") as head, _):
                parts = _ac_parts(node, head)
                if len(parts) == 1:
                    return self.expression(parts[0], scope)
                return self._arguments(parts, scope) + (Op(OpCode.ADD if head == "Plus" else OpCode.MUL, (len(parts),)),)
            case ("call", head, _) if (normalized := _arithmetic(node)) != node:
                return self.expression(normalized, scope)
            case ("call", "Set", (("name", name), value)):
                return self._assign(name, value, scope)
            case ("call", ("call", ("call", "Derivative", (order,)), (function,)), (argument,)):
                return self._arguments((order, function, argument), scope) + (Op(OpCode.CALL, ("Derivative", 3)),)
            case ("call", head, args) if isinstance(head, tuple):
                if head[0] != "name":
                    raise LoweringError("computed expression head requiring a held function value")
                return self._invoke(head[1], args, scope)
            case ("call", head, args) if head in scope:
                return self._invoke(head, args, scope)
            case ("call", head, args) if head in PREDICATES:
                self._predicate(head)
                return self._arguments(args, scope) + (Op(OpCode.PRED, (head, len(args))),)
            case ("call", head, args) if head in BUILTINS:
                self.builtins.add(head)
                return self._arguments(args, scope) + (Op(OpCode.BUILTIN, (head, len(args))),)
            case ("call", head, args) if head in MATH_HEADS or head == "Rule":
                return self._arguments(args, scope) + (Op(OpCode.CALL, (_canonical(head), len(args))),)
            case ("call", head, _):
                raise LoweringError(f"unsupported expression form {head}")
            case _:
                raise LoweringError(f"unsupported expression literal {node[0]}")

    def allocate_slot(self) -> int:
        if self.slot_count == 256:
            raise LoweringError("more than 256 slots")
        slot = self.slot_count
        self.slot_count += 1
        return slot

    def _patterns(self, children: tuple[Ast, ...], scope: _PatternScope, parent: str = "") -> tuple[Pat, ...]:
        return tuple(self.pattern(child, scope, parent) for child in children)

    def _pattern_value(self, node: Ast, scope: _PatternScope) -> Pat:
        return Pat(PatKind.VALUE, (self.expression(node, scope.expressions),))

    def _blank(self, name: str, optional: bool, type_name: str | None, parent: str, scope: _PatternScope) -> Pat:
        if name == scope.integration_var:
            if type_name not in {None, "Symbol"}:
                raise LoweringError("typed integration variable with incompatible constraint")
            # The implicit default still has to unify with the variable argument of Int.
            result, slot = Pat(PatKind.INTEGRATION_VAR), None
        else:
            slot = scope.captures[name] if name else None
            if type_name is None and slot is not None:
                result = Pat(PatKind.VAR, (slot,))
            else:
                kind = _canonical(type_name) if type_name is not None else "Any"
                result = Pat(PatKind.BLANK, (slot, kind))
        if not optional:
            return result
        kind = {"Plus": DefaultKind.ADD, "Times": DefaultKind.MUL, "Power": DefaultKind.POW}.get(parent)
        if kind is None:
            raise LoweringError(f"no implicit default for optional blank under {parent or 'root'}")
        default = Default(kind)
        if result.kind == PatKind.VAR:
            return Pat(PatKind.OPT_VAR, (slot, default))
        return Pat(PatKind.OPTIONAL, (result, default))

    def _predicate(self, name: str) -> None:
        if name not in PREDICATES:
            raise LoweringError(f"unsupported predicate {name}")
        self.predicates.add(name)

    def _name(self, name: str, scope: dict[str, _Local]) -> Program:
        if name in scope:
            return (Op(OpCode.SLOT, (scope[name].slot,)),)
        if name == self.variable:
            return (Op(OpCode.VAR),)
        if name in {"$ShowSteps", "$LoadShowSteps"}:
            return (Op(OpCode.SYM, ("False",)),)
        if name == "$UseGamma":
            return (Op(OpCode.SYM, ("True",)),)
        if name.startswith("$"):
            raise LoweringError(f"unsupported global value {name}")
        return (Op(OpCode.SYM, (_canonical(name),)),)

    def _arguments(self, args: tuple[Ast, ...], scope: dict[str, _Local]) -> Program:
        if len(args) > 255:
            raise LoweringError("operation has more than 255 operands")
        return tuple(op for argument in args for op in self.expression(argument, scope))

    def _invoke(self, head: str, args: tuple[Ast, ...], scope: dict[str, _Local]) -> Program:
        return self._name(head, scope) + self._arguments(args, scope) + (Op(OpCode.CALL_VALUE, (len(args),)),)

    def _match_q(self, subject: Ast, pattern: Ast, scope: dict[str, _Local]) -> Program:
        subject_code = self.expression(subject, scope)
        captures = self.declare_captures(pattern)
        nested = scope | {name: _Local(slot) for name, slot in captures.items()}
        pat = self.pattern(pattern, _PatternScope(captures, nested))
        return subject_code + (Op(OpCode.MATCH, (pat,)),)

    def _finite_sum(self, index: str, lower: Ast, upper: Ast, body: Ast, scope: dict[str, _Local]) -> Program:
        slot = self.allocate_slot()
        nested = scope | {index: _Local(slot)}
        # An integer iterator stops before the first term above the numeric upper bound.
        if (bound := _constant(upper)) is not None:
            upper = ("integer", bound.numerator // bound.denominator)
        else:
            upper = _call("Floor", (upper,))
        term = self.expression(body, nested)
        if (previous := scope.get(index)) is not None and previous.fresh:
            # A cached Module expression can still contain the iterator’s dummy.
            term += (Op(OpCode.SLOT, (previous.slot,)), Op(OpCode.SLOT, (slot,)), Op(OpCode.SUBST))
        return (Op(OpCode.FINITE_SUM, (
            slot, self.expression(lower, scope), self.expression(upper, scope), term,
        )),)

    def _scope(self, head: str, bindings: tuple[Ast, ...], body: Ast, scope: dict[str, _Local]) -> Program:
        nested = scope.copy()
        mutable = head in {"Module", "Block"}
        code = []
        names = set()
        for binding in bindings:
            match binding:
                case ("call", "Set", (("name", name), value)):
                    initializer = self.expression(value, scope)
                case ("name", name) if head == "Module":
                    initializer = None
                case _:
                    raise LoweringError(f"unsupported {head} initializer")
            if name in names:
                raise LoweringError(f"duplicate {head} local {name}")
            names.add(name)
            slot = self.allocate_slot()
            nested[name] = _Local(slot, mutable, fresh=initializer is None)
            if initializer is None:
                code.append(Op(OpCode.FRESH, (slot,)))
            else:
                code.extend(initializer)
                code.append(Op(OpCode.BIND, (slot,)))
        code.extend(self.expression(body, nested))
        return (Op(OpCode.EVAL, (tuple(code),)),)

    def _compound(self, node: Ast, scope: dict[str, _Local]) -> Program:
        statements = tuple(_parts(node, "CompoundExpression"))
        code = []
        for statement in statements[:-1]:
            code.extend(self.expression(statement, scope))
            code.append(Op(OpCode.DROP))
        code.extend(self.expression(statements[-1], scope))
        return tuple(code)

    def _assign(self, name: str, value: Ast, scope: dict[str, _Local]) -> Program:
        local = scope.get(name)
        if local is None or not local.mutable:
            raise LoweringError(f"assignment outside mutable local: {name}")
        result = self.expression(value, scope)
        scope[name] = _Local(local.slot, mutable=True)
        return result + (Op(OpCode.BIND, (local.slot,)), Op(OpCode.SLOT, (local.slot,)))


def _canonical(head: str) -> str:
    return ACTIVE_HEADS.get(head, INERT_HEADS.get(head, head))


def _exact(value: Fraction) -> tuple[int, ...]:
    parts = (value.numerator,) if value.denominator == 1 else (value.numerator, value.denominator)
    if any(not -(1 << 63) <= v < (1 << 63) for v in parts):
        raise LoweringError("exact literal outside the signed 64-bit IR range")
    return parts


def _constant(node: Ast) -> Fraction | None:
    match node:
        case ("integer", x):
            return Fraction(x)
        case ("rational", x, y):
            return Fraction(x, y)
        case ("real", spelling) if "`" not in spelling and "*^" not in spelling:
            return Fraction(spelling)
        case ("call", "Negate", (x,)) if (value := _constant(x)) is not None:
            return -value
        case ("call", "Divide" | "Subtract", (x, y)):
            a, b = _constant(x), _constant(y)
            if a is not None and b is not None:
                if node[1] == "Subtract":
                    return a - b
                if not b:
                    raise LoweringError("division by literal zero")
                return a / b
    return None


def _call(head: str, arguments: tuple[Ast, ...]) -> Ast:
    return ("call", head, arguments)


def _arithmetic(node: Ast, *, pattern: bool = False) -> Ast:
    match node:
        case ("call", "Negate", (x,)):
            return _call("Times", (("integer", -1), x))
        case ("call", "Subtract", (x, y)):
            return _call("Plus", (x, _call("Negate", (y,))))
        case ("call", "Divide", (x, y)):
            return _call("Times", (x, _reciprocal(y, pattern)))
        case ("call", "Sqrt", (x,)):
            return _call("Power", (x, ("rational", 1, 2)))
        case _:
            return node


def _reciprocal(node: Ast, pattern: bool) -> Ast:
    if (number := _constant(node)) is not None:
        if not number:
            raise LoweringError("division by literal zero")
        return ("rational", number.denominator, number.numerator)
    normalized = _arithmetic(node, pattern=pattern)
    if normalized[:2] == ("call", "Power"):
        base, exponent = normalized[2]
        if (number := _constant(exponent)) is not None:
            return _call("Power", (base, ("rational", -number.numerator, number.denominator)))
    inverse = _call("Power", (normalized, ("integer", -1)))
    if pattern and normalized[:2] == ("call", "Times"):
        split = _call("Times", tuple(_reciprocal(x, True) for x in _parts(normalized, "Times", True)))
        return _call("Alternatives", (inverse, split))
    return inverse


def _ac_parts(node: Ast, head: str, pattern: bool = False) -> tuple[Ast, ...]:
    neutral = Fraction(0 if head == "Plus" else 1)
    combined = neutral
    parts = []
    for item in _parts(node, head, pattern):
        value = _constant(item)
        if value is None:
            parts.append(item)
        else:
            combined = (combined + value) if head == "Plus" else (combined * value)
    if combined != neutral or not parts:
        parts.insert(0, ("rational", combined.numerator, combined.denominator))
    return tuple(parts)


def _parts(node: Ast, head: str, pattern: bool = False):
    original = node
    if head in {"Plus", "Times"} and _constant(node) is None:
        node = _arithmetic(node, pattern=pattern)
    if node[:2] == ("call", head):
        for child in node[2]:
            yield from _parts(child, head, pattern)
    else:
        yield original
