"""Type contracts for the five native mathematical logic and automata domains."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import ClassVar, Literal, NoReturn, Protocol

from ._symrs import BoolExpr, Expr, Matrix, Polynomial

_Variable = Expr | str
_ExactScalar = Expr | int | Fraction | str
_ExactPolynomial = Polynomial | Expr | int | Fraction | str

class _LogicLimits:
    """Work, structure-size, and depth budgets for one logic operation.

    Parameters
    ----------
    max_steps : int, optional
        Cumulative work budget (default 1,000,000).
    max_nodes : int, optional
        Maximum size of an individual structure (default 100,000).
    max_depth : int, optional
        Maximum search or syntax depth (default 128).
    """

    def __init__(
        self,
        /,
        *,
        max_steps: int | None = None,
        max_nodes: int | None = None,
        max_depth: int | None = None,
    ) -> None: ...
    @property
    def max_steps(self, /) -> int:
        """Cumulative work budget."""
    @property
    def max_nodes(self, /) -> int:
        """Maximum size of an individual structure."""
    @property
    def max_depth(self, /) -> int:
        """Maximum search or syntax depth."""

class _LogicAutomata:
    """Boolean languages and exact rational weighted series."""

    class Regex:
        """An exact regular expression over Unicode scalar values.

        Expressions are normalized when they are built: Boolean operands are
        unordered and deduplicated, and the empty union, intersection, and
        concatenation reduce to the empty language, the universal language, and
        epsilon respectively.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicAutomata.Regex: ...
        @staticmethod
        def empty() -> _LogicAutomata.Regex:
            """The empty language, which accepts no words."""
        @staticmethod
        def epsilon() -> _LogicAutomata.Regex:
            """The language consisting of the empty word alone."""
        @staticmethod
        def literal(character: str) -> _LogicAutomata.Regex:
            """The language consisting of the single one-character word `character`."""
        @staticmethod
        def universal() -> _LogicAutomata.Regex:
            """The language of all finite words, including the empty word."""
        @staticmethod
        def concat(
            parts: Sequence[_LogicAutomata.Regex], *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.Regex:
            """Concatenates the expressions in order; no operands yields epsilon."""
        @staticmethod
        def union(
            parts: Sequence[_LogicAutomata.Regex], *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.Regex:
            """Unions the languages; no operands yields the empty language."""
        @staticmethod
        def intersection(
            parts: Sequence[_LogicAutomata.Regex], *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.Regex:
            """Intersects the languages; no operands yields the universal language."""
        def star(self, /, *, limits: _LogicLimits | None = None) -> _LogicAutomata.Regex:
            """Repeats this language zero or more times (Kleene star)."""
        def complement(self, /, *, limits: _LogicLimits | None = None) -> _LogicAutomata.Regex:
            """Complements this language with respect to all finite words."""
        @property
        def nullable(self, /) -> bool:
            """Tests whether the language contains the empty word."""
        @property
        def kind(
            self, /
        ) -> Literal[
            "empty",
            "epsilon",
            "char",
            "concat",
            "union",
            "intersection",
            "star",
            "complement",
            "universal",
        ]:
            """The normalized top-level form.

            One of `empty`, `epsilon`, `char`, `concat`, `union`, `intersection`,
            `star`, `complement`, or `universal`.
            """
        def derivative(
            self, /, character: str, *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.Regex:
            """Returns the left quotient by `character`: the words that continue it.

            The result accepts `w` exactly when `character + w` matches this
            expression.
            """
        def is_match(self, /, word: str, *, limits: _LogicLimits | None = None) -> bool:
            """Tests whole-word acceptance without Unicode normalization."""
        def to_dfa(self, /, *, limits: _LogicLimits | None = None) -> _LogicAutomata.Dfa:
            """Builds the reachable derivative DFA over all Unicode scalar values."""
        def to_dfa_on(
            self, /, alphabet: str, *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.Dfa:
            """Builds the reachable derivative DFA restricted to `alphabet`.

            Duplicate characters are ignored and the remaining characters are
            ordered as Unicode scalar values. Words containing any other character
            are rejected.
            """
        def counterexample(
            self, /, other: _LogicAutomata.Regex, *, limits: _LogicLimits | None = None
        ) -> str | None:
            """Returns a shortest word matched by exactly one of the two expressions,
            breaking ties by ascending symbol order, or None if they are equal.
            """
        def counterexample_on(
            self,
            /,
            other: _LogicAutomata.Regex,
            alphabet: str,
            *,
            limits: _LogicLimits | None = None,
        ) -> str | None:
            """Returns a shortest distinguishing word over `alphabet`, or None."""

    class Dfa:
        """A reachable derivative DFA, not necessarily minimal.

        The alphabet lists representative characters. A full DFA may combine every
        unmentioned character into one column whose representative is returned by
        `other_char_representative`; a restricted DFA lists every allowed character
        and never has an other character.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicAutomata.Dfa: ...
        @property
        def state_count(self, /) -> int:
            """Number of reachable states."""
        @property
        def start_state(self, /) -> int:
            """State from which reading begins."""
        @property
        def alphabet_representatives(self, /) -> list[str]:
            """Representative characters of the transition columns, in ascending order."""
        @property
        def other_char_representative(self, /) -> str | None:
            """Representative of the class containing all otherwise unmentioned
            characters, or None for a restricted DFA.
            """
        def is_accepting(self, /, state: int) -> bool | None:
            """Whether `state` accepts, or None for an invalid state index."""
        def transition(self, /, state: int, character: str) -> int | None:
            """Follows the transition on `character`.

            Returns None for an invalid state index or for a character outside a
            restricted DFA's alphabet.
            """
        def is_match(self, /, word: str, *, limits: _LogicLimits | None = None) -> bool:
            """Tests whole-word acceptance."""

    class WeightedAutomaton:
        """An exact linear representation of a word series over the rationals.

        In dimension `n`, the weight of `a1...ak` is
        `initial @ M[a1] @ ... @ M[ak] @ final_weights`, where the empty product is
        the identity. Symbols with no matrix act as zero, so automata over different
        alphabets can still be equivalent. Dimension zero is the zero series.
        """

        def __init__(
            self,
            /,
            initial: Sequence[_ExactScalar],
            transitions: Mapping[str, Matrix | Sequence[Sequence[_ExactScalar]]],
            final_weights: Sequence[_ExactScalar],
            *,
            limits: _LogicLimits | None = None,
        ) -> None:
            """Builds a representation from its initial row, symbol matrices, and final
            column.

            Parameters
            ----------
            initial : sequence of Fraction
                Initial row vector.
            transitions : Mapping[str, Matrix or sequence of sequences]
                Square transition matrices keyed by single-character strings.
                Matrix entries must be unconditional exact rationals.
            final_weights : sequence of Fraction
                Final column vector.
            limits : LogicLimits, optional
                Resource budget for validation.
            """
        @property
        def dimension(self, /) -> int:
            """The dimension of this representation, not necessarily minimal."""
        @property
        def alphabet(self, /) -> list[str]:
            """The explicitly represented alphabet, in ascending symbol order."""
        @property
        def initial(self, /) -> list[Fraction]:
            """The initial row vector."""
        @property
        def final_weights(self, /) -> list[Fraction]:
            """The final column vector."""
        def transition(self, /, symbol: str) -> list[list[Fraction]] | None:
            """The matrix for `symbol` given by rows, or None for an absent symbol."""
        def word_weight(self, /, word: str, *, limits: _LogicLimits | None = None) -> Fraction:
            """Evaluates a word exactly, including the empty word."""
        def equivalent(
            self, /, other: _LogicAutomata.WeightedAutomaton, *, limits: _LogicLimits | None = None
        ) -> bool:
            """Decides equality of the two rational word series."""
        def distinguishing_word(
            self, /, other: _LogicAutomata.WeightedAutomaton, *, limits: _LogicLimits | None = None
        ) -> str | None:
            """Returns a shortest word of unequal weight, breaking ties by ascending
            symbol order, or None if the series agree on every word.
            """
        def minimize(
            self, /, *, limits: _LogicLimits | None = None
        ) -> _LogicAutomata.WeightedAutomaton:
            """Constructs an equivalent representation of dimension equal to the
            Hankel rank.
            """

class _LogicLambdaCalc:
    """Lambda and SKI reduction, principal types, and simply typed proof terms."""

    class LambdaTerm:
        """A named untyped λ-term. Cloning shares immutable syntax."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaTerm: ...
        @staticmethod
        def var(name: str) -> _LogicLambdaCalc.LambdaTerm:
            """Constructs a variable, free unless bound by an enclosing abstraction."""
        @staticmethod
        def abs(
            parameter: str, body: _LogicLambdaCalc.LambdaTerm, limits: _LogicLimits | None = None
        ) -> _LogicLambdaCalc.LambdaTerm:
            """Binds free occurrences of `parameter` in `body`."""
        @staticmethod
        def app(
            function: _LogicLambdaCalc.LambdaTerm,
            argument: _LogicLambdaCalc.LambdaTerm,
            limits: _LogicLimits | None = None,
        ) -> _LogicLambdaCalc.LambdaTerm:
            """Applies `function` to `argument`."""
        @property
        def kind(self, /) -> Literal["var", "abs", "app"]:
            """The node kind: ``var``, ``abs``, or ``app``."""
        @property
        def name(self, /) -> str | None:
            """The variable name, or None for a non-variable node."""
        @property
        def parameter(self, /) -> str | None:
            """The binder of an abstraction, or None."""
        @property
        def body(self, /) -> _LogicLambdaCalc.LambdaTerm | None:
            """The body of an abstraction, or None."""
        @property
        def function(self, /) -> _LogicLambdaCalc.LambdaTerm | None:
            """The function of an application, or None."""
        @property
        def argument(self, /) -> _LogicLambdaCalc.LambdaTerm | None:
            """The argument of an application, or None."""

    class SkiTerm:
        """An open or closed expression over the S, K, and I combinators."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.SkiTerm: ...
        @staticmethod
        def s() -> _LogicLambdaCalc.SkiTerm:
            """Construct the S combinator."""
        @staticmethod
        def k() -> _LogicLambdaCalc.SkiTerm:
            """Construct the K combinator."""
        @staticmethod
        def i() -> _LogicLambdaCalc.SkiTerm:
            """Construct the I combinator."""
        @staticmethod
        def var(name: str) -> _LogicLambdaCalc.SkiTerm:
            """Constructs a free or bound combinator variable."""
        @staticmethod
        def app(
            function: _LogicLambdaCalc.SkiTerm,
            argument: _LogicLambdaCalc.SkiTerm,
            limits: _LogicLimits | None = None,
        ) -> _LogicLambdaCalc.SkiTerm:
            """Applies `function` to `argument`."""
        @property
        def kind(self, /) -> Literal["s", "k", "i", "var", "app"]:
            """The node kind: ``s``, ``k``, ``i``, ``var``, or ``app``."""
        @property
        def name(self, /) -> str | None:
            """The variable name, or None for a combinator or application."""
        @property
        def function(self, /) -> _LogicLambdaCalc.SkiTerm | None:
            """The function of an application, or None."""
        @property
        def argument(self, /) -> _LogicLambdaCalc.SkiTerm | None:
            """The argument of an application, or None."""

    class LambdaStrategy:
        """Which redex to contract when more than one is present."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaStrategy: ...
        NormalOrder: ClassVar[_LogicLambdaCalc.LambdaStrategy]
        CallByValue: ClassVar[_LogicLambdaCalc.LambdaStrategy]

    class LambdaRules:
        """Which contextual λ-rules are available."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaRules: ...
        Beta: ClassVar[_LogicLambdaCalc.LambdaRules]
        BetaEta: ClassVar[_LogicLambdaCalc.LambdaRules]

    class LambdaRule:
        """The rule used by one contraction."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaRule: ...
        Beta: ClassVar[_LogicLambdaCalc.LambdaRule]
        Eta: ClassVar[_LogicLambdaCalc.LambdaRule]

    class LambdaBranch:
        """One edge on a path to a redex, read from the term root."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaBranch: ...
        Body: ClassVar[_LogicLambdaCalc.LambdaBranch]
        Function: ClassVar[_LogicLambdaCalc.LambdaBranch]
        Argument: ClassVar[_LogicLambdaCalc.LambdaBranch]

    class LambdaStep:
        """The rule, path, and result of one exact contraction."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.LambdaStep: ...
        @property
        def rule(self, /) -> _LogicLambdaCalc.LambdaRule:
            """Rule used by this contraction."""
        @property
        def position(self, /) -> list[_LogicLambdaCalc.LambdaBranch]:
            """The path from the source root to the contracted redex."""
        @property
        def result(self, /) -> _LogicLambdaCalc.LambdaTerm:
            """Term after this contraction."""

    class Joinability:
        """A bounded common-reduct search report.

        ``is_joined == False`` means no witness was found within the contraction
        bound, not that the terms are nonjoinable.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.Joinability: ...
        @property
        def is_joined(self, /) -> bool:
            """Whether the bounded search found a common reduct."""
        @property
        def common_reduct(self, /) -> _LogicLambdaCalc.LambdaTerm | None:
            """Common reduct, if the search found one."""
        @property
        def left(self, /) -> list[_LogicLambdaCalc.LambdaStep]:
            """Contractions from the left input to the witness."""
        @property
        def right(self, /) -> list[_LogicLambdaCalc.LambdaStep]:
            """Contractions from the right input to the witness."""

    class HmExpr:
        """An unannotated expression of the nonrecursive Hindley-Milner language."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.HmExpr: ...
        @staticmethod
        def var(name: str) -> _LogicLambdaCalc.HmExpr:
            """Construct a variable reference."""
        @staticmethod
        def lambda_(parameter: str, body: _LogicLambdaCalc.HmExpr) -> _LogicLambdaCalc.HmExpr:
            """Construct an unannotated lambda abstraction."""
        @staticmethod
        def apply(
            function: _LogicLambdaCalc.HmExpr, argument: _LogicLambdaCalc.HmExpr
        ) -> _LogicLambdaCalc.HmExpr:
            """Construct function application."""
        @staticmethod
        def let(
            name: str, value: _LogicLambdaCalc.HmExpr, body: _LogicLambdaCalc.HmExpr
        ) -> _LogicLambdaCalc.HmExpr:
            """Binds `name` to `value` in `body`; the binding is generalized."""
        @staticmethod
        def boolean(value: bool) -> _LogicLambdaCalc.HmExpr:
            """Construct a Boolean literal."""
        @staticmethod
        def integer(value: int) -> _LogicLambdaCalc.HmExpr:
            """Construct a signed 64-bit integer literal."""
        @staticmethod
        def if_(
            condition: _LogicLambdaCalc.HmExpr,
            then_branch: _LogicLambdaCalc.HmExpr,
            else_branch: _LogicLambdaCalc.HmExpr,
        ) -> _LogicLambdaCalc.HmExpr:
            """Construct a conditional with two branches."""
        @property
        def kind(self, /) -> Literal["var", "lambda", "apply", "let", "bool", "int", "if"]:
            """The node kind."""

    class TypeVariable:
        """A Hindley-Milner type-variable identifier."""

        def __init__(self, /, id: int) -> None: ...
        @property
        def id(self, /) -> int:
            """Numeric identity of the type variable."""

    class HmType:
        """A monotype with variables representing unknowns."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.HmType: ...
        BOOL: ClassVar[_LogicLambdaCalc.HmType]
        INT: ClassVar[_LogicLambdaCalc.HmType]
        @staticmethod
        def var(variable: _LogicLambdaCalc.TypeVariable) -> _LogicLambdaCalc.HmType:
            """Construct a type variable."""
        @staticmethod
        def arrow(
            domain: _LogicLambdaCalc.HmType, range: _LogicLambdaCalc.HmType
        ) -> _LogicLambdaCalc.HmType:
            """Construct an arrow type."""
        @property
        def kind(self, /) -> Literal["var", "bool", "int", "arrow"]:
            """The node kind: ``var``, ``bool``, ``int``, or ``arrow``."""
        @property
        def variable(self, /) -> _LogicLambdaCalc.TypeVariable | None:
            """Underlying type variable of a variable type, if any."""
        @property
        def domain(self, /) -> _LogicLambdaCalc.HmType | None:
            """Domain of an arrow type, if any."""
        @property
        def range(self, /) -> _LogicLambdaCalc.HmType | None:
            """Codomain of an arrow type, if any."""

    class Scheme:
        """Universally quantified variables and their monotype scope."""

        def __init__(
            self,
            /,
            quantified: Sequence[_LogicLambdaCalc.TypeVariable],
            ty: _LogicLambdaCalc.HmType,
        ) -> None: ...
        @staticmethod
        def monomorphic(ty: _LogicLambdaCalc.HmType) -> _LogicLambdaCalc.Scheme:
            """Construct a scheme without quantified variables."""
        @property
        def quantified(self, /) -> list[_LogicLambdaCalc.TypeVariable]:
            """Variables generalized by this scheme."""
        @property
        def ty(self, /) -> _LogicLambdaCalc.HmType:
            """Body of the type scheme."""

    class ConstraintReason:
        """Why inference emitted a type equality."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.ConstraintReason: ...
        Application: ClassVar[_LogicLambdaCalc.ConstraintReason]
        IfCondition: ClassVar[_LogicLambdaCalc.ConstraintReason]
        IfBranches: ClassVar[_LogicLambdaCalc.ConstraintReason]

    class TypeConstraint:
        """One equality emitted by Algorithm W before substitution."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.TypeConstraint: ...
        @property
        def reason(self, /) -> _LogicLambdaCalc.ConstraintReason:
            """Expression form that introduced the constraint."""
        @property
        def left(self, /) -> _LogicLambdaCalc.HmType:
            """First type to unify."""
        @property
        def right(self, /) -> _LogicLambdaCalc.HmType:
            """Second type to unify."""

    class HmSubstitution:
        """An idempotent Hindley-Milner substitution."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.HmSubstitution: ...
        @property
        def bindings(self, /) -> dict[int, _LogicLambdaCalc.HmType]:
            """Solves type variables, keyed by variable identifier."""
        def apply(
            self, /, ty: _LogicLambdaCalc.HmType, limits: _LogicLimits | None = None
        ) -> _LogicLambdaCalc.HmType:
            """Apply the inferred substitution to a type."""

    class HmInference:
        """The principal scheme, solved substitution, and constraint trace of W."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.HmInference: ...
        @property
        def scheme(self, /) -> _LogicLambdaCalc.Scheme:
            """Inferred principal type scheme."""
        @property
        def substitution(self, /) -> _LogicLambdaCalc.HmSubstitution:
            """Solved substitution for the generated constraints."""
        @property
        def constraints(self, /) -> list[_LogicLambdaCalc.TypeConstraint]:
            """Type equations generated during inference."""

    class StlcType:
        """Propositions of the simply typed calculus: atoms, implications,
        products, and sums. Atoms are rigid.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.StlcType: ...
        @staticmethod
        def atom(name: str) -> _LogicLambdaCalc.StlcType:
            """Construct an atomic proposition type."""
        @staticmethod
        def arrow(
            domain: _LogicLambdaCalc.StlcType, range: _LogicLambdaCalc.StlcType
        ) -> _LogicLambdaCalc.StlcType:
            """Construct an implication type."""
        @staticmethod
        def product(
            left: _LogicLambdaCalc.StlcType, right: _LogicLambdaCalc.StlcType
        ) -> _LogicLambdaCalc.StlcType:
            """Construct a conjunction type."""
        @staticmethod
        def sum(
            left: _LogicLambdaCalc.StlcType, right: _LogicLambdaCalc.StlcType
        ) -> _LogicLambdaCalc.StlcType:
            """Construct a disjunction type."""
        @property
        def kind(self, /) -> Literal["atom", "arrow", "product", "sum"]:
            """The node kind: ``atom``, ``arrow``, ``product``, or ``sum``."""
        @property
        def name(self, /) -> str | None:
            """Name of an atomic type, if any."""
        @property
        def domain(self, /) -> _LogicLambdaCalc.StlcType | None:
            """Domain of an arrow type, if any."""
        @property
        def range(self, /) -> _LogicLambdaCalc.StlcType | None:
            """Codomain of an arrow type, if any."""
        @property
        def left(self, /) -> _LogicLambdaCalc.StlcType | None:
            """First component of a product or sum, if any."""
        @property
        def right(self, /) -> _LogicLambdaCalc.StlcType | None:
            """Second component of a product or sum, if any."""

    class StlcTerm:
        """An explicitly typed natural-deduction proof term."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicLambdaCalc.StlcTerm: ...
        @staticmethod
        def var(name: str) -> _LogicLambdaCalc.StlcTerm:
            """Use a named assumption."""
        @staticmethod
        def lambda_(
            parameter: str,
            parameter_type: _LogicLambdaCalc.StlcType,
            body: _LogicLambdaCalc.StlcTerm,
        ) -> _LogicLambdaCalc.StlcTerm:
            """Discharge a typed assumption to introduce an implication."""
        @staticmethod
        def apply(
            function: _LogicLambdaCalc.StlcTerm, argument: _LogicLambdaCalc.StlcTerm
        ) -> _LogicLambdaCalc.StlcTerm:
            """Eliminate an implication by applying its proof to an argument."""
        @staticmethod
        def pair(
            first: _LogicLambdaCalc.StlcTerm, second: _LogicLambdaCalc.StlcTerm
        ) -> _LogicLambdaCalc.StlcTerm:
            """Introduce a conjunction by proving both components."""
        @staticmethod
        def first(pair: _LogicLambdaCalc.StlcTerm) -> _LogicLambdaCalc.StlcTerm:
            """Project the first conjunct from a proof of a conjunction."""
        @staticmethod
        def second(pair: _LogicLambdaCalc.StlcTerm) -> _LogicLambdaCalc.StlcTerm:
            """Project the second conjunct from a proof of a conjunction."""
        @staticmethod
        def in_left(
            value: _LogicLambdaCalc.StlcTerm, right_type: _LogicLambdaCalc.StlcType
        ) -> _LogicLambdaCalc.StlcTerm:
            """Introduce a disjunction by proving its left component."""
        @staticmethod
        def in_right(
            left_type: _LogicLambdaCalc.StlcType, value: _LogicLambdaCalc.StlcTerm
        ) -> _LogicLambdaCalc.StlcTerm:
            """Introduce a disjunction by proving its right component."""
        @staticmethod
        def case(
            scrutinee: _LogicLambdaCalc.StlcTerm,
            left_name: str,
            left_branch: _LogicLambdaCalc.StlcTerm,
            right_name: str,
            right_branch: _LogicLambdaCalc.StlcTerm,
        ) -> _LogicLambdaCalc.StlcTerm:
            """Eliminate a disjunction with one branch for each constructor."""
        @property
        def kind(
            self, /
        ) -> Literal[
            "var", "lambda", "apply", "pair", "first", "second", "in_left", "in_right", "case"
        ]:
            """The node kind."""

    @staticmethod
    def substitute(
        term: _LogicLambdaCalc.LambdaTerm,
        variable: str,
        replacement: _LogicLambdaCalc.LambdaTerm,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.LambdaTerm:
        """Replaces free `variable` occurrences without capturing free names of
        `replacement`.
        """

    @staticmethod
    def alpha_equivalent(
        left: _LogicLambdaCalc.LambdaTerm,
        right: _LogicLambdaCalc.LambdaTerm,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Tests λ-equivalence modulo binder renaming."""

    @staticmethod
    def reduce_once(
        term: _LogicLambdaCalc.LambdaTerm,
        strategy: _LogicLambdaCalc.LambdaStrategy,
        rules: _LogicLambdaCalc.LambdaRules,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.LambdaStep | None:
        """Contracts one redex under the selected strategy and rules."""

    @staticmethod
    def normalize(
        term: _LogicLambdaCalc.LambdaTerm,
        strategy: _LogicLambdaCalc.LambdaStrategy,
        rules: _LogicLambdaCalc.LambdaRules,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.LambdaTerm:
        """Reduces until the selected strategy stops.

        A weak call-by-value result need not be a full normal form, and on an open
        term it may not be a value.
        """

    @staticmethod
    def reduce_trace(
        term: _LogicLambdaCalc.LambdaTerm,
        strategy: _LogicLambdaCalc.LambdaStrategy,
        rules: _LogicLambdaCalc.LambdaRules,
        limits: _LogicLimits | None = None,
    ) -> list[_LogicLambdaCalc.LambdaStep]:
        """Returns every contraction from the source term to a strategy terminal."""

    @staticmethod
    def joinability(
        left: _LogicLambdaCalc.LambdaTerm,
        right: _LogicLambdaCalc.LambdaTerm,
        rules: _LogicLambdaCalc.LambdaRules,
        max_contractions: int,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.Joinability:
        """Searches for a common reduct up to `max_contractions` from each input.

        The endpoints are compared modulo alpha-equivalence, including at bound zero.
        A report with ``is_joined == False`` only states that no witness was found
        within the bound.
        """

    @staticmethod
    def church_bool(value: bool, limits: _LogicLimits | None = None) -> _LogicLambdaCalc.LambdaTerm:
        """Encodes a Boolean as a two-argument selector."""

    @staticmethod
    def church_numeral(n: int, limits: _LogicLimits | None = None) -> _LogicLambdaCalc.LambdaTerm:
        """Encodes ``n`` as ``λf. λx. fⁿ x``."""

    @staticmethod
    def as_church_bool(
        term: _LogicLambdaCalc.LambdaTerm, limits: _LogicLimits | None = None
    ) -> bool | None:
        """Recognizes Church Booleans modulo binder renaming without reducing."""

    @staticmethod
    def as_church_numeral(
        term: _LogicLambdaCalc.LambdaTerm, limits: _LogicLimits | None = None
    ) -> int | None:
        """Recognizes Church numerals modulo binder renaming without reducing.

        Use beta-only normalization before decoding a computed numeral: eta
        contracts the usual Church encoding of one.
        """

    @staticmethod
    def bracket_abstract(
        variable: str, term: _LogicLambdaCalc.SkiTerm, limits: _LogicLimits | None = None
    ) -> _LogicLambdaCalc.SkiTerm:
        """Eliminates an abstraction of `variable` over an open SKI expression."""

    @staticmethod
    def to_ski(
        term: _LogicLambdaCalc.LambdaTerm, limits: _LogicLimits | None = None
    ) -> _LogicLambdaCalc.SkiTerm:
        """Translates a λ-term by eliminating abstractions from the innermost binder."""

    @staticmethod
    def from_ski(
        term: _LogicLambdaCalc.SkiTerm, limits: _LogicLimits | None = None
    ) -> _LogicLambdaCalc.LambdaTerm:
        """Expands S, K, and I to their standard closed λ-definitions."""

    @staticmethod
    def reduce_ski_once(
        term: _LogicLambdaCalc.SkiTerm, limits: _LogicLimits | None = None
    ) -> _LogicLambdaCalc.SkiTerm | None:
        """Contracts the leftmost-outermost SKI redex, if any."""

    @staticmethod
    def normalize_ski(
        term: _LogicLambdaCalc.SkiTerm, limits: _LogicLimits | None = None
    ) -> _LogicLambdaCalc.SkiTerm:
        """Performs leftmost-outermost SKI contraction until no redex remains."""

    @staticmethod
    def infer_hm(
        term: _LogicLambdaCalc.HmExpr,
        assumptions: dict[str, _LogicLambdaCalc.Scheme] | None = None,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.HmInference:
        """Runs Algorithm W, generalizing at let bindings.

        `assumptions` maps free term variables to their schemes. Each quantified
        environment variable is renamed per use; unquantified variables denote the
        same unknown type. Unbound names, infinite types, and mismatches raise
        `ValueError`.
        """

    @staticmethod
    def stlc_type(
        term: _LogicLambdaCalc.StlcTerm,
        context: dict[str, _LogicLambdaCalc.StlcType] | None = None,
        limits: _LogicLimits | None = None,
    ) -> _LogicLambdaCalc.StlcType:
        """Synthesizes the type of an explicitly typed proof term."""

    @staticmethod
    def check_stlc(
        term: _LogicLambdaCalc.StlcTerm,
        context: dict[str, _LogicLambdaCalc.StlcType] | None,
        goal: _LogicLambdaCalc.StlcType,
        limits: _LogicLimits | None = None,
    ) -> None:
        """Checks that a proof term proves exactly `goal` under `context`."""

class _LogicRewriting:
    """First-order unification, termination orders, and completion."""

    class Term:
        """An immutable first-order term over named variables and ranked applications.

        A constant is an application with no arguments. Equality is structural.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicRewriting.Term: ...
        @staticmethod
        def var(name: str) -> _LogicRewriting.Term:
            """Constructs a variable."""
        @staticmethod
        def constant(name: str) -> _LogicRewriting.Term:
            """Constructs a constant, which is an application with no arguments."""
        @staticmethod
        def app(symbol: str, args: Sequence[_LogicRewriting.Term]) -> _LogicRewriting.Term:
            """Constructs an application of `symbol` to `args`, in argument order."""
        @property
        def kind(self, /) -> Literal["var", "app"]:
            """Returns "var" for a variable and "app" for an application."""
        @property
        def name(self, /) -> str:
            """Returns the variable name, or the head symbol of an application."""
        @property
        def args(self, /) -> list[_LogicRewriting.Term]:
            """Returns the arguments in order; a variable has no arguments."""
        def subterm(self, /, position: Sequence[int]) -> _LogicRewriting.Term | None:
            """Returns the subterm at a zero-based child-index position.

            The empty position is the whole term. Returns None for an invalid path.
            """

    class Rule:
        """A rewrite rule with a nonvariable left side and no extra right-side variables."""

        def __init__(
            self,
            /,
            lhs: _LogicRewriting.Term,
            rhs: _LogicRewriting.Term,
            limits: _LogicLimits | None = None,
        ) -> None:
            """Constructs a rule and checks its variable discipline and ranked signature."""
        @property
        def lhs(self, /) -> _LogicRewriting.Term:
            """Left-hand side matched by the rule."""
        @property
        def rhs(self, /) -> _LogicRewriting.Term:
            """Right-hand side used as the replacement."""

    class ReductionOrder:
        """A strict LPO or KBO reduction order over an explicit symbol precedence."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicRewriting.ReductionOrder: ...
        @staticmethod
        def lpo(
            precedence: Sequence[str], limits: _LogicLimits | None = None
        ) -> _LogicRewriting.ReductionOrder:
            """Constructs the lexicographic path order; the precedence lists symbols greatest first."""
        @staticmethod
        def kbo(
            variable_weight: int,
            precedence: Sequence[tuple[str, int]],
            limits: _LogicLimits | None = None,
        ) -> _LogicRewriting.ReductionOrder:
            """Constructs the Knuth-Bendix order from `(symbol, weight)` entries in decreasing
            precedence. Every variable has the same positive `variable_weight`.
            """
        def greater(
            self,
            /,
            left: _LogicRewriting.Term,
            right: _LogicRewriting.Term,
            limits: _LogicLimits | None = None,
        ) -> bool:
            """Returns whether `left` is strictly greater than `right`.

            False covers equality, the reverse ordering, and incomparability.
            """
        def certifies_termination(
            self, /, rules: Sequence[_LogicRewriting.Rule], limits: _LogicLimits | None = None
        ) -> bool:
            """Checks whether every rule strictly decreases, certifying termination."""

    class CriticalPair:
        """One critical peak between two rules; rule indices are zero-based."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicRewriting.CriticalPair: ...
        @property
        def outer_rule(self, /) -> int:
            """Index of the rule reduced at the root of the outer term."""
        @property
        def inner_rule(self, /) -> int:
            """Index of the rule reduced at the inner position."""
        @property
        def position(self, /) -> list[int]:
            """Position of the inner redex in the outer left side."""
        @property
        def left(self, /) -> _LogicRewriting.Term:
            """Outer reduct."""
        @property
        def right(self, /) -> _LogicRewriting.Term:
            """Inner reduct."""

    class Confluence:
        """An exact confluence verdict on a terminating rewrite system."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicRewriting.Confluence: ...
        @property
        def kind(self, /) -> Literal["confluent", "non_confluent"]:
            """Returns "confluent" or "non_confluent"."""
        @property
        def is_confluent(self, /) -> bool:
            """Returns whether every critical pair is joinable."""
        @property
        def pair(self, /) -> _LogicRewriting.CriticalPair | None:
            """The witnessing critical pair, or None when confluent."""
        @property
        def left_normal_form(self, /) -> _LogicRewriting.Term | None:
            """Normal form of the left reduct of the witness, or None when confluent."""
        @property
        def right_normal_form(self, /) -> _LogicRewriting.Term | None:
            """Normal form of the right reduct of the witness, or None when confluent."""

    class CompletionOutcome:
        """The result of bounded Knuth-Bendix completion."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicRewriting.CompletionOutcome: ...
        @property
        def kind(self, /) -> Literal["convergent", "unorientable"]:
            """Returns "convergent" or "unorientable"."""
        @property
        def is_convergent(self, /) -> bool:
            """Returns whether completion produced a certified convergent system."""
        @property
        def rules(self, /) -> list[_LogicRewriting.Rule] | None:
            """The interreduced rule system, or None when an equation is unorientable."""
        @property
        def left(self, /) -> _LogicRewriting.Term | None:
            """Normal form of the left side of an unorientable equation, or None when convergent."""
        @property
        def right(self, /) -> _LogicRewriting.Term | None:
            """Normal form of the right side of an unorientable equation, or None when convergent."""

    @staticmethod
    def positions(
        term: _LogicRewriting.Term, limits: _LogicLimits | None = None
    ) -> list[list[int]]:
        """Lists every subterm position, including variables, in left-to-right preorder."""

    @staticmethod
    def replace_at(
        term: _LogicRewriting.Term,
        position: Sequence[int],
        replacement: _LogicRewriting.Term,
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.Term:
        """Replaces the subterm at `position`; raises ValueError for an invalid path."""

    @staticmethod
    def substitute(
        term: _LogicRewriting.Term,
        substitution: dict[str, _LogicRewriting.Term],
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.Term:
        """Applies a simultaneous substitution without substituting inside its images."""

    @staticmethod
    def match_term(
        pattern: _LogicRewriting.Term,
        subject: _LogicRewriting.Term,
        limits: _LogicLimits | None = None,
    ) -> dict[str, _LogicRewriting.Term] | None:
        """Matches `pattern` to `subject` by binding variables only in the pattern.

        Returns None when no match exists; subject variables are rigid and repeated
        pattern variables must agree.
        """

    @staticmethod
    def unify(
        left: _LogicRewriting.Term, right: _LogicRewriting.Term, limits: _LogicLimits | None = None
    ) -> dict[str, _LogicRewriting.Term]:
        """Computes an idempotent most-general unifier of two terms.

        Variables of the same name are shared between the terms. Raises ValueError
        for an occurs-check failure or a symbol/arity conflict, and for a limit error.
        """

    @staticmethod
    def rewrite_at(
        term: _LogicRewriting.Term,
        position: Sequence[int],
        rule: _LogicRewriting.Rule,
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.Term | None:
        """Applies one rule at `position`; returns None where the rule does not match.

        Raises ValueError for an invalid position.
        """

    @staticmethod
    def normalize(
        term: _LogicRewriting.Term,
        rules: Sequence[_LogicRewriting.Rule],
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.Term:
        """Reduces by leftmost-outermost position and then rule order to a normal form.

        Raises ValueError rather than returning a partial normal form when a limit
        is exhausted.
        """

    @staticmethod
    def critical_pairs(
        rules: Sequence[_LogicRewriting.Rule], limits: _LogicLimits | None = None
    ) -> list[_LogicRewriting.CriticalPair]:
        """Enumerates all ordered nonvariable overlaps with rule copies renamed apart."""

    @staticmethod
    def check_confluence(
        rules: Sequence[_LogicRewriting.Rule],
        order: _LogicRewriting.ReductionOrder,
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.Confluence:
        """Checks confluence after certifying that every rule decreases under `order`.

        A failure to establish termination raises ValueError; it is not nonconfluence.
        """

    @staticmethod
    def check_confluence_assuming_termination(
        rules: Sequence[_LogicRewriting.Rule], limits: _LogicLimits | None = None
    ) -> _LogicRewriting.Confluence:
        """Checks confluence under the caller's premise that `rules` terminate."""

    @staticmethod
    def complete(
        equations: Sequence[tuple[_LogicRewriting.Term, _LogicRewriting.Term]],
        order: _LogicRewriting.ReductionOrder,
        limits: _LogicLimits | None = None,
    ) -> _LogicRewriting.CompletionOutcome:
        """Attempts deterministic Knuth-Bendix completion of equations under `order`.

        Returns an unorientable outcome when the selected order cannot orient a
        remaining equation; this does not rule out another completion strategy.
        """

class _LogicSequent:
    """Proof search and certificate checking for classical, intuitionistic, and modal logic."""

    class Formula:
        """An immutable propositional or modal formula.

        Equality is structural, and hashing is consistent with equality.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.Formula: ...
        @staticmethod
        def atom(name: str) -> _LogicSequent.Formula:
            """Constructs an atomic proposition from its name."""
        @staticmethod
        def bot() -> _LogicSequent.Formula:
            """Constructs falsity, the empty disjunction."""
        @staticmethod
        def top() -> _LogicSequent.Formula:
            """Constructs truth, the empty conjunction."""
        @staticmethod
        def not_(operand: _LogicSequent.Formula) -> _LogicSequent.Formula:
            """Constructs negation."""
        @staticmethod
        def and_(
            left: _LogicSequent.Formula, right: _LogicSequent.Formula
        ) -> _LogicSequent.Formula:
            """Constructs conjunction."""
        @staticmethod
        def or_(left: _LogicSequent.Formula, right: _LogicSequent.Formula) -> _LogicSequent.Formula:
            """Constructs disjunction."""
        @staticmethod
        def imp(
            antecedent: _LogicSequent.Formula, consequent: _LogicSequent.Formula
        ) -> _LogicSequent.Formula:
            """Constructs material implication."""
        @staticmethod
        def iff(left: _LogicSequent.Formula, right: _LogicSequent.Formula) -> _LogicSequent.Formula:
            """Constructs material equivalence."""
        @staticmethod
        def box(operand: _LogicSequent.Formula) -> _LogicSequent.Formula:
            """Constructs the universal modality."""
        @staticmethod
        def diamond(operand: _LogicSequent.Formula) -> _LogicSequent.Formula:
            """Constructs the existential modality."""
        @property
        def kind(
            self, /
        ) -> Literal["atom", "bot", "top", "not", "and", "or", "imp", "iff", "box", "diamond"]:
            """Returns "atom", "bot", "top", "not", "and", "or", "imp", "iff", "box", or "diamond"."""
        @property
        def name(self, /) -> str | None:
            """Returns the atom name, or None for a compound formula."""
        @property
        def children(self, /) -> list[_LogicSequent.Formula]:
            """Returns the immediately enclosed subformulas in left-to-right order."""
        def __invert__(self, /) -> _LogicSequent.Formula: ...
        def __and__(self, other: _LogicSequent.Formula, /) -> _LogicSequent.Formula: ...
        def __or__(self, other: _LogicSequent.Formula, /) -> _LogicSequent.Formula: ...

    class Sequent:
        """A two-sided sequent.

        The succedent is disjunctive in classical and modal logics; intuitionistic
        sequents restrict it to zero or one formula.
        """

        def __init__(
            self,
            /,
            antecedent: Sequence[_LogicSequent.Formula],
            succedent: Sequence[_LogicSequent.Formula],
        ) -> None:
            """Builds a sequent from explicit antecedent and succedent formulas."""
        @staticmethod
        def goal(formula: _LogicSequent.Formula) -> _LogicSequent.Sequent:
            """Builds the theorem goal with no assumptions and one succedent formula."""
        @property
        def antecedent(self, /) -> list[_LogicSequent.Formula]:
            """Formulas in the antecedent, in order."""
        @property
        def succedent(self, /) -> list[_LogicSequent.Formula]:
            """Formulas in the succedent, in order."""

    class SequentLogic:
        """The six sequent calculi supported by the decision procedures."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.SequentLogic: ...
        Classical: ClassVar[_LogicSequent.SequentLogic]
        Intuitionistic: ClassVar[_LogicSequent.SequentLogic]
        K: ClassVar[_LogicSequent.SequentLogic]
        T: ClassVar[_LogicSequent.SequentLogic]
        S4: ClassVar[_LogicSequent.SequentLogic]
        S5: ClassVar[_LogicSequent.SequentLogic]

    class PropositionalRule:
        """The indexed inference declared at a cut-free G3c or G4ip proof node.

        Every index is zero-based in the conclusion sequent. `principal` is the
        formula occurrence the rule decomposes or closes on; `antecedent` and
        `succedent` locate the two matching atoms of `Identity`; `atom` locates the
        antecedent atom that `ImpLeftAtom` discharges.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.PropositionalRule: ...
        Identity: ClassVar[type[_PropositionalRuleIdentity]]
        BottomLeft: ClassVar[type[_PropositionalRuleBottomLeft]]
        TopRight: ClassVar[type[_PropositionalRuleTopRight]]
        TopLeft: ClassVar[type[_PropositionalRuleTopLeft]]
        BottomRight: ClassVar[type[_PropositionalRuleBottomRight]]
        NotLeft: ClassVar[type[_PropositionalRuleNotLeft]]
        NotRight: ClassVar[type[_PropositionalRuleNotRight]]
        IffLeft: ClassVar[type[_PropositionalRuleIffLeft]]
        IffRight: ClassVar[type[_PropositionalRuleIffRight]]
        AndLeft: ClassVar[type[_PropositionalRuleAndLeft]]
        AndRight: ClassVar[type[_PropositionalRuleAndRight]]
        OrLeft: ClassVar[type[_PropositionalRuleOrLeft]]
        OrRight: ClassVar[type[_PropositionalRuleOrRight]]
        OrRightFirst: ClassVar[type[_PropositionalRuleOrRightFirst]]
        OrRightSecond: ClassVar[type[_PropositionalRuleOrRightSecond]]
        ImpLeft: ClassVar[type[_PropositionalRuleImpLeft]]
        ImpRight: ClassVar[type[_PropositionalRuleImpRight]]
        ImpLeftAtom: ClassVar[type[_PropositionalRuleImpLeftAtom]]
        ImpLeftBottom: ClassVar[type[_PropositionalRuleImpLeftBottom]]
        ImpLeftTop: ClassVar[type[_PropositionalRuleImpLeftTop]]
        ImpLeftAnd: ClassVar[type[_PropositionalRuleImpLeftAnd]]
        ImpLeftOr: ClassVar[type[_PropositionalRuleImpLeftOr]]
        ImpLeftImp: ClassVar[type[_PropositionalRuleImpLeftImp]]
        ImpLeftNot: ClassVar[type[_PropositionalRuleImpLeftNot]]
        ImpLeftIff: ClassVar[type[_PropositionalRuleImpLeftIff]]

    class ModalStep:
        """One labelled inference in a replayed modal tableau.

        World and fact indices are zero-based and local to the branch. Facts are
        numbered in insertion order, starting with the antecedent and then the
        negated succedent formulas of the conclusion.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.ModalStep: ...
        Close: ClassVar[type[_ModalStepClose]]
        Propositional: ClassVar[type[_ModalStepPropositional]]
        Propagate: ClassVar[type[_ModalStepPropagate]]
        Witness: ClassVar[type[_ModalStepWitness]]

    class InferenceRule:
        """The rule declared at a proof node."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.InferenceRule: ...
        Propositional: ClassVar[type[_InferenceRulePropositional]]
        Modal: ClassVar[type[_InferenceRuleModal]]

    class ProofTree:
        """A proof node: its conclusion, declared inference, and premises in rule order."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.ProofTree: ...
        @property
        def conclusion(self, /) -> _LogicSequent.Sequent:
            """Conclusion sequent of this proof node."""
        @property
        def rule(self, /) -> _LogicSequent.InferenceRule:
            """Inference declared at this proof node."""
        @property
        def premises(self, /) -> list[_LogicSequent.ProofTree]:
            """Premise proofs, in rule order."""

    class KripkeModel:
        """A finite Kripke model with worlds numbered from zero.

        Construction does not validate the model; the verification functions
        report malformed shapes as errors and frame violations as False.
        """

        def __init__(
            self,
            /,
            accessibility: Sequence[Sequence[bool]],
            valuations: Sequence[Sequence[str]],
            root: int = 0,
        ) -> None:
            """Builds a model from a square accessibility matrix and one atom set per world."""
        @property
        def accessibility(self, /) -> list[list[bool]]:
            """`accessibility[world][successor]` records each directed edge."""
        @property
        def valuations(self, /) -> list[list[str]]:
            """The true atoms at each world, in lexicographic order."""
        @property
        def root(self, /) -> int:
            """The world at which a countermodel is checked."""
        @property
        def worlds(self, /) -> int:
            """Number of worlds in the model."""

    class SequentResult:
        """The result of a decision: either a proof or a refuting Kripke model."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicSequent.SequentResult: ...
        @property
        def kind(self, /) -> Literal["proof", "countermodel"]:
            """ "proof" or "countermodel"."""
        @property
        def is_proof(self, /) -> bool:
            """Whether the result certifies validity with a proof."""
        @property
        def proof(self, /) -> _LogicSequent.ProofTree | None:
            """Replayable proof, if the sequent is valid."""
        @property
        def countermodel(self, /) -> _LogicSequent.KripkeModel | None:
            """Finite countermodel, if the sequent is invalid."""

    @staticmethod
    def prove(
        sequent: _LogicSequent.Sequent,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> _LogicSequent.ProofTree | None:
        """Searches for a proof, returning None when the sequent is invalid.

        An exhausted limit raises instead of returning None.
        """

    @staticmethod
    def decide(
        sequent: _LogicSequent.Sequent,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> _LogicSequent.SequentResult:
        """Decides validity, returning a proof or a verified countermodel."""

    @staticmethod
    def verify_proof(
        sequent: _LogicSequent.Sequent,
        proof: _LogicSequent.ProofTree,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Checks the declared inference at every proof node without searching."""

    @staticmethod
    def evaluate_kripke(
        formula: _LogicSequent.Formula,
        model: _LogicSequent.KripkeModel,
        world: int,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Evaluates a formula at one world of a model valid for the given logic."""

    @staticmethod
    def verify_frame(
        model: _LogicSequent.KripkeModel,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Checks the frame and valuation conditions of a model for the given logic."""

    @staticmethod
    def verify_countermodel(
        sequent: _LogicSequent.Sequent,
        model: _LogicSequent.KripkeModel,
        logic: _LogicSequent.SequentLogic,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Checks that a model is valid for the logic and refutes the sequent at its root."""

class _LogicQe:
    """Exact quantifier elimination, Boolean games, and Craig interpolation."""

    class LinearTerm:
        """Affine integer form with arbitrary-precision coefficients.

        Parameters
        ----------
        constant : int, optional
            Constant summand (default zero).
        coefficients : dict[str, int], optional
            Integer coefficients indexed by variable name.
        """

        def __init__(
            self, /, constant: int | None = None, coefficients: dict[str, int] | None = None
        ) -> None: ...
        @staticmethod
        def variable(variable: _Variable) -> _LogicQe.LinearTerm:
            """Construct an affine term with one variable and coefficient one."""
        @property
        def constant(self, /) -> int:
            """Constant summand."""
        @property
        def coefficients(self, /) -> dict[str, int]:
            """Nonzero coefficients keyed by variable name."""

    class PresburgerFormula:
        """First-order formula over integers with affine predicates."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicQe.PresburgerFormula: ...
        @staticmethod
        def truth(value: bool) -> _LogicQe.PresburgerFormula:
            """Construct a Boolean constant."""
        @staticmethod
        def eq(left: _LogicQe.LinearTerm, right: _LogicQe.LinearTerm) -> _LogicQe.PresburgerFormula:
            """Assert equality of two affine terms."""
        @staticmethod
        def le(left: _LogicQe.LinearTerm, right: _LogicQe.LinearTerm) -> _LogicQe.PresburgerFormula:
            """Assert that the first affine term is at most the second."""
        @staticmethod
        def lt(left: _LogicQe.LinearTerm, right: _LogicQe.LinearTerm) -> _LogicQe.PresburgerFormula:
            """Assert that the first affine term is strictly less than the second."""
        @staticmethod
        def divides(divisor: int, term: _LogicQe.LinearTerm) -> _LogicQe.PresburgerFormula:
            """Assert that an integer divides the affine term."""
        @staticmethod
        def all_of(operands: Sequence[_LogicQe.PresburgerFormula]) -> _LogicQe.PresburgerFormula:
            """Conjoin all operands."""
        @staticmethod
        def any_of(operands: Sequence[_LogicQe.PresburgerFormula]) -> _LogicQe.PresburgerFormula:
            """Disjoin all operands."""
        def implies(self, /, consequent: _LogicQe.PresburgerFormula) -> _LogicQe.PresburgerFormula:
            """Construct material implication."""
        @staticmethod
        def exists(
            variable: _Variable, body: _LogicQe.PresburgerFormula
        ) -> _LogicQe.PresburgerFormula:
            """Bind an integer variable existentially."""
        @staticmethod
        def forall(
            variable: _Variable, body: _LogicQe.PresburgerFormula
        ) -> _LogicQe.PresburgerFormula:
            """Bind an integer variable universally."""
        @property
        def kind(
            self, /
        ) -> Literal[
            "true",
            "false",
            "eq",
            "le",
            "lt",
            "divides",
            "not",
            "and",
            "or",
            "implies",
            "exists",
            "forall",
        ]:
            """Top-level connective, quantifier, constant or predicate name."""
        @property
        def operands(self, /) -> list[_LogicQe.PresburgerFormula]:
            """Immediate subformulas, in operand order."""
        @property
        def variable(self, /) -> str | None:
            """Bound variable of a quantifier, if any."""
        @property
        def term(self, /) -> _LogicQe.LinearTerm | None:
            """Affine term of an atom, compared with zero or tested for divisibility."""
        @property
        def divisor(self, /) -> int | None:
            """Integer divisor of a divisibility atom, if any."""
        def __invert__(self, /) -> _LogicQe.PresburgerFormula: ...
        def __and__(self, other: _LogicQe.PresburgerFormula, /) -> _LogicQe.PresburgerFormula: ...
        def __or__(self, other: _LogicQe.PresburgerFormula, /) -> _LogicQe.PresburgerFormula: ...

    class AcfFormula:
        """First-order formula over an algebraically closed characteristic-zero field."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicQe.AcfFormula: ...
        @staticmethod
        def truth(value: bool) -> _LogicQe.AcfFormula:
            """Construct a Boolean constant."""
        @staticmethod
        def eq(polynomial: _ExactPolynomial) -> _LogicQe.AcfFormula:
            """Assert that a polynomial is zero."""
        @staticmethod
        def ne(polynomial: _ExactPolynomial) -> _LogicQe.AcfFormula:
            """Assert that a polynomial is nonzero."""
        @staticmethod
        def all_of(operands: Sequence[_LogicQe.AcfFormula]) -> _LogicQe.AcfFormula:
            """Conjoin all operands."""
        @staticmethod
        def any_of(operands: Sequence[_LogicQe.AcfFormula]) -> _LogicQe.AcfFormula:
            """Disjoin all operands."""
        def implies(self, /, consequent: _LogicQe.AcfFormula) -> _LogicQe.AcfFormula:
            """Construct material implication."""
        @staticmethod
        def exists(variable: _Variable, body: _LogicQe.AcfFormula) -> _LogicQe.AcfFormula:
            """Bind a field variable existentially."""
        @staticmethod
        def forall(variable: _Variable, body: _LogicQe.AcfFormula) -> _LogicQe.AcfFormula:
            """Bind a field variable universally."""
        @property
        def kind(
            self, /
        ) -> Literal[
            "true", "false", "eq", "ne", "not", "and", "or", "implies", "exists", "forall"
        ]:
            """Top-level connective, quantifier, constant or predicate name."""
        @property
        def operands(self, /) -> list[_LogicQe.AcfFormula]:
            """Immediate subformulas, in operand order."""
        @property
        def variable(self, /) -> str | None:
            """Bound variable of a quantifier, if any."""
        @property
        def polynomial(self, /) -> Polynomial | None:
            """Polynomial of an atomic equality or disequality, if any."""
        def __invert__(self, /) -> _LogicQe.AcfFormula: ...
        def __and__(self, other: _LogicQe.AcfFormula, /) -> _LogicQe.AcfFormula: ...
        def __or__(self, other: _LogicQe.AcfFormula, /) -> _LogicQe.AcfFormula: ...

    class QbfFormula:
        """Boolean game formula with propositional `BoolExpr` leaves."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicQe.QbfFormula: ...
        @staticmethod
        def matrix(expression: BoolExpr) -> _LogicQe.QbfFormula:
            """Embed an ordinary propositional formula as a leaf."""
        @staticmethod
        def all_of(operands: Sequence[_LogicQe.QbfFormula]) -> _LogicQe.QbfFormula:
            """Conjoin all operands."""
        @staticmethod
        def any_of(operands: Sequence[_LogicQe.QbfFormula]) -> _LogicQe.QbfFormula:
            """Disjoin all operands."""
        @staticmethod
        def exists(variable: str, body: _LogicQe.QbfFormula) -> _LogicQe.QbfFormula:
            """Bind a Boolean variable existentially."""
        @staticmethod
        def forall(variable: str, body: _LogicQe.QbfFormula) -> _LogicQe.QbfFormula:
            """Bind a Boolean variable universally."""
        def __invert__(self, /) -> _LogicQe.QbfFormula: ...
        def __and__(self, other: _LogicQe.QbfFormula, /) -> _LogicQe.QbfFormula: ...
        def __or__(self, other: _LogicQe.QbfFormula, /) -> _LogicQe.QbfFormula: ...

    class QbfDecision:
        """Truth value and winning strategy for a closed Boolean game."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicQe.QbfDecision: ...
        @property
        def value(self, /) -> bool:
            """Truth value of the sentence."""
        @property
        def strategy(self, /) -> _LogicQe.QbfStrategy:
            """Independently replayable strategy of the winning player."""

    class QbfStrategy:
        """Node of a Boolean-game certificate."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _LogicQe.QbfStrategy: ...
        @property
        def moves(self, /) -> list[tuple[int, _LogicQe.QbfStrategy]] | None:
            """Move and child pairs, or None for a terminal node."""

    @staticmethod
    def eliminate_presburger(
        formula: _LogicQe.PresburgerFormula, *, limits: _LogicLimits | None = None
    ) -> _LogicQe.PresburgerFormula:
        """Eliminate integer quantifiers, preserving free variables."""
    @staticmethod
    def decide_presburger(
        formula: _LogicQe.PresburgerFormula, *, limits: _LogicLimits | None = None
    ) -> bool:
        """Decide a closed integer sentence."""
    @staticmethod
    def existential_witness(
        formula: _LogicQe.PresburgerFormula, *, limits: _LogicLimits | None = None
    ) -> int | None:
        """Extract a witness for the outermost existential of a closed integer sentence."""
    @staticmethod
    def existential_witnesses(
        formula: _LogicQe.PresburgerFormula, *, limits: _LogicLimits | None = None
    ) -> list[tuple[str, int]] | None:
        """Extract jointly satisfying witnesses for the leading existential block."""
    @staticmethod
    def eliminate_acf(
        formula: _LogicQe.AcfFormula, *, limits: _LogicLimits | None = None
    ) -> _LogicQe.AcfFormula:
        """Eliminate field quantifiers, preserving the constructible set."""
    @staticmethod
    def decide_acf(formula: _LogicQe.AcfFormula, *, limits: _LogicLimits | None = None) -> bool:
        """Decide a closed sentence over algebraically closed characteristic-zero fields."""
    @staticmethod
    def decide_qbf(
        formula: _LogicQe.QbfFormula, *, limits: _LogicLimits | None = None
    ) -> _LogicQe.QbfDecision:
        """Decide a closed Boolean game and return a winning strategy certificate."""
    @staticmethod
    def verify_qbf_certificate(
        formula: _LogicQe.QbfFormula,
        decision: _LogicQe.QbfDecision,
        *,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Replay a Boolean-game certificate without invoking search."""
    @staticmethod
    def craig_interpolant(
        premise: BoolExpr, conclusion: BoolExpr, *, limits: _LogicLimits | None = None
    ) -> BoolExpr:
        """Project an entailing premise onto its vocabulary shared with the conclusion."""
    @staticmethod
    def verify_interpolant(
        premise: BoolExpr,
        conclusion: BoolExpr,
        interpolant: BoolExpr,
        *,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Check shared vocabulary and both implications of a candidate interpolant."""

class _LogicModule(Protocol):
    """The extension-owned symbolic logic namespaces."""

    LogicLimits: type[_LogicLimits]
    automata: type[_LogicAutomata]
    lambda_calc: type[_LogicLambdaCalc]
    qe: type[_LogicQe]
    rewriting: type[_LogicRewriting]
    sequent: type[_LogicSequent]

class _InferenceRulePropositional(_LogicSequent.InferenceRule):
    def __new__(cls, rule: _LogicSequent.PropositionalRule) -> _InferenceRulePropositional: ...
    @property
    def rule(self, /) -> _LogicSequent.PropositionalRule:
        """Propositional rule of the inference."""

class _InferenceRuleModal(_LogicSequent.InferenceRule):
    def __new__(cls, steps: Sequence[_LogicSequent.ModalStep]) -> _InferenceRuleModal: ...
    @property
    def steps(self, /) -> list[_LogicSequent.ModalStep]:
        """Labelled tableau steps in replay order."""

class _ModalStepClose(_LogicSequent.ModalStep):
    def __new__(cls, world: int, fact: int) -> _ModalStepClose: ...
    @property
    def world(self, /) -> int:
        """Index of the world on this branch."""
    @property
    def fact(self, /) -> int:
        """Index of the fact on this branch."""

class _ModalStepPropositional(_LogicSequent.ModalStep):
    def __new__(cls, world: int, fact: int) -> _ModalStepPropositional: ...
    @property
    def world(self, /) -> int:
        """Index of the world on this branch."""
    @property
    def fact(self, /) -> int:
        """Index of the fact on this branch."""

class _ModalStepPropagate(_LogicSequent.ModalStep):
    def __new__(cls, source: int, target: int, fact: int) -> _ModalStepPropagate: ...
    @property
    def source(self, /) -> int:
        """Index of the source world."""
    @property
    def target(self, /) -> int:
        """Index of the target world."""
    @property
    def fact(self, /) -> int:
        """Index of the fact on this branch."""

class _ModalStepWitness(_LogicSequent.ModalStep):
    def __new__(cls, world: int, fact: int) -> _ModalStepWitness: ...
    @property
    def world(self, /) -> int:
        """Index of the world on this branch."""
    @property
    def fact(self, /) -> int:
        """Index of the fact on this branch."""

class _PropositionalRuleIdentity(_LogicSequent.PropositionalRule):
    def __new__(cls, antecedent: int, succedent: int) -> _PropositionalRuleIdentity: ...
    @property
    def antecedent(self, /) -> int:
        """Index of the matching atom in the antecedent."""
    @property
    def succedent(self, /) -> int:
        """Index of the matching atom in the succedent."""

class _PropositionalRuleBottomLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleBottomLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleTopRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleTopRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleTopLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleTopLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleBottomRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleBottomRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleNotLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleNotLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleNotRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleNotRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleIffLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleIffLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleIffRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleIffRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleAndLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleAndLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleAndRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleAndRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleOrLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleOrLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleOrRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleOrRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleOrRightFirst(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleOrRightFirst: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleOrRightSecond(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleOrRightSecond: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeft(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeft: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpRight(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpRight: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftAtom(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int, atom: int) -> _PropositionalRuleImpLeftAtom: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""
    @property
    def atom(self, /) -> int:
        """Index of the antecedent atom discharged by this rule."""

class _PropositionalRuleImpLeftBottom(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftBottom: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftTop(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftTop: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftAnd(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftAnd: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftOr(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftOr: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftImp(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftImp: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftNot(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftNot: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""

class _PropositionalRuleImpLeftIff(_LogicSequent.PropositionalRule):
    def __new__(cls, principal: int) -> _PropositionalRuleImpLeftIff: ...
    @property
    def principal(self, /) -> int:
        """Index of the principal formula in the conclusion."""
