"""Type contracts for the native mathematical biology domains."""

from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import ClassVar, Literal, NoReturn, Protocol

from ._domain_stubs import (
    HopfResult,
    NlpProblem,
    PiecewiseValue,
    ReactionNetwork,
    RealAlgebraic,
    RealFormula,
    RouthTable,
    SdeSystem,
    StateSpace,
    _Scalar,
)
from ._math_ext_stubs import RealBall
from ._symrs import Expr, Matrix, Polynomial, RealRoot

_Variable = Expr | str
_Vector = Sequence[_Scalar]
_Matrix = Sequence[_Vector]
_MomentSource = Callable[[tuple[int, ...]], _Scalar | None]

class _BioModule(Protocol):
    """The extension-owned mathematical biology namespaces."""

    biophysics: type[_BioBiophysics]
    epidemiology: type[_BioEpidemiology]
    pharmacology: _BioPharmacology
    phylogenetics: type[_BioPhylogenetics]
    popgen: type[_BioPopgen]
    systems: type[_BioSystems]

class _BioPharmacology(Protocol):
    """Exact structural identifiability, pharmacokinetics, dosing, and allostery."""

    class RationalOde:
        """Model unknown constant parameters under rational dynamics.

        The analyses concern generic complex fibers with free initial states and
        known free inputs, not a particular dosing experiment or a positive-real
        parameter chamber.
        """
        def __init__(
            self,
            /,
            time: _Variable,
            dynamics: Sequence[tuple[_Variable, _Scalar]],
            parameters: Sequence[_Variable],
            inputs: Sequence[_Variable],
            readouts: Sequence[tuple[_Variable, _Scalar]],
        ) -> None:
            """Declare the model and its measured outputs.

            Parameters
            ----------
            time : Expr or str
                Independent time symbol.
            dynamics : sequence of pairs
                Distinct state symbols and their derivative expressions.
            parameters, inputs : sequence of Expr or str
                Unknown constant parameters and known free inputs, respectively.
            readouts : sequence of pairs
                Output symbols and corresponding rational expressions.
            """

        def analyze_local(
            self,
            /,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> _BioPharmacology.LocalAnalysis:
            """Compute exact generic local identifiability.

            Parameters
            ----------
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            LocalAnalysis
                Augmented rank and finite-ambiguity classifications.
            """

        def analyze_global(
            self,
            /,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> _BioPharmacology.GlobalAnalysis:
            """Compute exact generic global identifiability.

            Parameters
            ----------
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            GlobalAnalysis
                Generic number of values available to each parameter.
            """

        def input_output_characteristic_set(
            self,
            /,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> _BioPharmacology.InputOutputCharacteristicSet:
            """Eliminate hidden states on the generic regular locus.

            Parameters
            ----------
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            InputOutputCharacteristicSet
                Differential equations in outputs, inputs, time, and parameters.
            """

        def analyze_combination(
            self,
            /,
            combination: _Scalar,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> int | None:
            """Classify a rational combination by its generic parameter degree.

            Parameters
            ----------
            combination : Expr, str, int or Fraction
                Rational expression involving only model parameters.
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            int or None
                One for global uniqueness, greater than one for finite ambiguity, or None for unidentifiability.
            """

        def minimal_state_measurements(
            self,
            /,
            candidates: Sequence[_Variable],
            goal: _BioPharmacology.MeasurementGoal,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> list[str] | None:
            """Find a minimum-cardinality set of additional direct measurements.

            Parameters
            ----------
            candidates : sequence of Expr or str
                Distinct candidate states in tie-breaking order.
            goal : MeasurementGoal
                Require all parameters locally, or all parameters and free initial states.
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            list of str or None
                Chosen states in candidate order, or None if no subset meets the goal.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class IdentifiabilityLimits:
        """Control resources for exact structural analyses."""
        def __init__(
            self,
            /,
            *,
            max_jet_order: int | None = None,
            max_polynomial_terms: int | None = None,
            max_symbolic_work: int | None = None,
            max_measurement_subsets: int | None = None,
        ) -> None:
            """Set independent nonnegative caps; None retains the native default.

            Parameters
            ----------
            max_jet_order : int, optional
                Highest output jet order.
            max_polynomial_terms : int, optional
                Maximum polynomial term count.
            max_symbolic_work : int, optional
                Maximum symbolic work units.
            max_measurement_subsets : int, optional
                Maximum candidate subsets examined.
            """

    class MeasurementGoal:
        """Choose which unknown coordinates must be locally identifiable."""
        Parameters: ClassVar[_BioPharmacology.MeasurementGoal]
        AugmentedState: ClassVar[_BioPharmacology.MeasurementGoal]

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.MeasurementGoal:
            """Use a named goal to obtain this object."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class LocalAnalysis:
        """Report exact generic rank and finite ambiguity."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.LocalAnalysis:
            """Use ``RationalOde.analyze_local()`` or ``GlobalAnalysis.local`` to obtain this object."""

        @property
        def augmented_rank(self, /) -> int:
            """Exact rank of the augmented state-and-parameter jet Jacobian."""

        @property
        def augmented_dimension(self, /) -> int:
            """Number of states plus unknown parameters."""

        @property
        def jet_order(self, /) -> int:
            """Highest retained jet order."""

        @property
        def parameters(self, /) -> list[tuple[str, bool]]:
            """Pairs of parameter name and local identifiability, in model order."""

        def identifies_combination(
            self,
            /,
            combination: _Scalar,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> bool:
            """Test for finite ambiguity of a parameter combination.

            Parameters
            ----------
            combination : Expr, str, int or Fraction
                Rational expression involving only model parameters.
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            bool
                Whether the combination takes finitely many values on generic fibers.
            """

        def laurent_monomial_exponents(
            self,
            /,
            *,
            limits: _BioPharmacology.IdentifiabilityLimits | None = None,
        ) -> list[list[int]]:
            """Find identifiable Laurent monomial exponent directions.

            Parameters
            ----------
            limits : IdentifiabilityLimits, optional
                Override native resource caps. Exhaustion raises ValueError.

            Returns
            -------
            list of list of int
                Rational vector-space basis, not necessarily an integral lattice basis.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class GlobalAnalysis:
        """Report each parameter's generic degree over the output differential field."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.GlobalAnalysis:
            """Use ``RationalOde.analyze_global()`` to obtain this object."""

        @property
        def local(self, /) -> _BioPharmacology.LocalAnalysis:
            """Local rank report for the retained jets."""

        @property
        def parameters(self, /) -> list[tuple[str, int | None]]:
            """Pairs of parameter name and degree: 1 is unique; None is unidentifiable."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class InputOutputCharacteristicSet:
        """Represent the generic regular differential chain and output equations."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.InputOutputCharacteristicSet:
            """Use ``RationalOde.input_output_characteristic_set()`` to obtain this object."""

        @property
        def equations(self, /) -> list[Expr]:
            """Equations with output leaders and no hidden-state or localization jets."""

        @property
        def source_denominators(self, /) -> list[Expr]:
            """Normalized nonconstant denominators localized by the chain."""

        @property
        def chain_equations(self, /) -> list[Expr]:
            """The full chain, including parameter constancy, state and localization equations."""

        @property
        def non_degeneracy_conditions(self, /) -> list[Expr]:
            """Initials and separants required to be nonzero."""

        def coordinate(self, /, field: _Variable, order: int) -> Expr:
            """Obtain a named jet coordinate.

            Parameters
            ----------
            field : Expr or str
                Symbol of a declared model field.
            order : int
                Derivative count in the model's time coordinate.

            Returns
            -------
            Expr
                Symbol used by the chain for this derivative.
            """

        def reduce(self, /, expression: _Scalar) -> Expr:
            """Pseudo-reduce by the chain and its prolongations.

            Parameters
            ----------
            expression : Expr, str, int or Fraction
                Differential polynomial using the model's jet coordinates.

            Returns
            -------
            Expr
                Exact remainder on the regular locus.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class BindingReduction:
        """Choose quasi-equilibrium or quasi-steady-state closure for the bound complex."""
        QuasiEquilibrium: ClassVar[_BioPharmacology.BindingReduction]
        QuasiSteadyState: ClassVar[_BioPharmacology.BindingReduction]

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.BindingReduction:
            """Use a named closure to obtain this object."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class TmddRates:
        """Construct the three-state target-mediated drug disposition model."""
        def __init__(
            self,
            /,
            linear_elimination: _Scalar,
            association: _Scalar,
            dissociation: _Scalar,
            receptor_synthesis: _Scalar,
            receptor_degradation: _Scalar,
            complex_internalization: _Scalar,
        ) -> None:
            """Set the one-to-one binding model's rates.

            Parameters
            ----------
            linear_elimination : scalar
                Free-drug clearance rate.
            association, dissociation : scalar
                Reversible binding rate constants.
            receptor_synthesis, receptor_degradation : scalar
                Synthesis and first-order loss of free receptor.
            complex_internalization : scalar
                First-order removal rate of bound complex.
            """

        def rhs(self, /, states: Sequence[_Scalar], input: _Scalar) -> tuple[Expr, Expr, Expr]:
            """Form the full concentration dynamics.

            Parameters
            ----------
            states : sequence of three scalars
                Free drug, free receptor, and bound complex concentrations.
            input : scalar
                Known drug input in concentration per unit time.

            Returns
            -------
            tuple of Expr
                Derivatives in the same order.
            """

        def reduced_totals(
            self,
            /,
            closure: _BioPharmacology.BindingReduction,
            totals: Sequence[_Scalar],
            input: _Scalar,
        ) -> _BioPharmacology.ReducedTmdd:
            """Reduce to dynamics in total concentration coordinates.

            Parameters
            ----------
            closure : BindingReduction
                Quasi-equilibrium or quasi-steady-state closure.
            totals : sequence of two scalars
                Total drug and total receptor.
            input : scalar
                Known drug input in concentration per unit time.

            Returns
            -------
            ReducedTmdd
                Physical root and reduced total balances.
            """

        def reduced_wagner(
            self,
            /,
            closure: _BioPharmacology.BindingReduction,
            free_drug: _Scalar,
            total_receptor: _Scalar,
            input: _Scalar,
        ) -> _BioPharmacology.WagnerTmdd:
            """Reduce to Wagner coordinates while retaining binding inertia.

            Parameters
            ----------
            closure : BindingReduction
                Quasi-equilibrium or quasi-steady-state closure.
            free_drug, total_receptor : scalar
                Free drug and total receptor concentrations.
            input : scalar
                Known drug input in concentration per unit time.

            Returns
            -------
            WagnerTmdd
                Reconstruction and balances in Wagner coordinates.
            """

        def michaelis_menten_limit(
            self,
            /,
            closure: _BioPharmacology.BindingReduction,
            free_drug: _Scalar,
            fixed_total_receptor: _Scalar,
            input: _Scalar,
        ) -> _BioPharmacology.MichaelisMentenLimit:
            """Drop bound-drug inertia for a fixed receptor pool.

            Parameters
            ----------
            closure : BindingReduction
                Quasi-equilibrium or quasi-steady-state closure.
            free_drug, fixed_total_receptor : scalar
                Free drug concentration and constant total receptor.
            input : scalar
                Known drug input in concentration per unit time.

            Returns
            -------
            MichaelisMentenLimit
                Reduced derivative, capacity, affinity, and relative error bound.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class ReducedTmdd:
        """Represent reduction and reconstruction in total concentration coordinates."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.ReducedTmdd:
            """Use ``TmddRates.reduced_totals()`` to obtain this object."""

        @property
        def concentrations(self, /) -> tuple[Expr, Expr, Expr]:
            """Free drug, free receptor, and bound complex."""

        @property
        def total_rhs(self, /) -> tuple[Expr, Expr]:
            """Total drug and total receptor derivatives."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class WagnerTmdd:
        """Represent exact reduced dynamics with binding inertia retained."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.WagnerTmdd:
            """Use ``TmddRates.reduced_wagner()`` to obtain this object."""

        @property
        def complex(self, /) -> Expr:
            """Bound complex concentration."""

        @property
        def free_drug_rhs(self, /) -> Expr:
            """Free drug derivative including bound-drug inertia."""

        @property
        def total_receptor_rhs(self, /) -> Expr:
            """Total receptor derivative."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class MichaelisMentenLimit:
        """Represent the fixed-receptor, negligible-inertia limit."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.MichaelisMentenLimit:
            """Use ``TmddRates.michaelis_menten_limit()`` to obtain this object."""

        @property
        def affinity(self, /) -> Expr:
            """Effective affinity of the selected binding closure."""

        @property
        def maximum_elimination(self, /) -> Expr:
            """Maximum target-mediated elimination rate."""

        @property
        def free_drug_rhs(self, /) -> Expr:
            """Free drug derivative in the negligible-inertia limit."""

        @property
        def relative_inertia_bound(self, /) -> Expr:
            """Relative error bound against the Wagner derivative with that pool held fixed."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class RepeatedRegimen:
        """One dose per interval in a linear one-compartment model."""
        def __init__(
            self,
            /,
            dose: _Scalar,
            interval: _Scalar,
            volume: _Scalar,
            elimination_rate: _Scalar,
        ) -> None:
            """Set the positive periodic regimen parameters.

            Parameters
            ----------
            dose, interval, volume, elimination_rate : scalar
                Dose amount, spacing, central volume, and first-order elimination rate.
            """

        def steady_state(self, /, route: _BioPharmacology.RepeatedRoute) -> _BioPharmacology.SteadyStatePk:
            """Obtain exact periodic steady-state metrics.

            Parameters
            ----------
            route : RepeatedRoute
                Bolus, infusion, or oral input profile.

            Returns
            -------
            SteadyStatePk
                Peak, trough, timing, and integrated exposure in one interval.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class RepeatedRoute:
        """Select a symbolic input route for repeated-dose steady state."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.RepeatedRoute:
            """Use a route factory to obtain this object."""

        @staticmethod
        def iv_bolus() -> _BioPharmacology.RepeatedRoute:
            """Use an instantaneous intravenous bolus."""

        @staticmethod
        def iv_infusion(duration: _Scalar) -> _BioPharmacology.RepeatedRoute:
            """Use a zero-order intravenous infusion.

            Parameters
            ----------
            duration : scalar
                Positive infusion duration not exceeding the regimen interval.

            Returns
            -------
            RepeatedRoute
                Intravenous infusion route.
            """

        @staticmethod
        def oral(absorption_rate: _Scalar, bioavailability: _Scalar) -> _BioPharmacology.RepeatedRoute:
            """Use a first-order depot without lag.

            Parameters
            ----------
            absorption_rate : scalar
                Positive absorption rate. Reuse the elimination expression for coincident rates.
            bioavailability : scalar
                Systemically available fraction in (0, 1].

            Returns
            -------
            RepeatedRoute
                Oral route.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class SteadyStatePk:
        """Periodic steady-state metrics over a dose interval."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.SteadyStatePk:
            """Use ``RepeatedRegimen.steady_state()`` to obtain this object."""

        @property
        def c_max(self, /) -> Expr:
            """Peak concentration."""

        @property
        def c_min(self, /) -> Expr:
            """Trough concentration."""

        @property
        def c_avg(self, /) -> Expr:
            """Mean concentration over an interval."""

        @property
        def auc_tau(self, /) -> Expr:
            """Area under the concentration curve over an interval."""

        @property
        def t_max(self, /) -> Expr:
            """Time after dose start of peak concentration."""

        @property
        def accumulation_ratio(self, /) -> Expr:
            """Steady-state peak divided by the peak of one isolated dose."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class ForwardSensitivity:
        """Three-state equations with parameter-major forward sensitivities."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.ForwardSensitivity:
            """Use ``ForwardSensitivity.derive()`` to obtain this object."""

        @property
        def state_rhs(self, /) -> tuple[Expr, Expr, Expr]:
            """Original three state derivatives."""

        @property
        def derivatives(self, /) -> list[tuple[Expr, Expr, Expr]]:
            """Sensitivity derivative triples in parameter order."""

        @staticmethod
        def derive(
            rhs: Sequence[_Scalar],
            states: Sequence[_Variable],
            parameters: Sequence[_Variable],
            sensitivities: Sequence[Sequence[_Variable]],
        ) -> _BioPharmacology.ForwardSensitivity:
            """Derive the exact forward variational equations.

            Parameters
            ----------
            rhs, states : sequences of length three
                State derivatives and corresponding distinct symbols.
            parameters : sequence of Expr or str
                Parameter symbols in requested order.
            sensitivities : sequence of symbol triples
                Distinct sensitivity coordinates for each parameter.

            Returns
            -------
            ForwardSensitivity
                State and parameter-major derivative expressions.
            """

        def emit_kernel(
            self,
            /,
            variables: Sequence[_Variable],
            prefix: str,
            *,
            language: Literal["c99", "rust"] = "c99",
        ) -> str:
            """Emit standalone scalar binary64 functions.

            Parameters
            ----------
            variables : sequence of Expr or str
                Full numeric input order, including any known inputs.
            prefix : str
                Identifier prefix used for the emitted state and sensitivity functions.
            language : {"c99", "rust"}
                Source language.

            Returns
            -------
            str
                Source code, not a certificate.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class BindingPolynomial:
        """Exact single-ligand binding polynomial from a concerted or sequential model."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.BindingPolynomial:
            """Use ``BindingPolynomial.mwc()`` or ``BindingPolynomial.knf()`` to obtain this object."""

        @staticmethod
        def mwc(
            sites: int,
            relaxed_kd: _Scalar,
            tense_kd: _Scalar,
            unliganded_ratio: _Scalar,
            *,
            max_degree: int | None = None,
        ) -> _BioPharmacology.BindingPolynomial:
            """Construct a concerted Monod-Wyman-Changeux binding model.

            Parameters
            ----------
            sites : int
                Number of ligand sites.
            relaxed_kd, tense_kd : exact scalar
                Positive dissociation constants in the relaxed and tense states.
            unliganded_ratio : exact scalar
                Nonnegative tense-to-relaxed unliganded population ratio.
            max_degree : int, optional
                Maximum polynomial degree; None uses the native default.

            Returns
            -------
            BindingPolynomial
                Exact partition function with two conformations.
            """

        @staticmethod
        def knf(
            step_kd: Iterable[_Scalar],
            *,
            max_degree: int | None = None,
        ) -> _BioPharmacology.BindingPolynomial:
            """Construct a sequential Koshland-Némethy-Filmer binding model.

            Parameters
            ----------
            step_kd : iterable of exact scalars
                Positive dissociation constants in binding-step order.
            max_degree : int, optional
                Maximum polynomial degree; None uses the native default.

            Returns
            -------
            BindingPolynomial
                Exact partition function including site multiplicities.
            """

        @property
        def sites(self, /) -> int:
            """Number of binding sites."""

        @property
        def partition(self, /) -> Expr:
            """Partition polynomial in the concentration symbol x."""

        def occupancy_expr(self, /, concentration: _Scalar) -> Expr:
            """Express fractional occupancy as a symbolic function.

            Parameters
            ----------
            concentration : Expr, str, int or Fraction
                Free ligand concentration.

            Returns
            -------
            Expr
                Mean bound sites divided by total sites.
            """

        def hill_expr(self, /, concentration: _Scalar) -> Expr:
            """Express the local Hill slope as a symbolic function.

            Parameters
            ----------
            concentration : Expr, str, int or Fraction
                Free ligand concentration.

            Returns
            -------
            Expr
                Derivative of log odds of occupancy against log concentration.
            """

        def certify(self, /, concentration: _Scalar) -> _BioPharmacology.BindingCertificate:
            """Certify binding moments at an exact concentration.

            Parameters
            ----------
            concentration : exact scalar
                Free ligand concentration.

            Returns
            -------
            BindingCertificate
                Exact partition sum, moments, occupancy and optional Hill slope.
            """

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class BindingCertificate:
        """Exact partition, occupancy, and fluctuation identities at one concentration."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.BindingCertificate:
            """Use ``BindingPolynomial.certify()`` to obtain this object."""

        @property
        def concentration(self, /) -> Fraction:
            """Exact ligand concentration."""

        @property
        def partition(self, /) -> Fraction:
            """Partition function evaluated at this concentration."""

        @property
        def mean_bound(self, /) -> Fraction:
            """Exact mean number of bound sites."""

        @property
        def variance_bound(self, /) -> Fraction:
            """Exact variance of the number of bound sites."""

        @property
        def fractional_occupancy(self, /) -> Fraction:
            """Mean bound sites divided by total sites."""

        @property
        def hill(self, /) -> _BioPharmacology.HillCertificate | None:
            """Local Hill slope, undefined at zero concentration."""

        def verify(self, /, model: _BioPharmacology.BindingPolynomial) -> None:
            """Replay the exact binding certificate.

            Parameters
            ----------
            model : BindingPolynomial
                Model that generated the certificate.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class HillCertificate:
        """Local Hill slope and exact comparison to independent binding."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.HillCertificate:
            """Use ``BindingCertificate.hill`` to obtain this object."""

        @property
        def slope(self, /) -> Fraction:
            """Log-odds derivative with respect to log concentration."""

        @property
        def versus_independent(self, /) -> Literal[-1, 0, 1]:
            """Comparison to a unit Hill slope: -1, 0, or 1."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class CompetitiveOccupancy:
        """Symbolic equilibrium fractions for mutually exclusive binding."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.CompetitiveOccupancy:
            """Use ``competitive_occupancy()`` to obtain this object."""

        @property
        def unbound(self, /) -> Expr:
            """Fraction of sites without ligand."""

        @property
        def bound(self, /) -> list[Expr]:
            """Per-ligand bound fractions, in input order."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    @staticmethod
    def competitive_occupancy(ligands: Sequence[tuple[_Scalar, _Scalar]]) -> _BioPharmacology.CompetitiveOccupancy:
        """Compute equilibrium occupancy of one shared site.

        Parameters
        ----------
        ligands : sequence of pairs
            Each pair is free concentration and positive dissociation constant.

        Returns
        -------
        CompetitiveOccupancy
            Unbound fraction and ligand-specific bound fractions.
        """

    class DoseResponse:
        """Monotone rational dose-response model."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.DoseResponse:
            """Use ``DoseResponse.hill()`` or ``DoseResponse.from_binding()`` to obtain this object."""

        @staticmethod
        def hill(
            emax: _Scalar,
            ec50: _Scalar,
            exponent: int,
            *,
            max_degree: int | None = None,
        ) -> _BioPharmacology.DoseResponse:
            """Construct an integer-exponent Hill dose-response curve.

            Parameters
            ----------
            emax : exact scalar
                Maximum fractional effect in (0, 1].
            ec50 : exact scalar
                Positive half-maximal dose.
            exponent : int
                Positive Hill exponent.
            max_degree : int, optional
                Maximum polynomial degree; None uses the native default.

            Returns
            -------
            DoseResponse
                Rational dose-response curve.
            """

        @staticmethod
        def from_binding(model: _BioPharmacology.BindingPolynomial, emax: _Scalar) -> _BioPharmacology.DoseResponse:
            """Scale the fractional occupancy of a binding model.

            Parameters
            ----------
            model : BindingPolynomial
                Underlying binding model.
            emax : exact scalar
                Maximum effect in (0, 1].

            Returns
            -------
            DoseResponse
                Rational dose-response curve.
            """

        @property
        def emax(self, /) -> Fraction:
            """Asymptotic maximal fractional effect."""

        def evaluate(self, /, dose: _Scalar) -> Fraction:
            """Evaluate the curve exactly at a rational dose.

            Parameters
            ----------
            dose : exact scalar
                Nonnegative dose.

            Returns
            -------
            Fraction
                Exact fraction.
            """

        def invert(self, /, effect: _Scalar) -> _BioPharmacology.DoseInversionCertificate:
            """Isolate the unique nonnegative finite dose attaining an effect.

            Parameters
            ----------
            effect : exact scalar
                Exact fractional effect in [0, emax).

            Returns
            -------
            DoseInversionCertificate
                Defining polynomial and isolated real algebraic dose.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class DoseInversionCertificate:
        """Exact certificate of a dose attaining a target effect."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.DoseInversionCertificate:
            """Use ``DoseResponse.invert()`` to obtain this object."""

        @property
        def effect(self, /) -> Fraction:
            """Exactly attained effect."""

        @property
        def dose(self, /) -> RealAlgebraic:
            """Unique nonnegative algebraic dose."""

        @property
        def equation(self, /) -> Expr:
            """Inversion polynomial in the dose symbol x."""

        def verify(self, /, model: _BioPharmacology.DoseResponse) -> None:
            """Replay this inversion against a dose-response model.

            Parameters
            ----------
            model : DoseResponse
                Model that generated the certificate.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    @staticmethod
    def bliss_independence(effects: Sequence[_Scalar]) -> Fraction:
        """Compute the expected effect under Bliss independence.

        Parameters
        ----------
        effects : sequence of two exact scalars
            Monotherapy fractional effects in [0, 1].

        Returns
        -------
        Fraction
            Exact fraction.
        """

    class BlissCertificate:
        """Exact observed-minus-expected effect under Bliss independence."""
        def __init__(self, /, effects: Sequence[_Scalar], observed: _Scalar) -> None:
            """Compare an observed combination effect to Bliss independence.

            Parameters
            ----------
            effects : sequence of two exact scalars
                Monotherapy fractional effects in [0, 1].
            observed : exact scalar
                Observed fractional effect in [0, 1].
            """

        @property
        def monotherapy_effects(self, /) -> tuple[Fraction, Fraction]:
            """Monotherapy effects in input order."""

        @property
        def observed(self, /) -> Fraction:
            """Observed combination effect."""

        @property
        def expected(self, /) -> Fraction:
            """Expected combination effect under independence."""

        @property
        def excess(self, /) -> Fraction:
            """Observed minus expected effect."""

        def verify(self, /) -> None:
            """Replay the exact Bliss comparison."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class LoeweIsobole:
        """Two-monotherapy dose additivity at a fixed positive effect."""
        def __init__(self, /, models: Sequence[_BioPharmacology.DoseResponse], effect: _Scalar) -> None:
            """Isolate each monotherapy's dose at the same target effect.

            Parameters
            ----------
            models : sequence of two DoseResponse
                Monotherapy models in axis order.
            effect : exact scalar
                Target effect.
            """

        @property
        def effect(self, /) -> Fraction:
            """Effect shared by both monotherapy intercepts."""

        @property
        def intercepts(self, /) -> tuple[_BioPharmacology.DoseInversionCertificate, _BioPharmacology.DoseInversionCertificate]:
            """First and second monotherapy doses and their proofs."""

        def second_dose_at(self, /, first_dose: _Scalar) -> RealAlgebraic:
            """Find the second dose on the additive line.

            Parameters
            ----------
            first_dose : exact scalar
                Nonnegative rational first dose no greater than its intercept.

            Returns
            -------
            RealAlgebraic
                Exact additive second dose.
            """

        def certify(self, /, doses: Sequence[_Scalar]) -> _BioPharmacology.LoeweCertificate:
            """Compare a dose pair to additivity.

            Parameters
            ----------
            doses : sequence of two exact scalars
                Nonnegative doses in axis order.

            Returns
            -------
            LoeweCertificate
                Exact combination index and comparison to one.
            """

        def verify(self, /, models: Sequence[_BioPharmacology.DoseResponse]) -> None:
            """Replay both monotherapy inversion certificates.

            Parameters
            ----------
            models : sequence of two DoseResponse
                Monotherapy models in axis order.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class LoeweCertificate:
        """Exact fixed-effect combination index and comparison to additivity."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.LoeweCertificate:
            """Use ``LoeweIsobole.certify()`` to obtain this object."""

        @property
        def doses(self, /) -> tuple[Fraction, Fraction]:
            """Dose pair in axis order."""

        @property
        def combination_index(self, /) -> RealAlgebraic:
            """Sum of doses divided by their corresponding monotherapy intercepts."""

        @property
        def versus_additivity(self, /) -> Literal[-1, 0, 1]:
            """Comparison of the combination index to one: -1, 0, or 1."""

        def verify(self, /, isobole: _BioPharmacology.LoeweIsobole) -> None:
            """Replay the fixed-effect comparison.

            Parameters
            ----------
            isobole : LoeweIsobole
                Isobole that generated the comparison.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class TherapeuticWindow:
        """Closed concentration window with exact nonnegative endpoints."""
        def __init__(self, /, minimum: _Scalar, maximum: _Scalar) -> None:
            """Set allowed trough and peak thresholds.

            Parameters
            ----------
            minimum, maximum : exact scalar
                Nonnegative thresholds in nondecreasing order.
            """

        @property
        def minimum(self, /) -> Fraction:
            """Inclusive lower concentration bound."""

        @property
        def maximum(self, /) -> Fraction:
            """Inclusive upper concentration bound."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class DosingRoute:
        """Input route for interval-certified steady-state pharmacokinetics."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.DosingRoute:
            """Use a route factory to obtain this object."""

        @property
        def kind(self, /) -> Literal["iv_bolus", "iv_infusion", "oral"]:
            """Input route label."""

        @staticmethod
        def iv_bolus() -> _BioPharmacology.DosingRoute:
            """Use an instantaneous intravenous bolus."""

        @staticmethod
        def iv_infusion(duration: RealBall) -> _BioPharmacology.DosingRoute:
            """Use a zero-order intravenous infusion.

            Parameters
            ----------
            duration : RealBall
                Closed interval enclosing positive infusion duration.

            Returns
            -------
            DosingRoute
                Intravenous infusion route.
            """

        @staticmethod
        def oral(absorption_rate: RealBall, bioavailability: RealBall) -> _BioPharmacology.DosingRoute:
            """Use first-order oral absorption without lag.

            Parameters
            ----------
            absorption_rate, bioavailability : RealBall
                Closed intervals for absorption rate and systemic fraction.

            Returns
            -------
            DosingRoute
                Oral route.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class DoseParameterBox:
        """Outward-rounded box of linear one-compartment regimen inputs."""
        def __init__(
            self,
            /,
            amount: RealBall,
            volume: RealBall,
            elimination_rate: RealBall,
            interval: RealBall,
            route: _BioPharmacology.DosingRoute,
        ) -> None:
            """Set regimen parameter enclosures and the administration route.

            Parameters
            ----------
            amount, volume, elimination_rate, interval : RealBall
                Closed enclosures for positive amount, volume, elimination rate, and dosing interval.
            route : DosingRoute
                Bolus, infusion, or oral input profile.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    @staticmethod
    def certify_therapeutic_window(
        parameters: _BioPharmacology.DoseParameterBox,
        window: _BioPharmacology.TherapeuticWindow,
        *,
        max_boxes: int | None = None,
        max_depth: int | None = None,
    ) -> _BioPharmacology.WindowOutcome:
        """Check the entire periodic cycle throughout an input parameter box.

        Parameters
        ----------
        parameters : DoseParameterBox
            Admissible model parameter enclosures.
        window : TherapeuticWindow
            Closed bounds on concentration.
        max_boxes, max_depth : int, optional
            Subdivision budgets. None retains the corresponding default.

        Returns
        -------
        WindowOutcome
            Certificate, strict rational counterexample, or inconclusive result.
        """

    class WindowOutcome:
        """Universal window result, counterexample, or inconclusive search."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.WindowOutcome:
            """Use ``certify_therapeutic_window()`` to obtain this object."""

        @property
        def status(self, /) -> Literal["certified", "violated", "inconclusive"]:
            """Whether the window is proved, is violated, or could not be decided."""

        @property
        def extrema(self, /) -> _BioPharmacology.ConcentrationExtrema | None:
            """Peak and trough enclosures over the whole box in the certified case."""

        @property
        def witness(self, /) -> _BioPharmacology.WindowWitness | None:
            """Strict rational parameter counterexample in the violated case."""

        @property
        def reason(self, /) -> Literal["box_limit", "depth_limit", "unresolved_point", "arithmetic"] | None:
            """Reason for an inconclusive result."""

        @property
        def arithmetic_error(self, /) -> str | None:
            """Arithmetic failure detail when reason is arithmetic."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class ConcentrationExtrema:
        """Certified enclosures of the cycle minimum and cycle maximum."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.ConcentrationExtrema:
            """Use ``WindowOutcome.extrema`` or ``WindowWitness.extrema`` to obtain this object."""

        @property
        def trough(self, /) -> RealBall:
            """Outward-rounded minimum concentration enclosure."""

        @property
        def peak(self, /) -> RealBall:
            """Outward-rounded maximum concentration enclosure."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class WindowWitness:
        """A rational regimen with a strict concentration-window violation."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.WindowWitness:
            """Use ``WindowOutcome.witness`` to obtain this object."""

        @property
        def point(self, /) -> _BioPharmacology.RationalDosePoint:
            """Counterexample parameters."""

        @property
        def extrema(self, /) -> _BioPharmacology.ConcentrationExtrema:
            """Rigorous enclosure at the witness parameters."""

        @property
        def violation(self, /) -> Literal["trough_below_minimum", "peak_above_maximum"]:
            """Which endpoint is strictly violated."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class RationalDosePoint:
        """Exact rational parameters of a point in a dose parameter box."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.RationalDosePoint:
            """Use ``WindowWitness.point`` to obtain this object."""

        @property
        def amount(self, /) -> Fraction:
            """Dose per interval."""

        @property
        def volume(self, /) -> Fraction:
            """Central volume."""

        @property
        def elimination_rate(self, /) -> Fraction:
            """First-order elimination rate."""

        @property
        def interval(self, /) -> Fraction:
            """Time between doses."""

        @property
        def route(self, /) -> Literal["iv_bolus", "iv_infusion", "oral"]:
            """Input route label."""

        @property
        def duration(self, /) -> Fraction | None:
            """Infusion duration, or None for other routes."""

        @property
        def absorption_rate(self, /) -> Fraction | None:
            """Oral absorption rate, or None for other routes."""

        @property
        def bioavailability(self, /) -> Fraction | None:
            """Oral bioavailability, or None for other routes."""

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class BolusInterval:
        """Fixed duration or interval decision variable with a positive lower bound."""
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPharmacology.BolusInterval:
            """Use a duration factory to obtain this object."""

        @staticmethod
        def fixed(duration: _Scalar) -> _BioPharmacology.BolusInterval:
            """Use a fixed elimination interval.

            Parameters
            ----------
            duration : scalar
                Positive duration expression involving at most fixed parameters.

            Returns
            -------
            BolusInterval
                Fixed interval.
            """

        @staticmethod
        def decision(time: _Variable, minimum: _Scalar) -> _BioPharmacology.BolusInterval:
            """Use an interval duration decision variable.

            Parameters
            ----------
            time : Expr or str
                Interval decision symbol.
            minimum : exact scalar
                Positive lower bound on the interval.

            Returns
            -------
            BolusInterval
                Decision interval.
            """

        @property
        def kind(self, /) -> Literal["fixed", "decision"]:
            """Interval kind."""

        def _repr_latex_(self, /) -> str:
            """Render the symbolic result as LaTeX for Jupyter."""

    class BolusStage:
        """One bolus followed by one elimination interval."""
        def __init__(
            self,
            /,
            dose: _Variable,
            interval: _BioPharmacology.BolusInterval,
            next_trough: _Variable,
            cost: _Scalar | None = None,
            feedback: _Scalar | None = None,
        ) -> None:
            """Set the stage variables, stage objective, and optional feedback.

            Parameters
            ----------
            dose, next_trough : Expr or str
                Decision symbols for this bolus and the next trough.
            interval : BolusInterval
                Fixed or decision interval.
            cost : scalar, optional
                Stage objective contribution; defaults to zero.
            feedback : scalar, optional
                Causal expression constraining the dose.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

    class BolusSchedule:
        """Finite one-compartment bolus schedule with optional adaptive feedback."""
        def __init__(
            self,
            /,
            initial_trough: _Variable,
            initial_concentration: _Scalar,
            volume: _Scalar,
            elimination_rate: _Scalar,
            stages: Sequence[_BioPharmacology.BolusStage],
            *,
            fixed_parameters: Sequence[_Variable] = (),
            policy_parameters: Sequence[_Variable] = (),
            terminal_cost: _Scalar | None = None,
        ) -> None:
            """Define a finite schedule and the optimization coordinates.

            Parameters
            ----------
            initial_trough : Expr or str
                Initial trough variable.
            initial_concentration, volume, elimination_rate : scalar
                Initial concentration, positive volume, and positive elimination rate.
            stages : sequence of BolusStage
                Nonempty schedule in time order.
            fixed_parameters, policy_parameters : sequence of Expr or str, optional
                Known symbolic parameters and adjustable policy parameters, respectively.
            terminal_cost : scalar, optional
                Objective at the final trough; defaults to zero.
            """

        def nlp(self, /, window: _BioPharmacology.TherapeuticWindow) -> NlpProblem:
            """Form exact sparse trajectory and window constraints.

            Parameters
            ----------
            window : TherapeuticWindow
                Allowed concentrations during the scheduled intervals.

            Returns
            -------
            NlpProblem
                Native sparse problem, with KKT construction through kkt_system.
            """

        def _repr_html_(self, /) -> str:
            """Render the report as an HTML fragment for Jupyter."""

class _BioBiophysics:
    """Exact chain, cable, neural, and ordered-matching models."""

    class CableBoundary:
        """Boundary condition at both cable ends."""

        Clamped: ClassVar[_BioBiophysics.CableBoundary]
        Sealed: ClassVar[_BioBiophysics.CableBoundary]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.CableBoundary: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class PassiveCable:
        """Passive cable impulse and resolvent kernels."""

        def __init__(self, /, diffusivity: _Scalar, decay: _Scalar) -> None: ...
        def whole_line_impulse(self, /, displacement: _Scalar, time: _Scalar) -> Expr: ...
        def whole_line_resolvent(self, /, displacement: _Scalar, laplace: _Scalar) -> Expr: ...
        def interval_resolvent(
            self,
            /,
            boundary: _BioBiophysics.CableBoundary,
            length: _Scalar,
            left: _Scalar,
            right: _Scalar,
            laplace: _Scalar,
        ) -> Expr: ...

    class HelixPartition:
        """Finite-chain partition sum and first unnormalized bound-site moment."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.HelixPartition: ...
        @property
        def partition_sum(self, /) -> Expr: ...
        @property
        def weighted_bound_sites(self, /) -> Expr: ...
        def helicity(self, /) -> Expr | None: ...
        def _repr_html_(self, /) -> str: ...

    class PolandScheragaEnds:
        """Whether the end sites of a nonempty chain must be bound."""

        Free: ClassVar[_BioBiophysics.PolandScheragaEnds]
        Bound: ClassVar[_BioBiophysics.PolandScheragaEnds]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.PolandScheragaEnds: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class MatchingAsymptotic:
        """The certified singularity and exact leading amplitude."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.MatchingAsymptotic: ...
        @property
        def singularity(self, /) -> RealRoot: ...
        @property
        def amplitude(self, /) -> tuple[Expr, Expr]: ...

    class FastState:
        """Coordinate evolving in the fast layer."""

        First: ClassVar[_BioBiophysics.FastState]
        Second: ClassVar[_BioBiophysics.FastState]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.FastState: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class FastCriticalManifold:
        """Fast residual and transverse eigenvalue."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioBiophysics.FastCriticalManifold: ...
        @property
        def residual(self, /) -> Expr: ...
        @property
        def normal_eigenvalue(self, /) -> Expr: ...

    class PlanarSystem:
        """Exact two-dimensional vector field and its ordered coordinates."""

        def __init__(self, /, states: Sequence[_Variable], field: _Vector) -> None: ...
        @property
        def states(self, /) -> tuple[str, str]: ...
        @property
        def nullcline_residuals(self, /) -> tuple[Expr, Expr]: ...
        def fast_critical_manifold(
            self, /, fast: _BioBiophysics.FastState
        ) -> _BioBiophysics.FastCriticalManifold: ...
        def hopf_coefficient_at(
            self, /, equilibrium: _Vector, omega: _Scalar, mode: _Matrix
        ) -> HopfResult: ...

    class Conductance:
        """Maximal conductance and reversal potential."""

        def __init__(self, /, conductance: _Scalar, reversal: _Scalar) -> None: ...
        @property
        def conductance(self, /) -> Expr: ...
        @property
        def reversal(self, /) -> Expr: ...

    class Membrane:
        """Applied current, capacitance, and ungated leak."""

        def __init__(
            self, /, drive: _Scalar, capacitance: _Scalar, leak: _BioBiophysics.Conductance
        ) -> None: ...
        @property
        def drive(self, /) -> Expr: ...
        @property
        def capacitance(self, /) -> Expr: ...
        @property
        def leak(self, /) -> _BioBiophysics.Conductance: ...

    class MorrisLecar:
        """Planar conductance-based parameters; activation pairs are midpoint and width."""

        def __init__(
            self,
            /,
            membrane: _BioBiophysics.Membrane,
            inward: _BioBiophysics.Conductance,
            outward: _BioBiophysics.Conductance,
            inward_activation: _Vector,
            outward_activation: _Vector,
            recovery_rate: _Scalar,
        ) -> None: ...
        @property
        def membrane(self, /) -> _BioBiophysics.Membrane: ...
        @property
        def inward(self, /) -> _BioBiophysics.Conductance: ...
        @property
        def outward(self, /) -> _BioBiophysics.Conductance: ...
        @property
        def inward_midpoint(self, /) -> Expr: ...
        @property
        def inward_width(self, /) -> Expr: ...
        @property
        def outward_midpoint(self, /) -> Expr: ...
        @property
        def outward_width(self, /) -> Expr: ...
        @property
        def recovery_rate(self, /) -> Expr: ...
        def system(self, /, states: Sequence[_Variable]) -> _BioBiophysics.PlanarSystem: ...

    class ReducedHodgkinHuxley:
        """Reduced conductance-based parameters; the inactivation pair is offset and slope."""

        def __init__(
            self,
            /,
            membrane: _BioBiophysics.Membrane,
            inward: _BioBiophysics.Conductance,
            outward: _BioBiophysics.Conductance,
            inward_activation: _Scalar,
            inactivation: _Vector,
            outward_opening: _Scalar,
            outward_closing: _Scalar,
        ) -> None: ...
        @property
        def membrane(self, /) -> _BioBiophysics.Membrane: ...
        @property
        def inward(self, /) -> _BioBiophysics.Conductance: ...
        @property
        def outward(self, /) -> _BioBiophysics.Conductance: ...
        @property
        def inward_activation(self, /) -> Expr: ...
        @property
        def inactivation_offset(self, /) -> Expr: ...
        @property
        def inactivation_slope(self, /) -> Expr: ...
        @property
        def outward_opening(self, /) -> Expr: ...
        @property
        def outward_closing(self, /) -> Expr: ...
        def system(self, /, states: Sequence[_Variable]) -> _BioBiophysics.PlanarSystem: ...

    class WilsonCowanPopulation:
        """Parameters of one population in the Wilson-Cowan field."""

        def __init__(
            self,
            /,
            time_constant: _Scalar,
            refractory: _Scalar,
            excitatory_gain: _Scalar,
            inhibitory_gain: _Scalar,
            drive: _Scalar,
            slope: _Scalar,
            threshold: _Scalar,
        ) -> None: ...
        @property
        def time_constant(self, /) -> Expr: ...
        @property
        def refractory(self, /) -> Expr: ...
        @property
        def excitatory_gain(self, /) -> Expr: ...
        @property
        def inhibitory_gain(self, /) -> Expr: ...
        @property
        def drive(self, /) -> Expr: ...
        @property
        def slope(self, /) -> Expr: ...
        @property
        def threshold(self, /) -> Expr: ...

    @staticmethod
    def fitzhugh_nagumo(
        states: Sequence[_Variable],
        drive: _Scalar,
        offset: _Scalar,
        damping: _Scalar,
        recovery_rate: _Scalar,
    ) -> _BioBiophysics.PlanarSystem: ...
    @staticmethod
    def wilson_cowan(
        states: Sequence[_Variable],
        excitatory: _BioBiophysics.WilsonCowanPopulation,
        inhibitory: _BioBiophysics.WilsonCowanPopulation,
    ) -> _BioBiophysics.PlanarSystem: ...
    @staticmethod
    def zimm_bragg(
        length: int, initiation: _Scalar, propagation: _Scalar
    ) -> _BioBiophysics.HelixPartition: ...
    @staticmethod
    def poland_scheraga(
        length: int,
        bound_weight: _Scalar,
        ends: _BioBiophysics.PolandScheragaEnds,
        loop_weight: Callable[[int], _Scalar],
    ) -> _BioBiophysics.HelixPartition: ...
    @staticmethod
    def noncrossing_matching_count(length: int, minimum_interior: int) -> int: ...
    @staticmethod
    def noncrossing_perfect_matching_count(pairs: int) -> int: ...
    @staticmethod
    def noncrossing_matching_ogf(minimum_interior: int, variable: _Variable) -> Expr: ...
    @staticmethod
    def maximum_noncrossing_matching(
        length: int, minimum_interior: int, edges: Sequence[tuple[int, int]]
    ) -> int: ...
    @staticmethod
    def noncrossing_matching_asymptotic(
        minimum_interior: int, variable: _Variable, *, max_degree: int | None = None
    ) -> _BioBiophysics.MatchingAsymptotic: ...
    @staticmethod
    def fjc_extension_fraction(load: _Scalar) -> PiecewiseValue: ...
    @staticmethod
    def fjc_extension_series(order: int) -> list[Fraction]: ...
    @staticmethod
    def fjc_linear_extension_approximation(load: _Scalar) -> Expr: ...
    @staticmethod
    def fjc_mean_square_end_to_end(link_count: int, link_length: _Scalar) -> Expr: ...
    @staticmethod
    def wlc_mean_square_end_to_end(contour: _Scalar, persistence: _Scalar) -> Expr: ...
    @staticmethod
    def wlc_linear_response_force_approximation(
        contour: _Scalar, persistence: _Scalar, fraction: _Scalar
    ) -> Expr: ...
    @staticmethod
    def wlc_gaussian_force_approximation(fraction: _Scalar) -> Expr: ...
    @staticmethod
    def wlc_marko_siggia_force_approximation(fraction: _Scalar) -> Expr: ...
    @staticmethod
    def thermodynamic_extension_series(order: int) -> list[Fraction]: ...

class _BioEpidemiology:
    """Compartmental disease and ecological population dynamics."""

    class CompartmentalModel:
        """Ordered uninfected and infected state coordinates and their exact field."""

        def __init__(
            self,
            /,
            uninfected: Sequence[_Variable],
            infected: Sequence[_Variable],
            uninfected_field: _Vector,
            new_infections: _Vector,
            net_transitions: _Vector,
        ) -> None: ...
        @property
        def states(self, /) -> list[str]: ...
        @property
        def field(self, /) -> list[Expr]: ...
        def with_nonnegative_constraints(
            self, /, conditions: _Vector
        ) -> _BioEpidemiology.CompartmentalModel: ...
        def disease_free(
            self, /, uninfected_point: _Vector
        ) -> _BioEpidemiology.DiseaseFreeLinearization: ...
        def endemic(self, /, point: _Vector) -> _BioEpidemiology.Equilibrium: ...
        def endemic_locus(self, /) -> RealFormula: ...
        def subthreshold_coexistence_region(
            self, /, uninfected_point: _Vector, endemic_point: _Vector
        ) -> RealFormula: ...
        def backward_bifurcation(
            self,
            /,
            uninfected_path: _Vector,
            parameter: _Variable,
            critical: _Scalar,
            right: _Vector,
            left: _Vector,
        ) -> _BioEpidemiology.BackwardBifurcation: ...

    class Equilibrium:
        """The candidate point, its Jacobian, and exact feasibility conditions."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioEpidemiology.Equilibrium: ...
        @property
        def point(self, /) -> list[Expr]: ...
        @property
        def jacobian(self, /) -> list[list[Expr]]: ...
        @property
        def feasibility(self, /) -> RealFormula: ...
        def routh(self, /) -> RouthTable: ...
        def strict_stability_region(self, /) -> RealFormula: ...

    class InteriorEquilibriumFamily:
        """An interior equilibrium family with free state coordinates and exact feasibility conditions."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _BioEpidemiology.InteriorEquilibriumFamily: ...
        @property
        def point(self, /) -> list[Expr]: ...
        @property
        def parameters(self, /) -> list[str]: ...
        @property
        def feasibility(self, /) -> RealFormula: ...
        def _repr_html_(self, /) -> str: ...

    class DiseaseFreeLinearization:
        """Disease-free linearization and its next-generation matrix."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _BioEpidemiology.DiseaseFreeLinearization: ...
        @property
        def equilibrium(self, /) -> _BioEpidemiology.Equilibrium: ...
        @property
        def infection_jacobian(self, /) -> list[list[Expr]]: ...
        @property
        def transition_jacobian(self, /) -> list[list[Expr]]: ...
        @property
        def next_generation_matrix(self, /) -> list[list[Expr]]: ...
        @property
        def admissibility(self, /) -> RealFormula: ...
        def characteristic_polynomial(self, /, variable: _Variable) -> Expr: ...
        def perron_root_relation(self, /, variable: _Variable) -> RealFormula: ...
        def reproduction_number_at(
            self, /, sample: dict[_Variable, _Scalar]
        ) -> _BioEpidemiology.PerronRoot: ...

    class PerronRoot:
        """Certified real reproduction-number root and algebraic multiplicity."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioEpidemiology.PerronRoot: ...
        @property
        def value(self, /) -> RealAlgebraic: ...
        @property
        def multiplicity(self, /) -> int: ...

    class BackwardBifurcation:
        """Crossing and curvature coefficients and their domain."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioEpidemiology.BackwardBifurcation: ...
        @property
        def crossing(self, /) -> Expr: ...
        @property
        def curvature(self, /) -> Expr: ...
        @property
        def region(self, /) -> RealFormula: ...

    class SeirRates:
        """Exact contact, progression, recovery, and turnover parameters."""

        def __init__(
            self, /, contact: _Scalar, progression: _Scalar, recovery: _Scalar, turnover: _Scalar
        ) -> None: ...
        @property
        def contact(self, /) -> Expr: ...
        @property
        def progression(self, /) -> Expr: ...
        @property
        def recovery(self, /) -> Expr: ...
        @property
        def turnover(self, /) -> Expr: ...

    class LotkaVolterra:
        """Multispecies Lotka-Volterra vector field."""

        def __init__(
            self, /, states: Sequence[_Variable], growth: _Vector, interactions: _Matrix
        ) -> None: ...
        @property
        def field(self, /) -> list[Expr]: ...
        def interior_equilibrium(self, /) -> _BioEpidemiology.Equilibrium: ...
        def interior_equilibrium_family(
            self, /
        ) -> _BioEpidemiology.InteriorEquilibriumFamily: ...

    class ReplicatorMutator:
        """Frequency dynamics with a row-stochastic mutation matrix."""

        def __init__(self, /, frequency: _Vector, fitness: _Vector, mutation: _Matrix) -> None: ...
        @property
        def field(self, /) -> list[Expr]: ...
        @property
        def admissibility(self, /) -> RealFormula: ...

    class PriceDecomposition:
        """Weighted mean change and its between/within components."""

        def __init__(
            self,
            /,
            weights: _Vector,
            contribution: _Vector,
            ancestral: _Vector,
            descendant: _Vector,
        ) -> None: ...
        @property
        def change(self, /) -> Expr: ...
        @property
        def between(self, /) -> Expr: ...
        @property
        def within(self, /) -> Expr: ...
        @property
        def admissibility(self, /) -> RealFormula: ...

    class AdaptiveDerivatives:
        """Exact local derivatives of an invasion expression."""

        def __init__(
            self, /, invasion: _Scalar, resident: _Variable, candidate: _Variable
        ) -> None: ...
        @property
        def gradient(self, /) -> Expr: ...
        @property
        def convergence_slope(self, /) -> Expr: ...
        @property
        def invasion_curvature(self, /) -> Expr: ...
        def local_noninvasion_region(self, /) -> RealFormula: ...
        def convergence_stability_region(self, /) -> RealFormula: ...
        def attracting_noninvasion_region(self, /) -> RealFormula: ...

    @staticmethod
    def sis(
        infected: _Variable, contact: _Scalar, recovery: _Scalar
    ) -> _BioEpidemiology.CompartmentalModel: ...
    @staticmethod
    def sir(
        recovered: _Variable,
        infected: _Variable,
        contact: _Scalar,
        recovery: _Scalar,
        turnover: _Scalar,
    ) -> _BioEpidemiology.CompartmentalModel: ...
    @staticmethod
    def seir(
        recovered: _Variable,
        exposed: _Variable,
        infected: _Variable,
        rates: _BioEpidemiology.SeirRates,
    ) -> _BioEpidemiology.CompartmentalModel: ...

class _BioPhylogenetics:
    """Reversible DNA models, Fourier transforms, quartet invariants, and tree likelihoods."""

    class GroupModel:
        """Group-based substitution alphabet and its Hadamard transform."""

        Cfn: ClassVar[_BioPhylogenetics.GroupModel]
        Jc69: ClassVar[_BioPhylogenetics.GroupModel]
        K80: ClassVar[_BioPhylogenetics.GroupModel]
        K3p: ClassVar[_BioPhylogenetics.GroupModel]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPhylogenetics.GroupModel: ...
        @property
        def states(self, /) -> int: ...
        def forward(self, /, probabilities: _Vector) -> list[Expr]: ...
        def inverse(self, /, coordinates: _Vector) -> list[Expr]: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class QuartetSplit:
        """Unrooted splits of four leaves."""

        AbCd: ClassVar[_BioPhylogenetics.QuartetSplit]
        AcBd: ClassVar[_BioPhylogenetics.QuartetSplit]
        AdBc: ClassVar[_BioPhylogenetics.QuartetSplit]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPhylogenetics.QuartetSplit: ...
        def monomial(
            self, /, model: _BioPhylogenetics.GroupModel, index: Sequence[int]
        ) -> Expr: ...
        def invariants(
            self,
            /,
            model: _BioPhylogenetics.GroupModel,
            indices: Sequence[Sequence[int]],
            limits: _BioPhylogenetics.GroebnerLimits | None = None,
        ) -> list[Polynomial]: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class GroebnerLimits:
        """Finite work limits for quartet implicitization."""

        def __init__(
            self,
            /,
            *,
            max_generators: int | None = None,
            max_variables: int | None = None,
            max_critical_pairs: int | None = None,
            max_reduction_steps: int | None = None,
            max_terms_per_polynomial: int | None = None,
            max_total_basis_terms: int | None = None,
            max_coefficient_bits: int | None = None,
        ) -> None: ...
        @property
        def max_generators(self, /) -> int: ...
        @property
        def max_variables(self, /) -> int: ...
        @property
        def max_critical_pairs(self, /) -> int: ...
        @property
        def max_reduction_steps(self, /) -> int: ...
        @property
        def max_terms_per_polynomial(self, /) -> int: ...
        @property
        def max_total_basis_terms(self, /) -> int: ...
        @property
        def max_coefficient_bits(self, /) -> int: ...

    class DnaModel:
        """Unbuilt DNA substitution family configuration."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def jc69(rate: _Scalar) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def k80(transition: _Scalar, transversion: _Scalar) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def f81(weights: _Vector, exchangeability: _Scalar) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def hky85(
            weights: _Vector, kappa: _Scalar, transversion: _Scalar
        ) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def tn93(
            weights: _Vector, purine: _Scalar, pyrimidine: _Scalar, transversion: _Scalar
        ) -> _BioPhylogenetics.DnaModel: ...
        @staticmethod
        def gtr(weights: _Vector, exchangeabilities: _Vector) -> _BioPhylogenetics.DnaModel: ...
        def build(self, /) -> _BioPhylogenetics.ReversibleDna: ...

    class ReversibleDna:
        """Exact rate, transition, and resolvent matrices for a reversible DNA model."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPhylogenetics.ReversibleDna: ...
        @property
        def stationary(self, /) -> list[Expr]: ...
        def generator(self, /) -> list[list[Expr]]: ...
        def balance_residuals(self, /) -> list[list[Expr]]: ...
        def expected_substitutions(self, /, time: _Scalar) -> Expr: ...
        def transition(self, /, time: _Scalar) -> list[list[Expr]]: ...
        def transition_resolvent(self, /, laplace: _Scalar) -> list[list[Expr]]: ...

    class LikelihoodTree:
        """Pruning over a two- or four-state alphabet."""

        def _repr_svg_(self, /) -> str:
            """Return SVG for notebook display."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPhylogenetics.LikelihoodTree: ...
        @staticmethod
        def leaf(observation: _Vector) -> _BioPhylogenetics.LikelihoodTree: ...
        @staticmethod
        def branch(
            children: Sequence[tuple[_Matrix, _BioPhylogenetics.LikelihoodTree]],
            *,
            states: Literal[2, 4],
        ) -> _BioPhylogenetics.LikelihoodTree: ...
        @property
        def states(self, /) -> int: ...
        def site_likelihood(self, /, root_distribution: _Vector) -> Expr: ...

    @staticmethod
    def identifiable_cfn_split(pairs: _Vector) -> _BioPhylogenetics.QuartetSplit | None: ...

class _BioPopgen:
    """Exact allele-frequency diffusions, neutral coalescents, demography, and linkage."""

    class FrequencyDrift:
        """Directional drift and recurrent mutation coefficients."""

        def __init__(self, /, genic: _Scalar, gain: _Scalar, loss: _Scalar) -> None: ...
        @staticmethod
        def neutral() -> _BioPopgen.FrequencyDrift: ...

    class FrequencyDiffusion:
        """One-dimensional frequency diffusion with variance c*x*(1-x)."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPopgen.FrequencyDiffusion: ...
        @staticmethod
        def wright_fisher(gene_copies: _Scalar) -> _BioPopgen.FrequencyDiffusion: ...
        @staticmethod
        def moran(gene_copies: _Scalar) -> _BioPopgen.FrequencyDiffusion: ...
        @property
        def variance_rate(self, /) -> Expr: ...
        def sde(
            self, /, state: _Variable, time: _Variable, drift: _BioPopgen.FrequencyDrift
        ) -> SdeSystem: ...
        def fixation_probability(self, /, x: _Scalar, genic: _Scalar) -> Expr: ...
        def mean_absorption_time(self, /, x: _Scalar, genic: _Scalar) -> Expr: ...
        def conditional_time_to_fixation(self, /, x: _Scalar, genic: _Scalar) -> Expr: ...
        def conditional_time_to_loss(self, /, x: _Scalar, genic: _Scalar) -> Expr: ...
        def neutral_time_to_fixation(self, /, x: _Scalar) -> Expr: ...
        def neutral_time_to_loss(self, /, x: _Scalar) -> Expr: ...
        def stationary_density(self, /, x: _Scalar, drift: _BioPopgen.FrequencyDrift) -> Expr: ...
        def _repr_html_(self, /) -> str: ...

    class NeutralSpectrum:
        """Unfolded neutral frequency spectrum for at least two sampled leaves."""

        def __init__(self, /, sample: int) -> None: ...
        def expected_counts(self, /, theta: _Scalar) -> list[Expr]: ...
        def fay_wu_h_weights(self, /) -> list[Expr]: ...
        def neutrality_constants(self, /) -> _BioPopgen.NeutralityConstants: ...
        def tajima_d(self, /, counts: Sequence[int]) -> Expr: ...
        def normalized_fay_wu_h(self, /, counts: Sequence[int]) -> Expr: ...

    class NeutralityConstants:
        """Exact coefficients of the coalescent neutrality statistics."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPopgen.NeutralityConstants: ...
        @property
        def watterson(self, /) -> tuple[Expr, Expr]: ...
        @property
        def tajima_pairwise_variance(self, /) -> tuple[Expr, Expr]: ...
        @property
        def tajima_contrast_variance(self, /) -> tuple[Expr, Expr]: ...
        @property
        def tajima_denominator(self, /) -> tuple[Expr, Expr]: ...
        @property
        def fay_wu_variance(self, /) -> tuple[Expr, Expr]: ...

    class KingmanMoments:
        """Raw moments through the requested order and joint covariance."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioPopgen.KingmanMoments: ...
        @property
        def mrca(self, /) -> list[Expr]: ...
        @property
        def total_length(self, /) -> list[Expr]: ...
        @property
        def covariance(self, /) -> Expr: ...

    class Epoch:
        """Finite epoch with constant effective gene-copy size."""

        def __init__(self, /, duration: _Scalar, gene_copies: _Scalar) -> None: ...

    class PiecewiseDemography:
        """Ordered constant-size epochs followed by a constant-size tail."""

        def __init__(
            self, /, epochs: Sequence[_BioPopgen.Epoch], tail_gene_copies: _Scalar
        ) -> None: ...
        def hazards(
            self, /, lineages: int, time: _Scalar
        ) -> tuple[PiecewiseValue, PiecewiseValue]: ...

    class ExponentialDemography:
        """Population with constant backward exponential growth."""

        def __init__(self, /, present_gene_copies: _Scalar, backward_growth: _Scalar) -> None: ...
        def hazards(self, /, lineages: int, time: _Scalar) -> tuple[Expr, Expr]: ...

    class OhtaKimuraMoments:
        """Closed two-locus moment system and exact stationary solution."""

        def __init__(
            self,
            /,
            clock: _BioPopgen.FrequencyDiffusion,
            recombination: _Scalar,
            mutation_a: _Scalar,
            mutation_b: _Scalar,
        ) -> None: ...
        def system(self, /) -> tuple[Matrix, tuple[Expr, Expr, Expr, Expr, Expr]]: ...
        def equilibrium(self, /) -> tuple[Expr, Expr, Expr, Expr, Expr]: ...
        def stationary_ld_ratio(self, /) -> Expr: ...

    @staticmethod
    def kingman_moments(sample: int, order: int) -> _BioPopgen.KingmanMoments: ...

class _BioSystems:
    """Exact reaction kinetics, moment closure, flux modes, and compartments."""

    class MomentClosure:
        """High-order moment estimated by setting its cumulant to zero."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.MomentClosure: ...
        @property
        def retained_order(self, /) -> int: ...
        @property
        def estimate(self, /) -> Expr: ...

    class PolynomialJumpProcess:
        """Integer jumps with exact polynomial propensities."""

        def __init__(
            self, /, states: Sequence[_Variable], jumps: Sequence[tuple[Sequence[int], _Scalar]]
        ) -> None: ...
        def closed_moment_rhs(
            self, /, powers: Sequence[int], retained_order: int, raw_moment: _MomentSource
        ) -> Expr: ...

    class Telegraph:
        """Stationary two-state telegraph model."""

        def __init__(self, /, p: _Scalar, q: _Scalar, lambda_: _Scalar, delta: _Scalar) -> None: ...
        def pgf(self, /, z: _Scalar) -> Expr: ...
        def pmf(self, /, count: int) -> Expr: ...
        def factorial_moment(self, /, order: int) -> Expr: ...
        def raw_moment(self, /, order: int) -> Expr: ...
        def fano_factor(self, /) -> Expr: ...
        def variance_split(self, /) -> _BioSystems.VarianceSplit: ...

    class VarianceSplit:
        """Conditional and between-state components of the stationary variance."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.VarianceSplit: ...
        @property
        def mean_conditional_variance(self, /) -> Expr: ...
        @property
        def variance_conditional_mean(self, /) -> Expr: ...
        def total(self, /) -> Expr: ...

    class Transition:
        """One directed King-Altman transition."""

        def __init__(self, /, from_: int, to: int, rate: _Scalar) -> None: ...

    class KingAltman:
        """Exact directed-spanning-tree enzyme kinetics."""

        def _repr_html_(self, /) -> str:
            """Return HTML for notebook display."""

        def _repr_svg_(self, /) -> str:
            """Return SVG for notebook display."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.KingAltman: ...
        @staticmethod
        def derive(
            state_count: int, transitions: Sequence[_BioSystems.Transition], max_steps: int
        ) -> _BioSystems.KingAltman: ...
        @property
        def tree_weights(self, /) -> list[Expr]: ...
        def fractions(self, /) -> list[Expr]: ...
        def rate_law(self, /, total_enzyme: _Scalar, yields: Sequence[int]) -> Expr: ...

    class ReactionDirection:
        """Admissible signs for one flux coordinate."""

        ForwardOnly: ClassVar[_BioSystems.ReactionDirection]
        Reversible: ClassVar[_BioSystems.ReactionDirection]
        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.ReactionDirection: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class FluxMode:
        """Primitive elementary flux mode in sparse reaction coordinates."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.FluxMode: ...
        def terms(self, /) -> list[tuple[int, Fraction]]: ...

    class Stoichiometry:
        """Stoichiometric matrix and certified flux analysis."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.Stoichiometry: ...
        @staticmethod
        def from_matrix(matrix: _Matrix) -> _BioSystems.Stoichiometry: ...
        @staticmethod
        def from_network(network: ReactionNetwork) -> _BioSystems.Stoichiometry: ...
        def flux_kernel(self, /) -> list[list[list[Expr]]]: ...
        def conservation_kernel(self, /) -> list[list[list[Expr]]]: ...
        def elementary_flux_modes(
            self, /, directions: Sequence[_BioSystems.ReactionDirection], max_support_tests: int
        ) -> list[_BioSystems.FluxMode]: ...

    class TwoCompartment:
        """Two-compartment positive kinetic realization."""

        def __init__(
            self,
            /,
            central_loss: _Scalar,
            peripheral_loss: _Scalar,
            central_to_peripheral: _Scalar,
            peripheral_to_central: _Scalar,
            gain: _Scalar,
        ) -> None: ...
        @property
        def central_loss(self, /) -> Expr: ...
        @property
        def peripheral_loss(self, /) -> Expr: ...
        @property
        def central_to_peripheral(self, /) -> Expr: ...
        @property
        def peripheral_to_central(self, /) -> Expr: ...
        @property
        def gain(self, /) -> Expr: ...
        def realization(self, /) -> StateSpace: ...

    class PositiveTwoCompartmentFiber:
        """Exact positive realizations with a fixed normalized transfer function."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _BioSystems.PositiveTwoCompartmentFiber: ...
        @staticmethod
        def from_monic_coefficients(
            numerator: _Vector, denominator_tail: _Vector
        ) -> _BioSystems.PositiveTwoCompartmentFiber: ...
        def forward_exchange_bounds(self, /) -> tuple[Fraction, Fraction]: ...
        def at(self, /, forward_exchange: _Scalar) -> _BioSystems.TwoCompartment: ...
        def without_peripheral_loss(self, /) -> _BioSystems.TwoCompartment: ...

    class CentralImpulseMetrics:
        """Exact area under the impulse response and an optional terminal half-life."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _BioSystems.CentralImpulseMetrics: ...
        @staticmethod
        def from_transfer(
            transfer: _Scalar, variable: _Variable
        ) -> _BioSystems.CentralImpulseMetrics: ...
        @property
        def auc(self, /) -> Fraction: ...
        @property
        def terminal_half_life(self, /) -> Expr | None: ...

    @staticmethod
    def powers_from_indices(dimension: int, indices: Sequence[int]) -> list[int]: ...
    @staticmethod
    def moment_to_cumulant(powers: Sequence[int], raw_moment: _MomentSource) -> Expr: ...
    @staticmethod
    def zero_high_cumulant(
        powers: Sequence[int], retained_order: int, raw_moment: _MomentSource
    ) -> _BioSystems.MomentClosure: ...
    @staticmethod
    def one_compartment(elimination: _Scalar, gain: _Scalar) -> StateSpace: ...
    @staticmethod
    def one_compartment_with_effect(
        elimination: _Scalar, gain: _Scalar, equilibration: _Scalar
    ) -> StateSpace: ...
