"""Type contracts for the native statistical-mechanics namespaces."""

from collections.abc import Sequence
from fractions import Fraction
from typing import ClassVar, Literal, NoReturn, Protocol

from ._domain_stubs import RealFormula, SdeSystem, _Scalar, _SymbolLike
from ._math_ext_stubs import RealBall
from ._symrs import Expr, RealRoot

_MatrixInput = Sequence[Sequence[_Scalar]]
_Rows = list[list[Expr]]
_Rates = Sequence[tuple[_Scalar, _Scalar]]
_Slopes = tuple[_Scalar, _Scalar, _Scalar]
_WaveKind = Literal[
    "vacuum",
    "plane_wave",
    "relative_pair",
    "compact_pair",
    "baxter_cubic",
    "singular_xxx_triple",
    "free_fermion_triple",
    "gap_triple",
    "unknown",
]

class _StatmechModule(Protocol):
    """The extension-owned statistical-mechanics namespaces."""

    integrable: type[_StatmechIntegrable]
    noneq: type[_StatmechNoneq]
    rg: type[_StatmechRg]
    thermodynamics: _StatmechThermodynamics

class _StatmechIntegrable:
    """Exact lattice vertex operators, Bethe solutions, and square-lattice Ising data."""

    class VertexModel:
        Xxx: ClassVar[_StatmechIntegrable.VertexModel]
        Xxz: ClassVar[_StatmechIntegrable.VertexModel]
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.VertexModel: ...
        def r_matrix(self, /) -> _Rows: ...
        def verify_yang_baxter(self, /) -> bool: ...
        def transfer_matrix(self, /, sites: int) -> _Rows: ...
        def verify_transfer_commutation(self, /, sites: int) -> bool: ...
        def logarithmic_derivative(self, /, sites: int) -> _Rows: ...
        def hamiltonian(self, /, sites: int) -> _Rows: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class YangBaxterDefect:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.YangBaxterDefect: ...
        @property
        def input(self) -> tuple[int, int, int]: ...
        @property
        def output(self) -> tuple[int, int, int]: ...
        @property
        def residual(self) -> Expr: ...
        def _repr_html_(self, /) -> str: ...

    class BetheRatio:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.BetheRatio: ...
        @property
        def numerator(self) -> Expr: ...
        @property
        def denominator(self) -> Expr: ...
        def value(self, /) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class BetheEquations:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.BetheEquations: ...
        @property
        def residuals(self) -> list[Expr]: ...
        @property
        def nonzero_factors(self) -> list[Expr]: ...
        def _repr_html_(self, /) -> str: ...

    class BetheString:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.BetheString: ...
        @property
        def rapidities(self) -> list[Expr]: ...
        @property
        def momentum(self) -> _StatmechIntegrable.BetheRatio: ...
        @property
        def energy(self) -> _StatmechIntegrable.BetheRatio: ...
        def _repr_latex_(self, /) -> str: ...

    class TwoMagnonBoundState:
        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _StatmechIntegrable.TwoMagnonBoundState: ...
        @property
        def energy(self) -> Fraction: ...
        @property
        def decay_ratio_squared(self) -> Fraction: ...
        def _repr_latex_(self, /) -> str: ...

    class Momentum:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.Momentum: ...
        @property
        def mode(self) -> int: ...
        @property
        def sites(self) -> int: ...
        @property
        def phase(self) -> Expr: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_latex_(self, /) -> str: ...

    class BetheFamily:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.BetheFamily: ...
        @property
        def momentum(self) -> _StatmechIntegrable.Momentum: ...
        @property
        def energy_polynomial(self) -> list[Fraction]: ...
        @property
        def wave(self) -> _StatmechIntegrable.BetheWave: ...
        @property
        def lowering(self) -> int: ...
        @property
        def is_spin_flipped(self) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class BetheWave:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.BetheWave: ...
        @property
        def kind(self) -> _WaveKind: ...
        @property
        def relative_polynomials(self) -> list[list[Fraction]] | None: ...
        @property
        def compact_separation(self) -> int | None: ...
        @property
        def baxter_coefficients(
            self,
        ) -> tuple[_StatmechIntegrable.FieldElement, _StatmechIntegrable.FieldElement] | None: ...
        @property
        def fermion_modes(self) -> tuple[int, int, int] | None: ...
        @property
        def gap_basis(self) -> list[tuple[int, int, int]] | None: ...
        @property
        def gap_polynomials(self) -> list[list[_StatmechIntegrable.FieldElement]] | None: ...
        def _repr_html_(self, /) -> str: ...

    class GapSector:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.GapSector: ...
        @property
        def momentum(self) -> _StatmechIntegrable.Momentum: ...
        @property
        def gap_basis(self) -> list[tuple[int, int, int]]: ...
        @property
        def matching_matrix(self) -> list[list[_StatmechIntegrable.FieldElement]]: ...
        @property
        def energy_polynomial(self) -> list[Fraction]: ...
        def _repr_html_(self, /) -> str: ...

    class FieldElement:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechIntegrable.FieldElement: ...
        @property
        def defining_polynomial(self) -> list[int]: ...
        @property
        def coefficients(self) -> list[Fraction]: ...
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def verify_yang_baxter(
        difference: _MatrixInput, first: _MatrixInput, second: _MatrixInput
    ) -> _StatmechIntegrable.YangBaxterDefect | None: ...
    @staticmethod
    def high_temperature_series(order: int) -> list[Fraction]: ...
    @staticmethod
    def low_temperature_series(order: int) -> list[Fraction]: ...
    @staticmethod
    def kramers_wannier_dual_weight(weight: _Scalar) -> Fraction: ...
    @staticmethod
    def critical_coupling() -> Expr: ...
    @staticmethod
    def spontaneous_magnetization(sinh_2k: _Scalar) -> Expr: ...
    @staticmethod
    def two_body_scattering(
        delta: _Scalar, left: _Scalar, right: _Scalar
    ) -> _StatmechIntegrable.BetheRatio: ...
    @staticmethod
    def periodic_equations(
        sites: int, delta: _Scalar, momenta: Sequence[_Scalar]
    ) -> _StatmechIntegrable.BetheEquations: ...
    @staticmethod
    def regular_energy(delta: _Scalar, momenta: Sequence[_Scalar]) -> Expr: ...
    @staticmethod
    def xxx_rapidity_momentum(x: _Scalar) -> _StatmechIntegrable.BetheRatio: ...
    @staticmethod
    def xxz_rapidity_momentum(t: _Scalar, q: _Scalar) -> _StatmechIntegrable.BetheRatio: ...
    @staticmethod
    def xxx_string(center: _Scalar, length: int) -> _StatmechIntegrable.BetheString: ...
    @staticmethod
    def xxz_string(center: _Scalar, q: _Scalar, length: int) -> _StatmechIntegrable.BetheString: ...
    @staticmethod
    def xxx_string_scattering(
        difference: _Scalar, n: int, m: int
    ) -> _StatmechIntegrable.BetheRatio: ...
    @staticmethod
    def xxz_string_scattering(
        left: _Scalar, right: _Scalar, q: _Scalar, n: int, m: int
    ) -> _StatmechIntegrable.BetheRatio: ...
    @staticmethod
    def two_magnon_bound_state(
        cos_k: _Scalar, delta: _Scalar
    ) -> _StatmechIntegrable.TwoMagnonBoundState | None: ...
    @staticmethod
    def small_chain_solutions(
        sites: int, magnons: int, delta: _Scalar
    ) -> list[_StatmechIntegrable.BetheFamily]: ...
    @staticmethod
    def exact_diagonalization(sites: int, magnons: int, delta: _Scalar) -> list[Fraction]: ...
    @staticmethod
    def six_site_gap_matching(delta: _Scalar) -> list[_StatmechIntegrable.GapSector]: ...

class _StatmechRg:
    """Exact RG flow analysis, epsilon expansions, and scalar Landau theory."""

    class RgFlow:
        def __new__(
            cls, couplings: Sequence[_SymbolLike], beta: Sequence[_Scalar]
        ) -> _StatmechRg.RgFlow: ...
        @property
        def couplings(self) -> list[str]: ...
        @property
        def beta_functions(self) -> list[Expr]: ...
        def beta_at(self, /, coordinates: Sequence[_Scalar]) -> list[Expr]: ...
        def stability_matrix(self, /) -> _Rows: ...
        def stability_matrix_at(self, /, coordinates: Sequence[_Scalar]) -> _Rows: ...
        def analyze_stability(
            self, /, point: Sequence[_Scalar]
        ) -> _StatmechRg.FixedPointStability: ...
        def fixed_points(
            self, /, parameters: dict[_SymbolLike, _Scalar] | None = None
        ) -> _StatmechRg.RealFixedPoints: ...
        def fixed_locus(
            self, /, parameters: dict[_SymbolLike, _Scalar] | None = None
        ) -> RealFormula: ...
        def perturbative_fixed_point(
            self, /, epsilon: _SymbolLike, leading: Sequence[_Scalar]
        ) -> _StatmechRg.PerturbativeFixedPoint: ...
        def _repr_latex_(self, /) -> str: ...

    class RealFixedPoints:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.RealFixedPoints: ...
        @property
        def couplings(self) -> list[str]: ...
        @property
        def solutions(self) -> list[list[RealRoot]]: ...
        @property
        def is_unit_ideal(self) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class FixedPointStability:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.FixedPointStability: ...
        def characteristic_polynomial(self, /, omega: _SymbolLike) -> Expr: ...
        def eigenvalues(self, /, omega: _SymbolLike) -> list[tuple[Expr, int]]: ...
        def _repr_latex_(self, /) -> str: ...

    class PerturbativeFixedPoint:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.PerturbativeFixedPoint: ...
        @property
        def coordinates(self) -> list[_StatmechRg.EpsilonExpansion]: ...
        @property
        def leading_determinant(self) -> Expr: ...
        def _repr_html_(self, /) -> str: ...

    class EpsilonExpansion:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def coefficients(self) -> tuple[Expr, Expr, Expr]: ...
        def to_expr(self, /, epsilon: _SymbolLike) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class CriticalExponents:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.CriticalExponents: ...
        @property
        def nu_inverse(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def nu(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def eta(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def alpha(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def beta(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def gamma(self) -> _StatmechRg.EpsilonExpansion: ...
        @property
        def delta(self) -> _StatmechRg.EpsilonExpansion: ...
        def _repr_latex_(self, /) -> str: ...

    class CubicBranch:
        Gaussian: ClassVar[_StatmechRg.CubicBranch]
        DecoupledIsing: ClassVar[_StatmechRg.CubicBranch]
        Isotropic: ClassVar[_StatmechRg.CubicBranch]
        Mixed: ClassVar[_StatmechRg.CubicBranch]
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.CubicBranch: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class Phi4Profile:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.Phi4Profile: ...
        @property
        def beta(self) -> list[Expr]: ...
        @property
        def gamma_phi(self) -> Expr: ...
        @property
        def gamma_mass_squared(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class GrossNeveuRg:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.GrossNeveuRg: ...
        @property
        def beta(self) -> Expr: ...
        @property
        def gamma_psi(self) -> Expr: ...
        @property
        def gamma_mass(self) -> Expr: ...
        @property
        def gamma_phi(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class PottsRg:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.PottsRg: ...
        @property
        def beta(self) -> Expr: ...
        @property
        def gamma_phi(self) -> Expr: ...
        @property
        def gamma_mass_squared(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class LandauPotential:
        def __new__(
            cls, r: _Scalar, u: _Scalar, w: _Scalar, h: _Scalar
        ) -> _StatmechRg.LandauPotential: ...
        @property
        def controls(self) -> tuple[Fraction, Fraction]: ...
        def free_energy(self, /, x: _Scalar) -> Fraction: ...
        def equation_of_state(self, /, x: _Scalar) -> Fraction: ...
        def curvature(self, /, x: _Scalar) -> Fraction: ...
        def coexistence_heat(
            self, /, a: _Scalar, b: _Scalar, temperature: _Scalar, slopes: _Slopes
        ) -> _StatmechRg.CoexistenceHeat: ...
        @staticmethod
        def zero_field_coexistence(u: _Scalar, w: _Scalar) -> _StatmechRg.ZeroFieldTransition: ...
        @staticmethod
        def wing_coexistence(w: _Scalar, a: _Scalar, b: _Scalar) -> _StatmechRg.LandauPotential: ...
        @staticmethod
        def spinodal(u: _Scalar, w: _Scalar, x: _Scalar) -> _StatmechRg.LandauPotential: ...
        def _repr_latex_(self, /) -> str: ...

    class ZeroFieldTransition:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.ZeroFieldTransition: ...
        @property
        def potential(self) -> _StatmechRg.LandauPotential: ...
        @property
        def squared_jump(self) -> Fraction: ...
        def melting_heat(self, /, temperature: _Scalar, slopes: _Slopes) -> Fraction: ...
        def _repr_latex_(self, /) -> str: ...

    class CoexistenceHeat:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.CoexistenceHeat: ...
        @property
        def entropy_jump(self) -> Fraction: ...
        @property
        def latent_heat(self) -> Fraction: ...
        @property
        def field_slope(self) -> Fraction: ...
        def _repr_latex_(self, /) -> str: ...

    class MeanFieldPoint:
        Critical: ClassVar[_StatmechRg.MeanFieldPoint]
        Tricritical: ClassVar[_StatmechRg.MeanFieldPoint]
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.MeanFieldPoint: ...
        def exponents(self, /) -> _StatmechRg.ThermalExponents: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_latex_(self, /) -> str: ...

    class ThermalExponents:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechRg.ThermalExponents: ...
        @property
        def alpha(self) -> Fraction: ...
        @property
        def beta(self) -> Fraction: ...
        @property
        def gamma(self) -> Fraction: ...
        @property
        def delta(self) -> Fraction: ...
        def _repr_latex_(self, /) -> str: ...

    @staticmethod
    def on_profile(n: _Scalar, u: _Scalar, epsilon: _Scalar) -> _StatmechRg.Phi4Profile: ...
    @staticmethod
    def cubic_profile(
        n: _Scalar, u: _Scalar, v: _Scalar, epsilon: _Scalar
    ) -> _StatmechRg.Phi4Profile: ...
    @staticmethod
    def on_beta() -> _StatmechRg.RgFlow: ...
    @staticmethod
    def cubic_beta() -> _StatmechRg.RgFlow: ...
    @staticmethod
    def wilson_fisher() -> _StatmechRg.PerturbativeFixedPoint: ...
    @staticmethod
    def wilson_fisher_exponents() -> _StatmechRg.CriticalExponents: ...
    @staticmethod
    def wilson_fisher_omega() -> _StatmechRg.EpsilonExpansion: ...
    @staticmethod
    def cubic_fixed_point(
        branch: _StatmechRg.CubicBranch,
    ) -> _StatmechRg.PerturbativeFixedPoint: ...
    @staticmethod
    def cubic_exponents(branch: _StatmechRg.CubicBranch) -> _StatmechRg.CriticalExponents: ...
    @staticmethod
    def cubic_stability_exponents(
        branch: _StatmechRg.CubicBranch,
    ) -> tuple[_StatmechRg.EpsilonExpansion, _StatmechRg.EpsilonExpansion]: ...
    @staticmethod
    def cubic_crossover_threshold() -> Expr: ...
    @staticmethod
    def gross_neveu(
        n: _Scalar, g: _Scalar, epsilon: _Scalar, *, order: int = 4
    ) -> _StatmechRg.GrossNeveuRg: ...
    @staticmethod
    def potts(
        q: _Scalar, g: _Scalar, epsilon: _Scalar, *, order: int = 3
    ) -> _StatmechRg.PottsRg: ...

class _StatmechNoneq:
    """Finite Markov thermodynamics, exact work laws, and stochastic response."""

    class JumpChannel:
        def __new__(
            cls, source: int, destination: int, forward: _Scalar, reverse: _Scalar
        ) -> _StatmechNoneq.JumpChannel: ...
        @property
        def endpoints(self) -> tuple[int, int]: ...
        @property
        def rates(self) -> tuple[Expr, Expr]: ...
        def _repr_latex_(self, /) -> str: ...

    class MarkovChain:
        def _repr_svg_(self, /) -> str:
            """Return SVG for notebook display."""

        def __new__(
            cls, states: int, channels: Sequence[_StatmechNoneq.JumpChannel]
        ) -> _StatmechNoneq.MarkovChain: ...
        @property
        def states(self) -> int: ...
        @property
        def channels(self) -> list[_StatmechNoneq.JumpChannel]: ...
        def generator(self, /) -> _Rows: ...
        def tilted_generator(
            self, /, field: _Scalar, increments: _Rates, *, sojourn: Sequence[_Scalar] | None = None
        ) -> _Rows: ...
        def stationary_distribution(self, /) -> list[Expr]: ...
        def detailed_balance(self, /) -> _StatmechNoneq.DetailedBalance: ...
        def cycle_basis(self, /) -> list[_StatmechNoneq.FundamentalCycle]: ...
        def schnakenberg(self, /) -> list[_StatmechNoneq.SchnakenbergTerm]: ...
        def entropy_production(
            self, /, probabilities: Sequence[_Scalar]
        ) -> _StatmechNoneq.EntropyProduction: ...
        def stationary_entropy_production(self, /) -> _StatmechNoneq.EntropyProduction: ...

    class DetailedBalance:
        Satisfied: ClassVar[_StatmechNoneq.DetailedBalance]
        Violated: ClassVar[_StatmechNoneq.DetailedBalance]
        Undetermined: ClassVar[_StatmechNoneq.DetailedBalance]
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.DetailedBalance: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class FundamentalCycle:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.FundamentalCycle: ...
        @property
        def steps(self) -> list[tuple[int, bool]]: ...
        def _repr_html_(self, /) -> str: ...

    class SchnakenbergTerm:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.SchnakenbergTerm: ...
        @property
        def cycle(self) -> _StatmechNoneq.FundamentalCycle: ...
        @property
        def current(self) -> Expr: ...
        @property
        def affinity(self) -> Expr: ...
        @property
        def contribution(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class EntropyProduction:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.EntropyProduction: ...
        @property
        def total(self) -> Expr: ...
        @property
        def system(self) -> Expr: ...
        @property
        def medium(self) -> Expr: ...
        @property
        def adiabatic(self) -> Expr: ...
        @property
        def nonadiabatic(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class MarkovRing:
        def __new__(cls, rates: _Rates) -> _StatmechNoneq.MarkovRing: ...
        @property
        def chain(self) -> _StatmechNoneq.MarkovChain: ...
        @property
        def affinity(self) -> Expr: ...
        def reflected_fugacity(self, /, fugacity: _Scalar) -> Expr: ...
        def tilted_generator(self, /, field: _Scalar) -> _Rows: ...
        def characteristic_polynomial(self, /, fugacity: _Scalar) -> list[Expr]: ...
        def scgf(self, /, field: _Scalar) -> _StatmechNoneq.RingSpectralValue: ...
        def scgf_at_fugacity(self, /, fugacity: _Scalar) -> _StatmechNoneq.RingSpectralValue: ...
        def legendre_rate(self, /, current: _Scalar, ell: _Scalar) -> _StatmechNoneq.RingRate: ...
        def _repr_svg_(self, /) -> str: ...

    class RingSpectralValue:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.RingSpectralValue: ...
        @property
        def closed_form(self) -> Expr | None: ...
        @property
        def coefficients(self) -> list[Expr] | None: ...
        def isolate(self, /) -> RealRoot: ...
        def _repr_html_(self, /) -> str: ...

    class RingRate:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.RingRate: ...
        @property
        def saddle_scgf(self) -> _StatmechNoneq.RingSpectralValue: ...
        @property
        def closed_form(self) -> Expr | None: ...
        @property
        def fugacity_expression(self) -> Expr: ...
        @property
        def rate_expression(self) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class HarmonicAction:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.HarmonicAction: ...
        @staticmethod
        def shift(displacement: _Scalar) -> _StatmechNoneq.HarmonicAction: ...
        @staticmethod
        def relax(retention: _Scalar) -> _StatmechNoneq.HarmonicAction: ...
        def _repr_latex_(self, /) -> str: ...

    class HarmonicDrive:
        def __new__(
            cls, beta: _Scalar, stiffness: _Scalar, actions: Sequence[_StatmechNoneq.HarmonicAction]
        ) -> _StatmechNoneq.HarmonicDrive: ...
        @property
        def forward(self) -> _StatmechNoneq.GaussianWork: ...
        @property
        def reverse(self) -> _StatmechNoneq.GaussianWork: ...
        @property
        def free_energy_change(self) -> Fraction: ...
        def verify_jarzynski(self, /) -> bool: ...
        def verify_crooks(self, /) -> bool: ...
        def _repr_latex_(self, /) -> str: ...

    class GaussianWork:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.GaussianWork: ...
        @property
        def mean(self) -> Fraction: ...
        @property
        def variance(self) -> Fraction: ...
        def moment_generating_function(self, /, t: _Scalar) -> Expr: ...
        def density_at(self, /, work: _Scalar) -> Expr | None: ...
        def mass_at(self, /, work: _Scalar) -> Fraction: ...
        def _repr_latex_(self, /) -> str: ...

    class TwoLevelDrive:
        def __new__(
            cls, beta: _Scalar, initial_gap: _Scalar, final_gap: _Scalar, flip: _Scalar
        ) -> _StatmechNoneq.TwoLevelDrive: ...
        @property
        def forward(self) -> _StatmechNoneq.TwoLevelWork: ...
        @property
        def reverse(self) -> _StatmechNoneq.TwoLevelWork: ...
        @property
        def partition_ratio(self) -> Expr: ...
        @property
        def free_energy_change(self) -> Expr: ...
        def verify_jarzynski(self, /) -> bool: ...
        def verify_crooks(self, /) -> bool: ...
        def _repr_latex_(self, /) -> str: ...

    class TwoLevelWork:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.TwoLevelWork: ...
        @property
        def support(self) -> list[Fraction]: ...
        @property
        def mean(self) -> Expr: ...
        @property
        def variance(self) -> Expr: ...
        def probability(self, /, work: _Scalar) -> Expr: ...
        def moment_generating_function(self, /, t: _Scalar) -> Expr: ...
        def _repr_latex_(self, /) -> str: ...

    class FdtCheck:
        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechNoneq.FdtCheck: ...
        @property
        def residual(self) -> Expr: ...
        @property
        def decision(self) -> bool | None: ...
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def msrjd_integrand(
        system: SdeSystem, velocities: Sequence[_Scalar], response_fields: Sequence[_Scalar]
    ) -> Expr: ...
    @staticmethod
    def check_equilibrium_fdt(
        lag: _SymbolLike, thermal_energy: _Scalar, response: _Scalar, correlation: _Scalar
    ) -> _StatmechNoneq.FdtCheck: ...


class _StatmechThermodynamics(Protocol):
    """Exact fluid properties, liquid activities, and phase certificates."""

    class CubicEos:
        """Cubic EOS in the convention P = RT/(v - b) - a(T)/(v² + u b v + w b²)."""

        VanDerWaals: ClassVar[_StatmechThermodynamics.CubicEos]
        RedlichKwong: ClassVar[_StatmechThermodynamics.CubicEos]
        SoaveRedlichKwong: ClassVar[_StatmechThermodynamics.CubicEos]
        PengRobinson: ClassVar[_StatmechThermodynamics.CubicEos]

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.CubicEos: ...

        @property
        def shape(self) -> tuple[int, int]:
            """Attraction denominator coefficients (u, w)."""

        def compressibility_polynomial(self, /, z: _Scalar, a: _Scalar, b: _Scalar) -> Expr:
            """Construct the monic compressibility polynomial.

            Parameters
            ----------
            z : scalar
                Compressibility factor Z, typically a symbol.
            a : scalar
                Reduced attraction A = a(T) P / (RT)^2.
            b : scalar
                Reduced covolume B = b P / RT.

            Returns
            -------
            Expr
                Exact monic cubic in Z.
            """

        def critical_constants(self, /) -> _StatmechThermodynamics.CriticalConstants:
            """Return exact pure-fluid critical constants without fitted rounding."""

        def pure_parameters(
            self,
            /,
            temperature: _Scalar,
            critical_temperature: _Scalar,
            critical_pressure: _Scalar,
            acentric_factor: _Scalar,
            gas_constant: _Scalar,
        ) -> _StatmechThermodynamics.CubicParameters:
            """Compute isothermal attraction and covolume from critical data.

            Parameters
            ----------
            temperature : scalar
                Positive absolute temperature.
            critical_temperature : scalar
                Positive critical temperature in the same units.
            critical_pressure : scalar
                Positive critical pressure in consistent units.
            acentric_factor : scalar
                Dimensionless acentric factor used by SRK and PR.
            gas_constant : scalar
                Positive molar gas constant in consistent units.

            Returns
            -------
            CubicParameters
                EOS parameters a(T) and b.

            Raises
            ------
            ValueError
                A supplied state parameter lies outside its physical domain.
            """

        def pressure(
            self,
            /,
            parameters: _StatmechThermodynamics.CubicParameters,
            v: _Scalar,
            rt: _Scalar,
        ) -> Expr:
            """Compute eOS pressure.

            Parameters
            ----------
            parameters : CubicParameters
                Isothermal attraction and covolume.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def pressure_derivative(
            self,
            /,
            parameters: _StatmechThermodynamics.CubicParameters,
            v: _Scalar,
            rt: _Scalar,
        ) -> Expr:
            """Compute first isothermal molar-volume derivative.

            Parameters
            ----------
            parameters : CubicParameters
                Isothermal attraction and covolume.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def pressure_second_derivative(
            self,
            /,
            parameters: _StatmechThermodynamics.CubicParameters,
            v: _Scalar,
            rt: _Scalar,
        ) -> Expr:
            """Compute second isothermal molar-volume derivative.

            Parameters
            ----------
            parameters : CubicParameters
                Isothermal attraction and covolume.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def spinodal(
            self,
            /,
            parameters: _StatmechThermodynamics.CubicParameters,
            v: _Scalar,
            rt: _Scalar,
        ) -> Expr:
            """Compute spinodal numerator, zero where the isothermal derivative vanishes for v > b.

            Parameters
            ----------
            parameters : CubicParameters
                Isothermal attraction and covolume.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def residual_helmholtz_over_rt(
            self,
            /,
            parameters: _StatmechThermodynamics.CubicParameters,
            v: _Scalar,
            rt: _Scalar,
        ) -> Expr:
            """Compute molar residual Helmholtz energy divided by RT relative to ideal gas at equal T, v, x.

            Parameters
            ----------
            parameters : CubicParameters
                Isothermal attraction and covolume.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def attraction_integral(self, /, v: _Scalar, b: _Scalar) -> Expr:
            """Integrate the reciprocal attraction denominator from v to infinity.

            Parameters
            ----------
            v : scalar
                Molar volume v, or the reduced compressibility Z.
            b : scalar
                Covolume b, or its reduced counterpart B. Zero is allowed.

            Raises
            ------
            ValueError
                The covolume is negative or the volume is not above it.
            """

        def residual_chemical_potentials(
            self,
            /,
            mixture: _StatmechThermodynamics.CubicMixture,
            v: _Scalar,
            rt: _Scalar,
        ) -> list[Expr]:
            """Compute residual chemical potentials relative to ideal gas at equal T, v, x.

            Parameters
            ----------
            mixture : CubicMixture
                One-fluid mixture in component order.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Returns
            -------
            list[Expr]
                One result per component, in input order.

            Raises
            ------
            ValueError
                The state is outside the physical domain.
            """

        def ln_fugacity_coefficients(
            self,
            /,
            mixture: _StatmechThermodynamics.CubicMixture,
            v: _Scalar,
            rt: _Scalar,
        ) -> list[Expr]:
            """Compute natural log fugacity coefficients at the EOS pressure.

            Parameters
            ----------
            mixture : CubicMixture
                One-fluid mixture in component order.
            v : scalar
                Molar volume greater than the covolume.
            rt : scalar
                Molar gas constant times absolute temperature.

            Returns
            -------
            list[Expr]
                One result per component, in input order.

            Raises
            ------
            ValueError
                The state lies outside the physical domain, including nonpositive EOS pressure.
            """

        def reduced_residual_gibbs(self, /, z: _Scalar, a: _Scalar, b: _Scalar) -> Expr:
            """Build dimensionless residual Gibbs energy for a pure fluid.

            Parameters
            ----------
            z : scalar
                Compressibility factor with Z > B. At a root, the result equals ln(phi).
            a : scalar
                Reduced attraction A = a(T) P / (RT)^2.
            b : scalar
                Reduced covolume B = b P / RT.

            Raises
            ------
            ValueError
                B is negative or Z is not above B.
            """

        def _repr_latex_(self, /) -> str: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class CubicParameters:
        """Isothermal cubic parameters for a pure or mixed fluid.

        Parameters
        ----------
        a : scalar
            Attraction parameter a(T) at the working temperature.
        b : scalar
            Molar covolume.
        """

        def __new__(cls, a: _Scalar, b: _Scalar) -> _StatmechThermodynamics.CubicParameters: ...

        @property
        def a(self) -> Expr:
            """Isothermal attraction parameter."""

        @property
        def b(self) -> Expr:
            """Molar covolume."""

        def _repr_latex_(self, /) -> str: ...

    class CriticalConstants:
        """Dimensionless pure-fluid constants at the critical point."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.CriticalConstants: ...

        @property
        def omega_a(self) -> Expr:
            """Critical reduced attraction a(Tc) Pc / (R Tc)^2."""

        @property
        def omega_b(self) -> Expr:
            """Critical reduced covolume b Pc / (R Tc)."""

        @property
        def volume_over_b(self) -> Expr:
            """Critical molar volume divided by covolume."""

        @property
        def z(self) -> Expr:
            """Critical compressibility Pc vc / (R Tc)."""

        def _repr_latex_(self, /) -> str: ...

    class CubicMixture:
        """Classical one-fluid mixing with a quadratic attraction rule.

        Parameters
        ----------
        components : sequence of CubicParameters
            Nonempty sequence of component parameter pairs at the same temperature.
        fractions : sequence of scalar
            Nonnegative mole fractions that sum to one.
        kij : matrix of scalar, optional
            Symmetric binary interaction matrix with zero diagonal; defaults to zero.
        """

        def __new__(
            cls,
            components: Sequence[_StatmechThermodynamics.CubicParameters],
            fractions: Sequence[_Scalar],
            kij: _MatrixInput | None = None,
        ) -> _StatmechThermodynamics.CubicMixture: ...

        @property
        def parameters(self) -> _StatmechThermodynamics.CubicParameters:
            """Mixed a(T) and b."""

        def _repr_latex_(self, /) -> str: ...

    class GibbsRoot:
        """Physical compressibility root with its outward Gibbs enclosure."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.GibbsRoot: ...

        @property
        def root(self) -> RealRoot:
            """Exact algebraic root, including its polynomial multiplicity."""

        @property
        def gibbs_over_rt(self) -> RealBall:
            """Enclosure of molar residual Gibbs energy divided by RT."""

        def _repr_html_(self, /) -> str: ...

    class GibbsRootCertificate:
        """Proof that the minimum upper bound is below all competing lower bounds."""

        def __new__(
            cls,
            _unconstructible: NoReturn,
            /,
        ) -> _StatmechThermodynamics.GibbsRootCertificate: ...

        @property
        def minimum(self) -> _StatmechThermodynamics.GibbsRoot:
            """Unique minimizing physical root."""

        @property
        def alternatives(self) -> list[_StatmechThermodynamics.GibbsRoot]:
            """Other physical roots, in ascending compressibility order."""

        def _repr_html_(self, /) -> str: ...

    class ActivityModel:
        """Dimensionless molar excess Gibbs energy model at fixed T and P.

        Real model parameters are composition independent. Mole fractions are
        positive and normalized in physical use; symbolic construction does not
        establish these premises.
        """

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.ActivityModel: ...

        @staticmethod
        def ideal() -> _StatmechThermodynamics.ActivityModel:
            """Build the ideal model, whose excess energy is zero."""

        @staticmethod
        def margules_two_suffix(a: _Scalar) -> _StatmechThermodynamics.ActivityModel:
            """Build symmetric binary Margules.

            Parameters
            ----------
            a : scalar
                Coefficient of x1 x2.
            """

        @staticmethod
        def margules_three_suffix(a12: _Scalar, a21: _Scalar) -> _StatmechThermodynamics.ActivityModel:
            """Build asymmetric binary Margules: x1 x2 (a12 x2 + a21 x1).

            Parameters
            ----------
            a12 : scalar
                Coefficient of x2 in the asymmetric factor.
            a21 : scalar
                Coefficient of x1 in the asymmetric factor.
            """

        @staticmethod
        def van_laar(a12: _Scalar, a21: _Scalar) -> _StatmechThermodynamics.ActivityModel:
            """Build binary van Laar; a12 x1 + a21 x2 must be nonzero.

            Parameters
            ----------
            a12 : scalar
                First interaction parameter.
            a21 : scalar
                Second interaction parameter.
            """

        @staticmethod
        def wilson(lambda_: _MatrixInput) -> _StatmechThermodynamics.ActivityModel:
            """Build Wilson with row-weighted interaction sums.

            Parameters
            ----------
            lambda_ : matrix of scalar
                Positive Wilson factors with unit diagonal.
            """

        @staticmethod
        def nrtl(tau: _MatrixInput, alpha: _MatrixInput) -> _StatmechThermodynamics.ActivityModel:
            """Build NRTL with column-weighted interaction sums.

            Parameters
            ----------
            tau : matrix of scalar
                Interaction energies divided by RT, with zero diagonal.
            alpha : matrix of scalar
                Nonrandomness parameters, with G[i,j] = exp(-alpha[i,j] tau[i,j]).
            """

        @staticmethod
        def uniquac(
            r: Sequence[_Scalar],
            q: Sequence[_Scalar],
            tau: _MatrixInput,
            z: _Scalar,
        ) -> _StatmechThermodynamics.ActivityModel:
            """Build UNIQUAC with combinatorial and residual terms.

            Parameters
            ----------
            r : sequence of scalar
                Positive relative component volumes.
            q : sequence of scalar
                Positive relative component surface areas.
            tau : matrix of scalar
                Positive interaction factors with unit diagonal, distinct from NRTL tau.
            z : scalar
                Coordination number, conventionally 10.
            """

        def excess_gibbs_over_rt(self, /, composition: Sequence[_Scalar]) -> Expr:
            """Construct molar excess Gibbs energy divided by RT.

            Parameters
            ----------
            composition : sequence of scalar
                Mole fractions in parameter order; no normalization is performed.

            Returns
            -------
            Expr
                Exact dimensionless excess term, excluding ideal mixing.

            Raises
            ------
            ValueError
                The composition is empty, model dimensions do not match, or an expression is undefined.
            """

        def _repr_latex_(self, /) -> str: ...

    class TpdLimits:
        """Work limits for TPD subdivision; omitted settings use native defaults.

        Parameters
        ----------
        precision_bits : int, optional
            Fractional bits for outward-rounded interval arithmetic (default 80).
        max_cells : int, optional
            Maximum number of cells processed (default 4096).
        max_depth : int, optional
            Maximum subdivision depth (default 24).
        max_components : int, optional
            Maximum number of mixture components (default 8).
        """

        def __new__(
            cls,
            *,
            precision_bits: int | None = None,
            max_cells: int | None = None,
            max_depth: int | None = None,
            max_components: int | None = None,
        ) -> _StatmechThermodynamics.TpdLimits: ...

    class TpdCertificate:
        """Whole-simplex stability proof or strict negative instability witness."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.TpdCertificate: ...

        @property
        def is_stable(self) -> bool:
            """Whether the TPD is certified nonnegative on the whole simplex."""

        @property
        def certified_cells(self) -> int | None:
            """Number of certified cells for a stable result; otherwise None."""

        @property
        def composition(self) -> list[Fraction] | None:
            """Exact normalized trial composition for an unstable result; otherwise None."""

        @property
        def tpd(self) -> RealBall | None:
            """Strictly negative TPD enclosure for an unstable result; otherwise None."""

        def _repr_html_(self, /) -> str: ...

    class FusionProperties:
        """Pure-solid fusion data at the working pressure, in kelvin.

        Parameters
        ----------
        melting_temperature : rational scalar
            Strictly positive pure-component melting temperature.
        fusion_enthalpy_over_r : rational scalar
            Strictly positive constant fusion enthalpy divided by R.
        """

        def __new__(
            cls,
            melting_temperature: _Scalar,
            fusion_enthalpy_over_r: _Scalar,
        ) -> _StatmechThermodynamics.FusionProperties: ...

        @property
        def melting_temperature(self) -> Fraction:
            """Exact melting temperature in kelvin."""

        @property
        def fusion_enthalpy_over_r(self) -> Fraction:
            """Exact fusion enthalpy divided by R, in kelvin."""

        def _repr_latex_(self, /) -> str: ...

    class SolidLiquidEquilibrium:
        """Exact binary Schröder-van Laar equations in component order."""

        def __new__(
            cls,
            _unconstructible: NoReturn,
            /,
        ) -> _StatmechThermodynamics.SolidLiquidEquilibrium: ...

        @property
        def log_activities(self) -> tuple[Expr, Expr]:
            """The two log liquid activities ln(x_i gamma_i)."""

        @property
        def residuals(self) -> tuple[Expr, Expr]:
            """Saturation residuals: ln(a_i) + (ΔH_i/R)(1/T - 1/T_m,i)."""

        def _repr_latex_(self, /) -> str: ...

    class EutecticCertificate:
        """Proof and outward enclosures for a unique stable binary eutectic."""

        def __new__(
            cls,
            _unconstructible: NoReturn,
            /,
        ) -> _StatmechThermodynamics.EutecticCertificate: ...

        @property
        def isolator(self) -> RealBall:
            """Initial closed composition bracket used in the proof."""

        @property
        def mole_fraction(self) -> RealBall:
            """Refined enclosure of the first component mole fraction."""

        @property
        def temperature(self) -> RealBall:
            """Eutectic temperature enclosure in kelvin."""

        @property
        def endpoint_residuals(self) -> tuple[RealBall, RealBall]:
            """Strict negative and positive endpoint enclosures of U2 - U1."""

        @property
        def residual_derivative(self) -> RealBall:
            """Strict positive derivative enclosure for U2 - U1 over the isolator."""

        @property
        def liquid_curvature_lower_bound(self) -> Fraction:
            """Certified positive lower bound on dimensionless liquid curvature."""

        def _repr_html_(self, /) -> str: ...

    class CocrystalProperties:
        """Cocrystal A_m B_n with ln Ksp(T) = intercept - (ΔH_diss/R)/T.

        Parameters
        ----------
        stoichiometry : tuple of int
            Two strictly positive stoichiometric counts (m, n).
        log_k_intercept : scalar
            Exact closed log solubility product intercept.
        dissolution_enthalpy_over_r : rational scalar
            Strictly positive dissolution enthalpy divided by R, in kelvin.
        """

        def __new__(
            cls,
            stoichiometry: tuple[int, int],
            log_k_intercept: _Scalar,
            dissolution_enthalpy_over_r: _Scalar,
        ) -> _StatmechThermodynamics.CocrystalProperties: ...

        @property
        def stoichiometry(self) -> tuple[int, int]:
            """Stoichiometric counts in component order."""

        @property
        def log_k_intercept(self) -> Expr:
            """Exact closed intercept of ln Ksp as a function of 1/T."""

        @property
        def dissolution_enthalpy_over_r(self) -> Fraction:
            """Dissolution enthalpy divided by R, in kelvin."""

        def _repr_latex_(self, /) -> str: ...

    class BinaryEndmember:
        """First (x = 1) or second (x = 0) pure solid of a binary system."""

        First: ClassVar[_StatmechThermodynamics.BinaryEndmember]
        Second: ClassVar[_StatmechThermodynamics.BinaryEndmember]

        def __new__(cls, _unconstructible: NoReturn, /) -> _StatmechThermodynamics.BinaryEndmember: ...
        def _repr_latex_(self, /) -> str: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class CocrystalEutecticCertificate:
        """Certified equilibrium of liquid, a cocrystal, and one pure endmember."""

        def __new__(
            cls,
            _unconstructible: NoReturn,
            /,
        ) -> _StatmechThermodynamics.CocrystalEutecticCertificate: ...

        @property
        def endmember(self) -> _StatmechThermodynamics.BinaryEndmember:
            """The coexisting pure solid."""

        @property
        def mole_fraction(self) -> RealBall:
            """Refined enclosure of the first component mole fraction."""

        @property
        def temperature(self) -> RealBall:
            """Eutectic temperature enclosure in kelvin."""

        @property
        def other_solid_residual(self) -> RealBall:
            """Strictly negative saturation residual for the competing pure solid."""

        @property
        def endpoint_residuals(self) -> tuple[RealBall, RealBall]:
            """Strict negative and positive oriented endpoint residual enclosures."""

        @property
        def oriented_derivative(self) -> RealBall:
            """Strict positive derivative enclosure for the oriented residual."""

        @property
        def liquid_curvature_lower_bound(self) -> Fraction:
            """Certified positive lower bound on dimensionless liquid curvature."""

        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def isolate_compressibility_roots(
        eos: _StatmechThermodynamics.CubicEos,
        a: _Scalar,
        b: _Scalar,
    ) -> list[RealRoot]:
        """Isolate all distinct real compressibility roots.

        Parameters
        ----------
        eos : CubicEos
            Cubic model.
        a : scalar
            Reduced attraction A = a(T) P / (RT)^2.
        b : scalar
            Reduced covolume B = b P / RT.

        Returns
        -------
        list[RealRoot]
            Roots in ascending order with multiplicities, even when Z <= B.

        Raises
        ------
        ValueError
            A or B is not a supported closed exact real radical expression.
        """

    @staticmethod
    def select_minimum_gibbs_root(
        eos: _StatmechThermodynamics.CubicEos,
        a: _Scalar,
        b: _Scalar,
        *,
        precision_bits: int | None = None,
        max_refinements: int | None = None,
    ) -> _StatmechThermodynamics.GibbsRootCertificate:
        """Certify the unique Gibbs minimum among physical roots Z > B.

        Parameters
        ----------
        eos : CubicEos
            Cubic model.
        a : scalar
            Reduced attraction A = a(T) P / (RT)^2.
        b : scalar
            Reduced covolume B = b P / RT.
        precision_bits : int, optional
            Fractional precision bits (native default 96).
        max_refinements : int, optional
            Maximum algebraic refinements (native default 128).

        Returns
        -------
        GibbsRootCertificate
            Strictly ordered minimum and enclosures for all other physical roots.

        Raises
        ------
        ValueError
            Inputs are invalid, no physical root exists, or a strict minimum cannot be certified.
        """

    @staticmethod
    def ln_activity_coefficients(
        excess_gibbs_over_rt: _Scalar,
        mole_fractions: Sequence[_SymbolLike],
    ) -> list[Expr]:
        """Derive all log activity coefficients by partial molar differentiation.

        Parameters
        ----------
        excess_gibbs_over_rt : scalar
            Dimensionless excess molar Gibbs energy in ambient coordinates.
        mole_fractions : sequence of symbol
            All N distinct ambient symbols, before imposing normalization.

        Returns
        -------
        list[Expr]
            One ln(gamma_i) per component, valid where defined on the simplex.

        Raises
        ------
        ValueError
            The composition is empty, contains duplicate symbols, or cannot be differentiated.
        """

    @staticmethod
    def verify_gibbs_duhem(ln_gamma: Sequence[_Scalar], mole_fractions: Sequence[_SymbolLike]) -> bool:
        """Check the Gibbs-Duhem identity on every simplex tangent.

        Parameters
        ----------
        ln_gamma : sequence of scalar
            One log activity coefficient expression per component.
        mole_fractions : sequence of symbol
            All N distinct ambient mole-fraction symbols.

        Returns
        -------
        bool
            True certifies the identity. False means it was not established.

        Raises
        ------
        ValueError
            The coordinates, expression count, or algebraic operations are invalid.
        """

    @staticmethod
    def certify_tangent_plane_distance(
        excess: _Scalar,
        coordinates: Sequence[_SymbolLike],
        reference: Sequence[_Scalar],
        *,
        limits: _StatmechThermodynamics.TpdLimits | None = None,
    ) -> _StatmechThermodynamics.TpdCertificate:
        """Certify activity-form Michelsen TPD at fixed temperature and pressure.

        Parameters
        ----------
        excess : scalar
            Dimensionless excess Gibbs energy after substituting the last mole fraction.
        coordinates : sequence of symbol
            N-1 independent coordinates, with all other parameters specialized.
        reference : sequence of rational scalar
            All N strictly positive exact mole fractions, summing to one.
        limits : TpdLimits, optional
            Precision and subdivision budget.

        Returns
        -------
        TpdCertificate
            Whole closed-simplex proof or a strict negative witness.

        Raises
        ------
        ValueError
            Inputs are invalid or neither claim could be certified within the limits.
        """

    @staticmethod
    def certify_binary_tpd(
        excess: _Scalar,
        composition: _SymbolLike,
        reference: _Scalar,
        *,
        limits: _StatmechThermodynamics.TpdLimits | None = None,
    ) -> _StatmechThermodynamics.TpdCertificate:
        """Certify binary TPD on the whole interval or find a negative witness.

        Parameters
        ----------
        excess : scalar
            Dimensionless excess Gibbs energy in x, with x2 = 1 - x.
        composition : symbol
            First component mole-fraction symbol.
        reference : rational scalar
            Exact reference first mole fraction strictly between zero and one.
        limits : TpdLimits, optional
            Precision and subdivision budget.

        Returns
        -------
        TpdCertificate
            Global stability proof or instability witness.

        Raises
        ------
        ValueError
            Inputs are invalid or the result is uncertified.
        """

    @staticmethod
    def binary_solid_liquid_equilibrium(
        fusion: tuple[_StatmechThermodynamics.FusionProperties, _StatmechThermodynamics.FusionProperties],
        composition: _SymbolLike,
        temperature: _Scalar,
        excess: _Scalar,
    ) -> _StatmechThermodynamics.SolidLiquidEquilibrium:
        """Build binary solid-liquid equilibrium equations for constant fusion enthalpies.

        Parameters
        ----------
        fusion : tuple of FusionProperties
            Fusion data for the first and second pure solids.
        composition : symbol
            First component mole fraction, with second fraction 1 - x.
        temperature : scalar
            Absolute temperature in kelvin, independent of composition.
        excess : scalar
            Dimensionless excess Gibbs energy in the independent composition.

        Returns
        -------
        SolidLiquidEquilibrium
            Log activities and saturation residuals, not a phase stability proof.

        Raises
        ------
        ValueError
            Temperature is composition dependent or known nonpositive, or the model cannot be differentiated.
        """

    @staticmethod
    def certify_binary_eutectic(
        fusion: tuple[_StatmechThermodynamics.FusionProperties, _StatmechThermodynamics.FusionProperties],
        composition: _SymbolLike,
        excess: _Scalar,
        isolator: RealBall,
    ) -> _StatmechThermodynamics.EutecticCertificate:
        """Certify a binary eutectic with two pure solids and no other solid phases.

        Parameters
        ----------
        fusion : tuple of FusionProperties
            Fusion data for the first and second pure solids.
        composition : symbol
            First component mole-fraction symbol.
        excess : scalar
            Temperature-independent dimensionless excess Gibbs energy, C² and zero at pure endpoints.
        isolator : RealBall
            Closed root bracket strictly inside (0, 1); sets interval precision.

        Returns
        -------
        EutecticCertificate
            Composition and temperature enclosures and strict sign and convexity bounds.

        Raises
        ------
        ValueError
            A physical crossing and global liquid stability could not be certified.
        """

    @staticmethod
    def cocrystal_saturation_residual(
        cocrystal: _StatmechThermodynamics.CocrystalProperties,
        composition: _SymbolLike,
        temperature: _Scalar,
        excess: _Scalar,
    ) -> Expr:
        """Build the exact cocrystal saturation residual.

        Parameters
        ----------
        cocrystal : CocrystalProperties
            Cocrystal stoichiometry and solubility product data.
        composition : symbol
            First component mole fraction.
        temperature : scalar
            Absolute temperature in kelvin, independent of composition.
        excess : scalar
            Dimensionless excess Gibbs energy in the independent composition.

        Returns
        -------
        Expr
            m ln(a1) + n ln(a2) - ln Ksp(T), positive for supersaturation.

        Raises
        ------
        ValueError
            Temperature is composition dependent or known nonpositive, or the model cannot be differentiated.
        """

    @staticmethod
    def certify_cocrystal_eutectic(
        fusion: tuple[_StatmechThermodynamics.FusionProperties, _StatmechThermodynamics.FusionProperties],
        cocrystal: _StatmechThermodynamics.CocrystalProperties,
        endmember: _StatmechThermodynamics.BinaryEndmember,
        composition: _SymbolLike,
        excess: _Scalar,
        isolator: RealBall,
    ) -> _StatmechThermodynamics.CocrystalEutecticCertificate:
        """Certify the eutectic between a cocrystal and one endmember solid.

        Parameters
        ----------
        fusion : tuple of FusionProperties
            Fusion data for the first and second pure solids.
        cocrystal : CocrystalProperties
            Cocrystal stoichiometry and solubility product data.
        endmember : BinaryEndmember
            The coexisting pure solid.
        composition : symbol
            First component mole-fraction symbol.
        excess : scalar
            Temperature-independent dimensionless excess Gibbs energy, C² and zero at pure endpoints.
        isolator : RealBall
            Closed root bracket strictly between the cocrystal and endmember compositions.

        Returns
        -------
        CocrystalEutecticCertificate
            Enclosures for the eutectic and evidence of competing-solid undersaturation.

        Raises
        ------
        ValueError
            The bracket or model is invalid, or the eutectic and stability claims could not be certified.
        """
