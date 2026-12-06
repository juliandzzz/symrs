"""Type contracts for the four native continuum domains."""

from collections.abc import Sequence
from fractions import Fraction
from typing import ClassVar, Literal, NoReturn, Protocol

from ._domain_stubs import _Scalar, _SymbolLike
from ._symrs import Expr, Polynomial

_Vector = Sequence[_Scalar]
_Matrix = Sequence[_Vector]
_Tensor4 = Sequence[Sequence[_Matrix]]
_Tensor4Rows = list[list[list[list[Expr]]]]

class _ContinuumModule(Protocol):
    """The extension-owned continuum namespaces."""

    elasticity: type[_ContinuumElasticity]
    fluids: type[_ContinuumFluids]
    integrable_pde: type[_ContinuumIntegrablePde]
    plasma: type[_ContinuumPlasma]

class _ContinuumElasticity:
    """Linear elastic materials, tensors, and acoustic modes."""

    class Stiffness:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumElasticity.Stiffness: ...
        @staticmethod
        def from_tensor(tensor: _Tensor4) -> _ContinuumElasticity.Stiffness: ...
        @staticmethod
        def from_voigt(voigt: _Matrix) -> _ContinuumElasticity.Stiffness: ...
        @staticmethod
        def from_kelvin_mandel(kelvin: _Matrix) -> _ContinuumElasticity.Stiffness: ...
        @property
        def voigt(self) -> list[list[Expr]]: ...
        @property
        def kelvin_mandel(self) -> list[list[Expr]]: ...
        @property
        def tensor(self) -> _Tensor4Rows: ...
        def stress(self, /, strain: _Matrix) -> list[list[Expr]]: ...
        def compliance(self, /) -> _ContinuumElasticity.Compliance: ...
        def compliance_residual(
            self, /, compliance: _ContinuumElasticity.Compliance
        ) -> _Tensor4Rows: ...
        def christoffel(self, /, direction: _Vector) -> list[list[Expr]]: ...
        def navier_cauchy_residual(
            self,
            /,
            displacement: _Vector,
            coordinates: Sequence[_SymbolLike],
            time: _SymbolLike,
            density: _Scalar,
            body_force: _Vector,
        ) -> list[Expr]: ...

    class Compliance:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumElasticity.Compliance: ...
        @staticmethod
        def from_voigt(voigt: _Matrix) -> _ContinuumElasticity.Compliance: ...
        @property
        def voigt(self) -> list[list[Expr]]: ...
        @property
        def kelvin_mandel(self) -> list[list[Expr]]: ...
        @property
        def tensor(self) -> _Tensor4Rows: ...
        def strain(self, /, stress: _Matrix) -> list[list[Expr]]: ...

    class LameParameters:
        def __init__(self, /, lambda_: _Scalar, mu: _Scalar) -> None: ...
        @property
        def lambda_(self) -> Expr: ...
        @property
        def mu(self) -> Expr: ...
        def stiffness(self, /) -> _ContinuumElasticity.Stiffness: ...
        def to_young_poisson(self, /) -> _ContinuumElasticity.YoungPoissonParameters: ...

    class YoungPoissonParameters:
        def __init__(self, /, young_modulus: _Scalar, poisson_ratio: _Scalar) -> None: ...
        @property
        def young_modulus(self) -> Expr: ...
        @property
        def poisson_ratio(self) -> Expr: ...
        def to_lame(self, /) -> _ContinuumElasticity.LameParameters: ...

    class CubicElasticity:
        def __init__(self, /, c11: _Scalar, c12: _Scalar, c44: _Scalar) -> None: ...
        @property
        def c11(self) -> Expr: ...
        @property
        def c12(self) -> Expr: ...
        @property
        def c44(self) -> Expr: ...
        def stiffness(self, /) -> _ContinuumElasticity.Stiffness: ...
        def born_margins(self, /) -> list[Expr]: ...
        def born_stability(self, /) -> bool | None: ...
        def acoustic_modes(
            self, /, direction: _ContinuumElasticity.CubicDirection
        ) -> list[_ContinuumElasticity.AcousticMode]: ...

    class TransverselyIsotropicElasticity:
        def __init__(
            self, /, c11: _Scalar, c12: _Scalar, c13: _Scalar, c33: _Scalar, c44: _Scalar
        ) -> None: ...
        @property
        def c11(self) -> Expr: ...
        @property
        def c12(self) -> Expr: ...
        @property
        def c13(self) -> Expr: ...
        @property
        def c33(self) -> Expr: ...
        @property
        def c44(self) -> Expr: ...
        def stiffness(self, /) -> _ContinuumElasticity.Stiffness: ...

    class OrthotropicElasticity:
        def __init__(self, /, normal: _Vector, cross: _Vector, shear: _Vector) -> None: ...
        @property
        def c11(self) -> Expr: ...
        @property
        def c22(self) -> Expr: ...
        @property
        def c33(self) -> Expr: ...
        @property
        def c12(self) -> Expr: ...
        @property
        def c13(self) -> Expr: ...
        @property
        def c23(self) -> Expr: ...
        @property
        def c44(self) -> Expr: ...
        @property
        def c55(self) -> Expr: ...
        @property
        def c66(self) -> Expr: ...
        def stiffness(self, /) -> _ContinuumElasticity.Stiffness: ...

    class CubicDirection:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumElasticity.CubicDirection: ...
        D100: ClassVar[_ContinuumElasticity.CubicDirection]
        D110: ClassVar[_ContinuumElasticity.CubicDirection]
        D111: ClassVar[_ContinuumElasticity.CubicDirection]
        def miller_indices(self, /) -> list[int]: ...

    class AcousticMode:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumElasticity.AcousticMode: ...
        @property
        def eigenvalue(self) -> Expr: ...
        @property
        def polarization(self) -> list[int]: ...

    @staticmethod
    def beltrami_michell_residual(
        stress: _Matrix, coordinates: Sequence[_SymbolLike], poisson_ratio: _Scalar
    ) -> list[list[Expr]]: ...

class _ContinuumFluids:
    """Hydrodynamics and MHD in Cartesian and axisymmetric geometry."""

    class Geometry:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.Geometry: ...
        @staticmethod
        def cartesian_2d(
            t: _SymbolLike, x: _SymbolLike, y: _SymbolLike
        ) -> _ContinuumFluids.Geometry: ...
        @staticmethod
        def cartesian_3d(
            t: _SymbolLike, x: _SymbolLike, y: _SymbolLike, z: _SymbolLike
        ) -> _ContinuumFluids.Geometry: ...
        @staticmethod
        def axisymmetric(
            t: _SymbolLike, r: _SymbolLike, z: _SymbolLike
        ) -> _ContinuumFluids.Geometry: ...
        def time_derivative(self, /, scalar: _Scalar) -> Expr: ...
        def gradient(self, /, scalar: _Scalar) -> list[Expr]: ...
        def divergence(self, /, vector: _Vector) -> Expr: ...
        def curl(self, /, vector: _Vector) -> list[Expr]: ...
        def advect(self, /, along: _Vector, vector: _Vector) -> list[Expr]: ...

    class PressureLaw:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.PressureLaw: ...
        @staticmethod
        def incompressible(pressure: _Scalar) -> _ContinuumFluids.PressureLaw: ...
        @staticmethod
        def barotropic(pressure: _Scalar) -> _ContinuumFluids.PressureLaw: ...
        @staticmethod
        def ideal_gas(pressure: _Scalar, gamma: _Scalar) -> _ContinuumFluids.PressureLaw: ...
        @property
        def pressure(self) -> Expr: ...
        @property
        def gamma(self) -> Expr | None: ...

    class FluidState:
        def __init__(
            self, /, velocity: _Vector, density: _Scalar, pressure_law: _ContinuumFluids.PressureLaw
        ) -> None: ...
        @property
        def velocity(self) -> list[Expr]: ...
        @property
        def density(self) -> Expr: ...
        @property
        def pressure_law(self) -> _ContinuumFluids.PressureLaw: ...

    class Stress:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.Stress: ...
        @staticmethod
        def inviscid() -> _ContinuumFluids.Stress: ...
        @staticmethod
        def newtonian(
            shear_viscosity: _Scalar, bulk_viscosity: _Scalar | None = None
        ) -> _ContinuumFluids.Stress: ...
        @property
        def viscosities(self) -> tuple[Expr, Expr] | None: ...

    class FluidResiduals:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.FluidResiduals: ...
        @property
        def continuity(self) -> Expr: ...
        @property
        def momentum(self) -> list[Expr]: ...
        @property
        def pressure(self) -> Expr | None: ...
        def is_zero(self, /) -> bool: ...

    class LocalBalance:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.LocalBalance: ...
        @property
        def density(self) -> Expr: ...
        @property
        def flux(self) -> list[Expr]: ...
        @property
        def source(self) -> Expr: ...
        def residual(self, /, geometry: _ContinuumFluids.Geometry) -> Expr: ...

    class MhdResiduals:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.MhdResiduals: ...
        @property
        def fluid(self) -> _ContinuumFluids.FluidResiduals: ...
        @property
        def induction(self) -> list[Expr]: ...
        @property
        def magnetic_divergence(self) -> Expr: ...
        def is_zero(self, /) -> bool: ...

    class SolovevParameters:
        def __init__(
            self,
            /,
            axis_radius: _Scalar,
            axis_height: _Scalar,
            radial_flux_coefficient: _Scalar,
            vertical_flux_coefficient: _Scalar,
            axis_pressure: _Scalar,
            axis_toroidal_function: _Scalar,
            permeability: _Scalar,
        ) -> None: ...
        @property
        def axis_radius(self) -> Expr: ...
        @property
        def axis_height(self) -> Expr: ...
        @property
        def radial_flux_coefficient(self) -> Expr: ...
        @property
        def vertical_flux_coefficient(self) -> Expr: ...
        @property
        def axis_pressure(self) -> Expr: ...
        @property
        def axis_toroidal_function(self) -> Expr: ...
        @property
        def permeability(self) -> Expr: ...

    class SolovevEquilibrium:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.SolovevEquilibrium: ...
        @property
        def poloidal_flux(self) -> Expr: ...
        @property
        def pressure(self) -> Expr: ...
        @property
        def toroidal_function(self) -> Expr: ...
        @property
        def magnetic_field(self) -> list[Expr]: ...
        @property
        def pressure_prime(self) -> Expr: ...
        @property
        def toroidal_times_prime(self) -> Expr: ...
        @property
        def safety_factor_axis(self) -> Expr: ...
        @property
        def beta_axis(self) -> Expr: ...

    class ExactFlow:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.ExactFlow: ...
        @property
        def velocity(self) -> list[Expr]: ...
        @property
        def pressure(self) -> Expr: ...

    class ExactMhd:
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumFluids.ExactMhd: ...
        @property
        def flow(self) -> _ContinuumFluids.ExactFlow: ...
        @property
        def magnetic_field(self) -> list[Expr]: ...

    @staticmethod
    def fluid_residuals(
        geometry: _ContinuumFluids.Geometry,
        state: _ContinuumFluids.FluidState,
        stress: _ContinuumFluids.Stress | None = None,
    ) -> _ContinuumFluids.FluidResiduals: ...
    @staticmethod
    def vorticity_residual(
        geometry: _ContinuumFluids.Geometry, state: _ContinuumFluids.FluidState
    ) -> list[Expr]: ...
    @staticmethod
    def kinetic_helicity(geometry: _ContinuumFluids.Geometry, velocity: _Vector) -> Expr: ...
    @staticmethod
    def kinetic_helicity_balance(
        geometry: _ContinuumFluids.Geometry, velocity: _Vector, specific_enthalpy: _Scalar
    ) -> _ContinuumFluids.LocalBalance: ...
    @staticmethod
    def cross_helicity(velocity: _Vector, magnetic: _Vector) -> Expr: ...
    @staticmethod
    def cross_helicity_balance(
        velocity: _Vector, magnetic: _Vector, specific_enthalpy: _Scalar
    ) -> _ContinuumFluids.LocalBalance: ...
    @staticmethod
    def magnetic_helicity(potential: _Vector, magnetic: _Vector) -> Expr: ...
    @staticmethod
    def magnetic_helicity_balance(
        geometry: _ContinuumFluids.Geometry, potential: _Vector, scalar_potential: _Scalar
    ) -> _ContinuumFluids.LocalBalance: ...
    @staticmethod
    def plane_poiseuille(
        geometry: _ContinuumFluids.Geometry,
        half_width: _Scalar,
        pressure_drop_per_length: _Scalar,
        shear_viscosity: _Scalar,
    ) -> _ContinuumFluids.ExactFlow: ...
    @staticmethod
    def plane_couette(
        geometry: _ContinuumFluids.Geometry, gap: _Scalar, wall_velocity: _Scalar
    ) -> _ContinuumFluids.ExactFlow: ...
    @staticmethod
    def taylor_green(
        geometry: _ContinuumFluids.Geometry,
        amplitude: _Scalar,
        wavenumber: _Scalar,
        density: _Scalar,
        shear_viscosity: _Scalar,
    ) -> _ContinuumFluids.ExactFlow: ...
    @staticmethod
    def beltrami(
        geometry: _ContinuumFluids.Geometry, amplitude: _Scalar, wavenumber: _Scalar
    ) -> _ContinuumFluids.ExactFlow: ...
    @staticmethod
    def alfven_wave(
        geometry: _ContinuumFluids.Geometry,
        amplitude: _Scalar,
        guide_field: _Scalar,
        density: _Scalar,
        permeability: _Scalar,
        wavenumber: _Scalar,
    ) -> _ContinuumFluids.ExactMhd: ...
    @staticmethod
    def mhd_residuals(
        geometry: _ContinuumFluids.Geometry,
        state: _ContinuumFluids.FluidState,
        magnetic_field: _Vector,
        permeability: _Scalar,
        *,
        diffusivity: _Scalar | None = None,
    ) -> _ContinuumFluids.MhdResiduals: ...
    @staticmethod
    def ideal_gas_mhd_energy_balance(
        geometry: _ContinuumFluids.Geometry,
        state: _ContinuumFluids.FluidState,
        magnetic_field: _Vector,
        permeability: _Scalar,
        *,
        diffusivity: _Scalar | None = None,
    ) -> _ContinuumFluids.LocalBalance: ...
    @staticmethod
    def grad_shafranov_residual(
        geometry: _ContinuumFluids.Geometry,
        psi: _Scalar,
        pressure_prime: _Scalar,
        toroidal_times_prime: _Scalar,
        permeability: _Scalar,
    ) -> Expr: ...
    @staticmethod
    def solovev(
        geometry: _ContinuumFluids.Geometry, parameters: _ContinuumFluids.SolovevParameters
    ) -> _ContinuumFluids.SolovevEquilibrium: ...

class _ContinuumPlasma:
    """Cold Stix/Appleton-Hartree, ideal-MHD Friedrichs, and kinetic plasma dispersion."""

    class ColdMode:
        """A decoupled cold-plasma polarization at parallel or perpendicular incidence."""

        Ordinary: ClassVar[_ContinuumPlasma.ColdMode]
        Extraordinary: ClassVar[_ContinuumPlasma.ColdMode]
        RightHand: ClassVar[_ContinuumPlasma.ColdMode]
        LeftHand: ClassVar[_ContinuumPlasma.ColdMode]
        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumPlasma.ColdMode: ...

    class ColdSpecies:
        """One species with a squared plasma frequency and signed cyclotron frequency."""

        def __init__(
            self, /, plasma_frequency_squared: _Scalar, cyclotron_frequency: _Scalar
        ) -> None: ...
        def cyclotron_poles(self, /) -> tuple[Expr, Expr] | None:
            """Return the `R` and `L` pole candidates `(-Ω, Ω)`, or `None` if inactive."""

    class ColdModeDispersion:
        """A decoupled refractive-index relation `denominator * n² = numerator`."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumPlasma.ColdModeDispersion: ...
        def n_squared(self, /) -> Expr:
            """Return the finite `n²` of the selected polarization."""

        def boundary_factors(self, /) -> tuple[Expr, Expr]:
            """Return the numerator and denominator whose zeros classify boundaries."""

    class AppletonHartree:
        """The Appleton-Hartree determinant `A (n²)² - B n² + C`."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumPlasma.AppletonHartree: ...
        def coefficients(self, /) -> tuple[Expr, Expr, Expr]:
            """Return the coefficients `(A, B, C)`."""

        def determinant(self, /, n_squared: _Scalar) -> Expr:
            """Evaluate the determinant at a candidate `n²` without clearing poles."""

        def finite_roots(self, /) -> _ContinuumPlasma.ColdRoots:
            """Return the finite roots in the applicable degree-drop case."""

    class ColdRoots:
        """The finite-root case selected by the Appleton-Hartree leading coefficient."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumPlasma.ColdRoots: ...
        @property
        def kind(self) -> Literal["quadratic", "linear", "constant"]:
            """The discriminant case."""

        @property
        def plus(self) -> Expr | None:
            """The positive-square-root quadratic root, if present."""

        @property
        def minus(self) -> Expr | None:
            """The negative-square-root quadratic root, if present."""

        @property
        def linear(self) -> Expr | None:
            """The finite `C/B` root, if present."""

        @property
        def constant(self) -> Expr | None:
            """The constant determinant, if present."""

    class StixDielectric:
        """Relative dielectric tensor and dispersion outputs for a cold plasma."""

        def __init__(
            self, /, omega: _Scalar, species: Sequence[_ContinuumPlasma.ColdSpecies]
        ) -> None: ...
        def stix_parameters(self, /) -> tuple[Expr, Expr, Expr]:
            """Return the Stix entries `(S, D, P)`."""

        def tensor(self, /) -> list[list[Expr]]:
            """Return the Cartesian dielectric matrix with `B_0` along `+z`."""

        def appleton_hartree(self, /, cos_theta: _Scalar) -> _ContinuumPlasma.AppletonHartree:
            """Build the Appleton-Hartree determinant at a real angle."""

        def mode(self, /, mode: _ContinuumPlasma.ColdMode) -> _ContinuumPlasma.ColdModeDispersion:
            """Build the decoupled relation for a polarization."""

    class MhdBranches:
        """The shear Alfvén, fast, and slow squared frequencies of ideal MHD."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumPlasma.MhdBranches: ...
        @property
        def alfven_squared(self) -> Expr: ...
        @property
        def fast_squared(self) -> Expr: ...
        @property
        def slow_squared(self) -> Expr: ...

    class FriedrichsDispersion:
        """Friedrichs wave-normal dispersion of homogeneous ideal MHD."""

        def __init__(
            self,
            /,
            k_parallel: _Scalar,
            k_perpendicular: _Scalar,
            sound_speed_squared: _Scalar,
            alfven_speed_squared: _Scalar,
        ) -> None: ...
        def polynomial(self, /, omega_squared: _Scalar) -> Expr:
            """Return the monic Friedrichs polynomial in `u = ω²`."""

        def branches(self, /) -> _ContinuumPlasma.MhdBranches:
            """Return the exact Alfvén, fast, and slow squared frequencies."""

    class LangmuirApproximation:
        """Leading real frequency and weak Landau damping of the Langmuir branch."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumPlasma.LangmuirApproximation: ...
        @staticmethod
        def weakly_damped(
            plasma_frequency: _Scalar, k_lambda_d: _Scalar
        ) -> _ContinuumPlasma.LangmuirApproximation: ...
        @property
        def real_frequency_squared(self) -> Expr: ...
        @property
        def damping_rate(self) -> Expr: ...

    @staticmethod
    def landau_z(z: _Scalar) -> Expr:
        """Return the exact Landau-contour plasma dispersion function `Z(z)`."""

    @staticmethod
    def landau_z_at_zero() -> Expr:
        """Return the boundary value `Z(0) = i√π`."""

    @staticmethod
    def landau_z_ode_rhs(z: _Scalar, value: _Scalar) -> Expr:
        """Return the ODE right-hand side `Z'(z) = -2 (1 + z Z(z))`."""

    @staticmethod
    def landau_z_taylor_coefficients(terms: int) -> list[Expr]:
        """Return the first `terms` Taylor coefficients in ascending powers of `z`."""

    @staticmethod
    def landau_z_poincare_coefficients(terms: int) -> list[Expr]:
        """Return the first `terms` Poincaré coefficients of `z^(-2n-1)`."""

    @staticmethod
    def maxwellian_longitudinal_dielectric(z: _Scalar, k_lambda_d: _Scalar) -> Expr:
        """Return the Maxwellian electron longitudinal dielectric."""

class _ContinuumIntegrablePde:
    """Lax pairs, soliton dressing, Painleve screening, and KdV conservation laws."""

    class _Derivation(Protocol):
        """A total spatial or temporal derivative supplied by the caller."""

        def __call__(self, expression: Expr, /) -> _Scalar: ...

    class EvolutionJet:
        """Independent spatial jet symbols ``prefix[0]``, ``prefix[1]``, ... ."""

        def __init__(self, /, prefix: str) -> None: ...
        def at(self, /, order: int) -> Expr: ...
        def dx(self, /, expression: _Scalar) -> Expr: ...
        def dt(self, /, expression: _Scalar, rhs: _Scalar) -> Expr: ...
        def dt_with(
            self, /, expression: _Scalar, rhs: _Scalar, dx: _ContinuumIntegrablePde._Derivation
        ) -> Expr: ...

    class DifferentialOperator:
        """A scalar differential operator in left-normal form ``sum a_k D_x^k``."""

        def __init__(self, /, coefficients: Sequence[_Scalar]) -> None: ...
        @property
        def coefficients(self) -> list[Expr]: ...
        def is_zero(self, /) -> bool: ...
        def compose(
            self,
            /,
            right: _ContinuumIntegrablePde.DifferentialOperator,
            dx: _ContinuumIntegrablePde._Derivation,
        ) -> _ContinuumIntegrablePde.DifferentialOperator: ...
        def commutator(
            self,
            /,
            right: _ContinuumIntegrablePde.DifferentialOperator,
            dx: _ContinuumIntegrablePde._Derivation,
        ) -> _ContinuumIntegrablePde.DifferentialOperator: ...
        def lax_residual(
            self,
            /,
            evolution: _ContinuumIntegrablePde.DifferentialOperator,
            x: _SymbolLike,
            t: _SymbolLike,
        ) -> _ContinuumIntegrablePde.DifferentialOperator: ...
        def lax_residual_with(
            self,
            /,
            evolution: _ContinuumIntegrablePde.DifferentialOperator,
            dx: _ContinuumIntegrablePde._Derivation,
            dt: _ContinuumIntegrablePde._Derivation,
        ) -> _ContinuumIntegrablePde.DifferentialOperator: ...

    class KdvLaxPair:
        """Lax operators for ``u_t + 6 u u_x + u_xxx = 0``."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumIntegrablePde.KdvLaxPair: ...
        def operators(
            self, /
        ) -> tuple[
            _ContinuumIntegrablePde.DifferentialOperator,
            _ContinuumIntegrablePde.DifferentialOperator,
        ]: ...
        def residual(self, /, u_t: _Scalar) -> _ContinuumIntegrablePde.DifferentialOperator: ...

    class BoussinesqLaxPair:
        """Lax operators for ``L = D_x^3 + u D_x + w``."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumIntegrablePde.BoussinesqLaxPair: ...
        def operators(
            self, /
        ) -> tuple[
            _ContinuumIntegrablePde.DifferentialOperator,
            _ContinuumIntegrablePde.DifferentialOperator,
        ]: ...
        def residual(
            self, /, u_t: _Scalar, w_t: _Scalar
        ) -> _ContinuumIntegrablePde.DifferentialOperator: ...

    class LaxPair:
        """A 2x2 spatial and time matrix pair for zero-curvature compatibility."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumIntegrablePde.LaxPair: ...
        @property
        def space(self) -> list[list[Expr]]: ...
        @property
        def time(self) -> list[list[Expr]]: ...
        def residual(
            self,
            /,
            dx: _ContinuumIntegrablePde._Derivation,
            dt: _ContinuumIntegrablePde._Derivation,
        ) -> list[list[Expr]]: ...
        def lattice_residual(
            self, /, next_time: Sequence[Sequence[_Scalar]], dt: _ContinuumIntegrablePde._Derivation
        ) -> list[list[Expr]]: ...

    class KdvCurrent:
        """A density and flux on the KdV flow ``u_t = -6u u_x - u_xxx``."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumIntegrablePde.KdvCurrent: ...
        @property
        def density(self) -> Expr: ...
        @property
        def flux(self) -> Expr: ...
        @property
        def variational_gradient(self) -> Expr: ...
        def conservation_residual(self, /) -> Expr: ...
        def variational_residual(self, /) -> Expr: ...

    class KdvSoliton:
        """An exact KdV field and its tau function, with ``u = 2 (log tau)_xx``."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _ContinuumIntegrablePde.KdvSoliton: ...
        @property
        def tau(self) -> Expr: ...
        @property
        def field(self) -> Expr: ...

    class DifferentialMonomial:
        """One term ``c prod d_x^k u`` in the spatial part of an evolution equation."""

        def __init__(self, /, coefficient: _Scalar, derivative_orders: Sequence[int]) -> None: ...

    class KruskalBalance:
        """A candidate leading power with its exact balance equation."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumIntegrablePde.KruskalBalance: ...
        def power(self, /) -> Fraction: ...
        def dominant_exponent(self, /) -> Fraction: ...
        def leading_polynomial(self, /) -> Polynomial: ...
        def has_nonrational_amplitudes(self, /) -> bool: ...
        def branches(self, /) -> list[_ContinuumIntegrablePde.KruskalBranch]: ...

    class KruskalBranch:
        """A nonzero rational leading coefficient and its linearized branch data."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumIntegrablePde.KruskalBranch: ...
        def amplitude(self, /) -> Fraction: ...
        def resonance_polynomial(self, /) -> Polynomial: ...
        def rational_resonances(self, /) -> list[Fraction]: ...
        def has_nonrational_resonances(self, /) -> bool: ...
        def compatibility(self, /) -> _ContinuumIntegrablePde.LaurentCompatibility: ...

    class LaurentCompatibility:
        """Exact outcome of the forward Laurent recurrence on one branch."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumIntegrablePde.LaurentCompatibility: ...
        @property
        def kind(self) -> Literal["compatible", "obstructed", "not_checked"]: ...
        @property
        def coefficients(self) -> list[Expr] | None: ...
        @property
        def resonance(self) -> int | None: ...
        @property
        def residual(self) -> Expr | None: ...
        @property
        def exclusion(self) -> _ContinuumIntegrablePde.RecurrenceExclusion | None: ...

    class RecurrenceExclusion:
        """Reason a forward principal Laurent recurrence was not run."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _ContinuumIntegrablePde.RecurrenceExclusion: ...
        @property
        def kind(
            self,
        ) -> Literal[
            "fractional_leading_power",
            "noninteger_resonance",
            "nonprincipal_spectrum",
            "index_limit",
        ]: ...
        @property
        def highest(self) -> int | None: ...
        @property
        def limit(self) -> int | None: ...

    @staticmethod
    def kdv_lax_pair(
        u: _ContinuumIntegrablePde.EvolutionJet,
    ) -> _ContinuumIntegrablePde.KdvLaxPair: ...
    @staticmethod
    def boussinesq_lax_pair(
        u: _ContinuumIntegrablePde.EvolutionJet, w: _ContinuumIntegrablePde.EvolutionJet
    ) -> _ContinuumIntegrablePde.BoussinesqLaxPair: ...
    @staticmethod
    def kdv_residual(u: _ContinuumIntegrablePde.EvolutionJet, u_t: _Scalar) -> Expr: ...
    @staticmethod
    def mkdv_residual(v: _ContinuumIntegrablePde.EvolutionJet, v_t: _Scalar) -> Expr: ...
    @staticmethod
    def miura_transform(v: _ContinuumIntegrablePde.EvolutionJet) -> Expr: ...
    @staticmethod
    def miura_defect(v: _ContinuumIntegrablePde.EvolutionJet, v_t: _Scalar) -> Expr: ...
    @staticmethod
    def nls_lax_pair(
        z: _Scalar, q: _Scalar, r: _Scalar, q_x: _Scalar, r_x: _Scalar
    ) -> _ContinuumIntegrablePde.LaxPair: ...
    @staticmethod
    def mkdv_lax_pair(
        z: _Scalar, u: _Scalar, u_x: _Scalar, u_xx: _Scalar
    ) -> _ContinuumIntegrablePde.LaxPair: ...
    @staticmethod
    def sine_gordon_lax_pair(
        z: _Scalar, u: _Scalar, u_x: _Scalar
    ) -> _ContinuumIntegrablePde.LaxPair: ...
    @staticmethod
    def toda_lax_pair(
        z: _Scalar, momentum: _Scalar, previous_momentum: _Scalar, incoming_bond: _Scalar
    ) -> _ContinuumIntegrablePde.LaxPair: ...
    @staticmethod
    def toda_time_matrix(
        z: _Scalar, previous_momentum: _Scalar, incoming_bond: _Scalar
    ) -> list[list[Expr]]: ...
    @staticmethod
    def kdv_hierarchy(
        field: _ContinuumIntegrablePde.EvolutionJet,
    ) -> list[_ContinuumIntegrablePde.KdvCurrent]: ...
    @staticmethod
    def kdv_darboux(u: _Scalar, phi: _Scalar, x: _SymbolLike) -> Expr: ...
    @staticmethod
    def kdv_seed_residuals(
        u: _Scalar, phi: _Scalar, eigenvalue: _Scalar, x: _SymbolLike, t: _SymbolLike
    ) -> tuple[Expr, Expr]: ...
    @staticmethod
    def kdv_crum_two(u: _Scalar, seeds: Sequence[_Scalar], x: _SymbolLike) -> Expr: ...
    @staticmethod
    def kdv_one_soliton(
        k: _Scalar, offset: _Scalar, x: _SymbolLike, t: _SymbolLike
    ) -> _ContinuumIntegrablePde.KdvSoliton: ...
    @staticmethod
    def kdv_two_soliton(
        waves: Sequence[tuple[_Scalar, _Scalar]], x: _SymbolLike, t: _SymbolLike
    ) -> _ContinuumIntegrablePde.KdvSoliton: ...
    @staticmethod
    def kdv_tau_residual(tau: _Scalar, x: _SymbolLike, t: _SymbolLike) -> Expr: ...
    @staticmethod
    def sine_gordon_angle(q: _Scalar) -> Expr: ...
    @staticmethod
    def sine_gordon_one_soliton_tangent(
        a: _Scalar, offset: _Scalar, x: _SymbolLike, t: _SymbolLike
    ) -> Expr: ...
    @staticmethod
    def sine_gordon_bianchi(
        seed: _Scalar, first: _Scalar, second: _Scalar, a: _Scalar, b: _Scalar
    ) -> Expr: ...
    @staticmethod
    def sine_gordon_two_soliton_tangent(
        waves: Sequence[tuple[_Scalar, _Scalar]], x: _SymbolLike, t: _SymbolLike
    ) -> Expr: ...
    @staticmethod
    def sine_gordon_residual(q: _Scalar, x: _SymbolLike, t: _SymbolLike) -> Expr: ...
    @staticmethod
    def sine_gordon_backlund_residuals(
        seed: _Scalar, image: _Scalar, a: _Scalar, x: _SymbolLike, t: _SymbolLike
    ) -> tuple[Expr, Expr]: ...
    @staticmethod
    def analyze_kruskal_poles(
        terms: Sequence[_ContinuumIntegrablePde.DifferentialMonomial], recurrence_limit: int
    ) -> list[_ContinuumIntegrablePde.KruskalBalance]: ...
