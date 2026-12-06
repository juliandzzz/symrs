"""Type contracts for the five native condensed-matter domains."""

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import ClassVar, NoReturn, Protocol

from ._domain_stubs import _Scalar, _SymbolLike
from ._symrs import Expr

_Gaussian = _Scalar | tuple[_Scalar, _Scalar]
_GaussianRows = Sequence[Sequence[_Gaussian]]
_ExactParts = tuple[Fraction, Fraction]
_Fraction3 = tuple[Fraction, Fraction, Fraction]
_ExactRows = list[list[_ExactParts]]
_NambuParts = tuple[Fraction | Expr, Fraction | Expr]
_NambuRows = list[list[_NambuParts]]
_ComplexExpr = tuple[_Scalar, _Scalar]
_ExprRowsInput = Iterable[Iterable[_Scalar]]
_ExprRows = list[list[Expr]]
_NumericRows = Sequence[Sequence[complex]]

class _CondmatModule(Protocol):
    """The extension-owned condensed-matter namespaces."""

    symmetry: type[_CondmatSymmetry]
    kp: type[_CondmatKp]
    topology: type[_CondmatTopology]
    response: type[_CondmatResponse]
    lattice: type[_CondmatLattice]

class _CondmatKp:
    """Exact polynomial k·p Hamiltonians and model generator sets."""

    class SymmetryKind:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatKp.SymmetryKind: ...
        Unitary: ClassVar[_CondmatKp.SymmetryKind]
        Antiunitary: ClassVar[_CondmatKp.SymmetryKind]
        Chiral: ClassVar[_CondmatKp.SymmetryKind]
        ParticleHole: ClassVar[_CondmatKp.SymmetryKind]

    class SurfaceSymmetry:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatKp.SurfaceSymmetry: ...
        C4v: ClassVar[_CondmatKp.SurfaceSymmetry]
        C2v: ClassVar[_CondmatKp.SurfaceSymmetry]

    class SymmetryConstraint:
        def __init__(
            self,
            /,
            kind: _CondmatKp.SymmetryKind,
            momentum: Sequence[Sequence[_Scalar]],
            electronic: _GaussianRows,
        ) -> None:
            """Construct an invertible momentum map and projective unitary action."""

    class Hamiltonian:
        def __init__(
            self,
            /,
            momentum_dim: int,
            bands: int,
            terms: Mapping[tuple[int, ...], _GaussianRows],
        ) -> None:
            """Build from Hermitian coefficients indexed by monomial exponents."""
        @property
        def terms(self) -> dict[tuple[int, ...], _ExactRows]:
            """Nonzero coefficient matrices with exact (real, imaginary) entries."""
        def evaluate(self, /, momentum: Sequence[_Scalar]) -> _ExactRows: ...
        def is_covariant_under(self, /, symmetry: _CondmatKp.SymmetryConstraint) -> bool: ...

    @staticmethod
    def invariant_basis(
        momentum_dim: int,
        bands: int,
        max_degree: int,
        generators: Sequence[_CondmatKp.SymmetryConstraint],
    ) -> list[_CondmatKp.Hamiltonian]: ...
    @staticmethod
    def surface_spin_orbit_generators(
        symmetry: _CondmatKp.SurfaceSymmetry,
    ) -> list[_CondmatKp.SymmetryConstraint]: ...
    @staticmethod
    def bhz_generators() -> list[_CondmatKp.SymmetryConstraint]: ...
    @staticmethod
    def kane_mele_generators() -> list[_CondmatKp.SymmetryConstraint]: ...
    @staticmethod
    def bi2se3_generators() -> list[_CondmatKp.SymmetryConstraint]: ...
    @staticmethod
    def luttinger_generators() -> list[_CondmatKp.SymmetryConstraint]: ...

class _CondmatResponse:
    """Hall and optical kernels and exact canonical BdG pairs."""

    class OpticalTransition:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatResponse.OpticalTransition: ...
        @staticmethod
        def from_local_data(
            dipole: _ComplexExpr,
            gradient: _ComplexExpr,
            connection_difference: _Scalar,
        ) -> _CondmatResponse.OpticalTransition: ...
        @staticmethod
        def from_eigenstates(
            final_state: Sequence[_ComplexExpr],
            initial_state: Sequence[_ComplexExpr],
            response: _SymbolLike,
            polarization: _SymbolLike,
        ) -> _CondmatResponse.OpticalTransition: ...
        def shift_weight(self, /) -> Expr:
            """Return the regular intensity-weighted shift kernel."""
        def shift_vector(self, /) -> Expr:
            """Return the shift vector, raising ValueError at zero dipole intensity."""
        def mixed_shift(self, /, other: _CondmatResponse.OpticalTransition) -> Expr: ...
        def injection_kernel(
            self,
            /,
            other: _CondmatResponse.OpticalTransition,
            velocity_difference: _Scalar,
        ) -> tuple[Expr, Expr]:
            """Return the linear and circular kernels respectively."""

    class BdgPair:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatResponse.BdgPair: ...
        @staticmethod
        def from_blocks(
            normal_k: _GaussianRows,
            normal_minus_k: _GaussianRows,
            pairing_k: _GaussianRows,
        ) -> _CondmatResponse.BdgPair: ...
        @staticmethod
        def from_nambu(
            at_k: _GaussianRows,
            at_minus_k: _GaussianRows,
        ) -> _CondmatResponse.BdgPair: ...
        @property
        def matrices(self) -> tuple[_NambuRows, _NambuRows]:
            """Return H(k) and H(-k) as (real, imaginary) pairs of Fractions or Exprs."""

    @staticmethod
    def tknn_conductivity(chern: int, electron_charge: _Scalar, planck: _Scalar) -> Expr: ...
    @staticmethod
    def kubo_curvature(dh_a: _ComplexExpr, dh_b: _ComplexExpr, energy_gap: _Scalar) -> Expr: ...
    @staticmethod
    def berry_dipole_density(
        curvature: _Scalar, occupation: _Scalar, coordinate: _SymbolLike
    ) -> Expr: ...
    @staticmethod
    def resonant_integrand(
        kernel: _Scalar,
        occupation_difference: _Scalar,
        transition_energy: _Scalar,
        photon_energy: _Scalar,
    ) -> Expr: ...

class _CondmatTopology:
    """Symbolic band geometry, exact invariants, and sampled Bloch topology."""

    class Band:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatTopology.Band: ...
        Plus: ClassVar[_CondmatTopology.Band]
        Minus: ClassVar[_CondmatTopology.Band]

    class Z2Index:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatTopology.Z2Index: ...
        Trivial: ClassVar[_CondmatTopology.Z2Index]
        Nontrivial: ClassVar[_CondmatTopology.Z2Index]

    class TwoBand:
        def __init__(
            self,
            /,
            scalar: _Scalar,
            pauli_x: _Scalar,
            pauli_y: _Scalar,
            pauli_z: _Scalar,
        ) -> None:
            """Build a scalar term plus three Pauli coefficients from real expressions."""
        def energies(self, /) -> tuple[Expr, Expr]:
            """Return the lower and upper band energies, in that order."""
        def geometry(
            self,
            /,
            band: _CondmatTopology.Band,
            mu: _SymbolLike,
            nu: _SymbolLike,
        ) -> _CondmatTopology.QuantumGeometry: ...

    class QuantumGeometry:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatTopology.QuantumGeometry: ...
        @property
        def metric(self) -> tuple[Expr, Expr, Expr]:
            """Return the metric entries (g_mu_mu, g_mu_nu, g_nu_nu)."""
        @property
        def curvature(self) -> Expr:
            """Signed Ω_μν with the convention A = i⟨u|du⟩."""
        def off_diagonal(self, /) -> Expr: ...
        def trace_bound_squares(self, /) -> tuple[Expr, Expr]: ...

    class Hopping:
        def __init__(
            self,
            /,
            orbitals: tuple[int, int],
            cell: Sequence[int],
            amplitude: _ComplexExpr,
        ) -> None: ...
        @property
        def orbitals(self) -> tuple[int, int]: ...
        @property
        def cell(self) -> list[int]: ...
        @property
        def amplitude(self) -> tuple[Expr, Expr]: ...

    class BlochHamiltonian:
        def __init__(self, /, entries: _NumericRows) -> None:
            """Validate a dense numeric Hermitian Hamiltonian."""
        def eigensystem(self, /) -> _CondmatTopology.BandEigensystem: ...

    class BandEigensystem:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatTopology.BandEigensystem: ...
        @property
        def energies(self) -> list[float]: ...
        def eigenvector(self, /, band: int) -> list[complex] | None: ...

    class OccupiedBands:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatTopology.OccupiedBands: ...
        @staticmethod
        def sample(
            size: Sequence[int],
            rank: int,
            hamiltonians: Sequence[_CondmatTopology.BlochHamiltonian],
        ) -> _CondmatTopology.OccupiedBands:
            """Sample gapped occupied frames from Bloch Hamiltonians in x-fastest mesh order."""
        def chern_number(self, /) -> int: ...
        def wilson_x(self, /) -> list[list[float]]:
            """Return the Wilson eigenphases in turns, one row per k_y."""

    @staticmethod
    def exact_chern_number(size: Sequence[int], frames: Sequence[_GaussianRows]) -> int: ...
    @staticmethod
    def exact_fu_kane_mele(
        size: Sequence[int],
        frames: Sequence[_GaussianRows],
        sewing: _GaussianRows,
    ) -> int: ...
    @staticmethod
    def ssh_winding(intracell: _Gaussian, intercell: _Gaussian) -> int: ...
    @staticmethod
    def polygon_winding(vertices: Sequence[_Gaussian]) -> int: ...
    @staticmethod
    def fourier_hamiltonian(
        onsite: Sequence[_Scalar],
        hoppings: Sequence[_CondmatTopology.Hopping],
        momentum: Sequence[_Scalar],
    ) -> _ExprRows: ...
    @staticmethod
    def verify_spin_conserved_z2(
        size: Sequence[int],
        rank_per_spin: int,
        hamiltonians: Sequence[_CondmatTopology.BlochHamiltonian],
    ) -> _CondmatTopology.Z2Index: ...

class _CondmatLattice:
    """Hubbard strong coupling, Kitaev models, and MPS/MPO contractions."""

    class HubbardOrder:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatLattice.HubbardOrder: ...
        Second: ClassVar[_CondmatLattice.HubbardOrder]
        Third: ClassVar[_CondmatLattice.HubbardOrder]
        Fourth: ClassVar[_CondmatLattice.HubbardOrder]

    class HubbardExpansion:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatLattice.HubbardExpansion: ...
        @property
        def dimension(self) -> int: ...
        def column(
            self,
            /,
            order: _CondmatLattice.HubbardOrder,
            ket: int,
        ) -> list[tuple[int, Fraction]] | None:
            """Return nonzero (bra, coefficient) pairs or None for an out-of-range ket."""
        def matrix_element(
            self,
            /,
            order: _CondmatLattice.HubbardOrder,
            bra: int,
            ket: int,
        ) -> Fraction | None: ...

    class KitaevPhase:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatLattice.KitaevPhase: ...
        Trivial: ClassVar[_CondmatLattice.KitaevPhase]
        Topological: ClassVar[_CondmatLattice.KitaevPhase]
        Gapless: ClassVar[_CondmatLattice.KitaevPhase]

    class KitaevChain:
        def __init__(
            self, /, hopping: _Scalar, pairing: _Scalar, chemical_potential: _Scalar
        ) -> None: ...
        def bulk_pfaffians(self, /) -> tuple[Fraction, Fraction]: ...
        def bulk_phase(self, /) -> _CondmatLattice.KitaevPhase: ...
        def edge_modes(self, /, sites: int) -> _CondmatLattice.KitaevEdgeModes: ...

    class KitaevEdgeModes:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatLattice.KitaevEdgeModes: ...
        def vectors(
            self, /
        ) -> tuple[list[tuple[Fraction, Fraction]], list[tuple[Fraction, Fraction]]]:
            """Return left and right Majorana profiles, both one pair per site."""
        def residual_squared(self, /) -> Fraction: ...

    class KitaevHoneycomb:
        def __init__(self, /, j_x: _Scalar, j_y: _Scalar, j_z: _Scalar) -> None: ...
        def flux_free_spectrum(
            self, /, theta_x: _Scalar, theta_y: _Scalar
        ) -> tuple[Expr, Expr]: ...
        def flux_free_energy_squared_at_phases(
            self, /, phase_x: _Gaussian, phase_y: _Gaussian
        ) -> Fraction: ...

    class MpoSite:
        def __init__(self, /, blocks: Iterable[Iterable[_ExprRowsInput]]) -> None:
            """Build virtual-bond blocks, each a physical-operator matrix."""

    class UniformMps:
        def __init__(self, /, ket: Iterable[_ExprRowsInput]) -> None:
            """Build an MPS from one virtual matrix per physical state."""
        def transfer_matrix(self, /) -> _ExprRows: ...
        def mpo_transfer(self, /, site: _CondmatLattice.MpoSite) -> _ExprRows: ...
        def periodic_expectation(
            self, /, sites: int, mpo: Sequence[_CondmatLattice.MpoSite]
        ) -> Expr: ...
        def thermodynamic(self, /, variable: _SymbolLike) -> _CondmatLattice.InfiniteMps: ...

    class InfiniteMps:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatLattice.InfiniteMps: ...
        def expectation(self, /, mpo: Sequence[_CondmatLattice.MpoSite]) -> Expr: ...
        def two_point(
            self, /, left: _ExprRowsInput, right: _ExprRowsInput, separation: int
        ) -> Expr: ...
        def correlation_length(self, /) -> Expr: ...
        def entanglement_spectrum(self, /, variable: _SymbolLike) -> list[tuple[Expr, int]]: ...

    @staticmethod
    def half_filled_hubbard(
        sites: int, bonds: Iterable[tuple[int, int, _Scalar]]
    ) -> _CondmatLattice.HubbardExpansion: ...
    @staticmethod
    def aklt_mps() -> _CondmatLattice.UniformMps: ...
    @staticmethod
    def aklt_spin_z() -> _ExprRows: ...
    @staticmethod
    def aklt_bond_hamiltonian() -> tuple[_CondmatLattice.MpoSite, _CondmatLattice.MpoSite]: ...

class _CondmatSymmetry:
    """Crystallographic, magnetic, little-group, and band-representation tools."""

    class Rotation:
        def __init__(self, /, entries: Sequence[Sequence[int]]) -> None: ...
        @staticmethod
        def identity() -> _CondmatSymmetry.Rotation: ...
        @property
        def matrix(self) -> list[list[int]]: ...
        @property
        def is_proper(self) -> bool: ...
        @property
        def order(self) -> int | None: ...
        def multiply(self, /, rhs: _CondmatSymmetry.Rotation) -> _CondmatSymmetry.Rotation: ...
        def inverse(self, /) -> _CondmatSymmetry.Rotation: ...

    class CrystalPointGroup:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.CrystalPointGroup: ...
        C1: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        Ci: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C2: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        Cs: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C2h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D2: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C2v: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D2h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C4: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        S4: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C4h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D4: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C4v: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D2d: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D4h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C3: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C3i: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D3: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C3v: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D3d: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C6: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C3h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C6h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D6: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        C6v: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D3h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        D6h: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        T: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        Th: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        O: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        Td: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        Oh: ClassVar[_CondmatSymmetry.CrystalPointGroup]
        @staticmethod
        def from_symbol(symbol: str) -> _CondmatSymmetry.CrystalPointGroup: ...
        @staticmethod
        def symbols() -> list[str]: ...
        @staticmethod
        def all() -> list[_CondmatSymmetry.CrystalPointGroup]: ...
        @property
        def symbol(self) -> str:
            """The short Hermann-Mauguin symbol."""
        def generators(self, /) -> list[_CondmatSymmetry.Rotation]: ...
        def group(self, /) -> _CondmatSymmetry.PointGroup: ...

    class PointGroup:
        def __init__(self, /, generators: Sequence[_CondmatSymmetry.Rotation]) -> None: ...
        def __len__(self, /) -> int: ...
        @property
        def rotations(self) -> list[_CondmatSymmetry.Rotation]: ...

    class Seitz:
        def __init__(
            self,
            /,
            rotation: _CondmatSymmetry.Rotation,
            translation: Sequence[_Scalar],
            antiunitary: bool = False,
        ) -> None: ...
        @staticmethod
        def identity() -> _CondmatSymmetry.Seitz: ...
        @property
        def rotation(self) -> _CondmatSymmetry.Rotation: ...
        @property
        def translation(self) -> _Fraction3: ...
        @property
        def is_antiunitary(self) -> bool: ...
        def multiply(self, /, rhs: _CondmatSymmetry.Seitz) -> _CondmatSymmetry.Seitz: ...
        def multiply_with_carry(
            self,
            /,
            rhs: _CondmatSymmetry.Seitz,
        ) -> tuple[_CondmatSymmetry.Seitz, tuple[int, int, int]]: ...
        def inverse(self, /) -> _CondmatSymmetry.Seitz: ...
        def act_on_momentum(self, /, momentum: Sequence[_Scalar]) -> _Fraction3: ...
        def spatial_kind(self, /) -> _CondmatSymmetry.SpatialKind: ...

    class SpatialKind:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.SpatialKind: ...
        Identity: ClassVar[type[_IdentityKind]]
        Translation: ClassVar[type[_TranslationKind]]
        Rotation: ClassVar[type[_RotationKind]]
        Screw: ClassVar[type[_ScrewKind]]
        Reflection: ClassVar[type[_ReflectionKind]]
        Glide: ClassVar[type[_GlideKind]]
        Inversion: ClassVar[type[_InversionKind]]
        Rotoinversion: ClassVar[type[_RotoinversionKind]]

    class MagneticGroup:
        def __init__(self, /, generators: Sequence[_CondmatSymmetry.Seitz]) -> None: ...
        def __len__(self, /) -> int: ...
        @property
        def point_group(self) -> _CondmatSymmetry.PointGroup: ...
        @property
        def operations(self) -> list[_CondmatSymmetry.Seitz]: ...

    class Spin:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.Spin: ...
        Spinless: ClassVar[_CondmatSymmetry.Spin]
        Half: ClassVar[_CondmatSymmetry.Spin]

    class ProjectiveLittleGroup:
        def __init__(
            self,
            /,
            group: _CondmatSymmetry.MagneticGroup,
            momentum: Sequence[_Scalar],
            spin: _CondmatSymmetry.Spin,
        ) -> None: ...
        @property
        def momentum(self) -> _Fraction3: ...
        @property
        def representatives(self) -> list[_CondmatSymmetry.Seitz]: ...
        def multiply(self, /, left: int, right: int) -> tuple[int, Fraction] | None:
            """Return the representative index and multiplier phase in turns."""
        def verify_twisted_cocycle(self, /) -> bool: ...
        def certifies_kramers(self, /, index: int) -> bool: ...
        def certifies_anticommuting_pair(self, /, left: int, right: int) -> bool: ...
        def certifies_fourfold_sticking(
            self, /, splitter: int, exchange: int, kramers: int
        ) -> bool: ...

    class SpinSign:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.SpinSign: ...
        Positive: ClassVar[_CondmatSymmetry.SpinSign]
        Negative: ClassVar[_CondmatSymmetry.SpinSign]

    class SpinDoubleCover:
        def __init__(self, /, group: _CondmatSymmetry.PointGroup) -> None: ...
        def quaternion_signed_squares(
            self,
            /,
            rotation: _CondmatSymmetry.Rotation,
            sign: _CondmatSymmetry.SpinSign,
        ) -> tuple[Fraction, Fraction, Fraction, Fraction] | None: ...
        def product_sign(
            self,
            /,
            left: _CondmatSymmetry.Rotation,
            right: _CondmatSymmetry.Rotation,
        ) -> _CondmatSymmetry.SpinSign | None: ...

    class Parity:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.Parity: ...
        Even: ClassVar[_CondmatSymmetry.Parity]
        Odd: ClassVar[_CondmatSymmetry.Parity]

    class RotationEigenvalues:
        def __new__(cls, _unconstructible: NoReturn, /) -> _CondmatSymmetry.RotationEigenvalues: ...
        @staticmethod
        def c2(points: Sequence[Sequence[int]]) -> _CondmatSymmetry.RotationEigenvalues: ...
        @staticmethod
        def c3(points: Sequence[Sequence[int]]) -> _CondmatSymmetry.RotationEigenvalues: ...
        @staticmethod
        def c4(points: Sequence[Sequence[int]]) -> _CondmatSymmetry.RotationEigenvalues: ...
        @staticmethod
        def c6(points: Sequence[Sequence[int]]) -> _CondmatSymmetry.RotationEigenvalues: ...
        def chern_residue(self, /, spinful: bool) -> int: ...

    class CompatibilityTable:
        def __init__(
            self,
            /,
            irreps: int,
            relations: Sequence[Sequence[int]],
            generators: Sequence[Sequence[int]],
        ) -> None: ...
        def is_compatible(self, /, bands: Sequence[int]) -> bool: ...
        def verifies_decomposition(
            self, /, bands: Sequence[int], copies: Sequence[int]
        ) -> bool: ...

    @staticmethod
    def fu_kane_2d(parities: Sequence[Sequence[_CondmatSymmetry.Parity]]) -> int: ...
    @staticmethod
    def fu_kane_3d(
        parities: Sequence[Sequence[_CondmatSymmetry.Parity]],
    ) -> tuple[int, int, int, int]: ...

class _IdentityKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls) -> _IdentityKind: ...

class _TranslationKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls) -> _TranslationKind: ...

class _RotationKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls, order: int) -> _RotationKind: ...
    @property
    def order(self) -> int: ...

class _ScrewKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls, order: int) -> _ScrewKind: ...
    @property
    def order(self) -> int: ...

class _ReflectionKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls) -> _ReflectionKind: ...

class _GlideKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls) -> _GlideKind: ...

class _InversionKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls) -> _InversionKind: ...

class _RotoinversionKind(_CondmatSymmetry.SpatialKind):
    def __new__(cls, order: int) -> _RotoinversionKind: ...
    @property
    def order(self) -> int: ...
