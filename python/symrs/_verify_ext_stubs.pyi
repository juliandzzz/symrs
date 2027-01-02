"""Native proof replay, Gram rounding, and virtual substitution signatures."""

from collections.abc import Iterable, Sequence
from typing import Literal, NoReturn, Protocol

from ._domain_stubs import (
    PutinarCertificate,
    RealAlgebraic,
    RealFormula,
    VerifySosCertificate,
    _Scalar,
    _SosTarget,
    _VerifyModule,
)
from ._symrs import Expr

_ProofKind = Literal[
    "nullstellensatz", "positivstellensatz_sos", "wz_telescoping", "real_algebraic_witness"
]

class ProofCertificate:
    """An exact mathematical claim and its independent replay data."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ProofCertificate: ...
    @staticmethod
    def from_sos(polynomial: _SosTarget, certificate: VerifySosCertificate) -> ProofCertificate:
        """Bind an SOS decomposition to its claimed polynomial and recheck it."""
    @staticmethod
    def from_putinar(
        polynomial: _SosTarget,
        inequalities: Iterable[_Scalar],
        equalities: Iterable[_Scalar],
        certificate: PutinarCertificate,
    ) -> ProofCertificate:
        """Bind a Putinar decomposition to its target and ordered constraints."""
    @property
    def kind(self) -> _ProofKind:
        """The kind of mathematical claim carried by this proof."""
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...

class CertificateAudit:
    """The kind and scope of a proof that passed exact independent replay."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CertificateAudit: ...
    @property
    def kind(self) -> _ProofKind: ...
    @property
    def statistics(self) -> dict[str, int]:
        """Claim-specific counts, or the operator order for WZ telescoping."""
    @property
    def telescoping_kind(self) -> Literal["discrete", "continuous"] | None: ...
    def _repr_html_(self) -> str: ...

class _VerifyExtModule(_VerifyModule, Protocol):
    ProofCertificate: type[ProofCertificate]
    CertificateAudit: type[CertificateAudit]
    def verify_certificate(self, /, certificate: ProofCertificate) -> CertificateAudit:
        """Replay exact proof data without rerunning the solver. Raise ValueError on failure."""
    def export_lean4(self, /, certificate: ProofCertificate) -> str:
        """Replay the claim and emit Lean 4 source importing Mathlib."""
    def export_coq(self, /, certificate: ProofCertificate) -> str:
        """Replay the claim and emit Coq source."""
    def export_isabelle(self, /, certificate: ProofCertificate) -> str:
        """Replay the claim and emit the Isabelle/HOL theory Symrs_Certificate."""
    def round_gram(
        self,
        /,
        polynomial: _SosTarget,
        variables: Iterable[Expr | str],
        basis: Sequence[Sequence[int]] | Sequence[tuple[int, Sequence[int]]],
        approximate: Sequence[Sequence[float]],
        *,
        max_dimension: int | None = None,
        max_precision_bits: int | None = None,
    ) -> VerifySosCertificate | None:
        """Recover an exact SOS from a float Gram matrix. None is inconclusive."""
    def eliminate_exists(
        self, /, matrix: RealFormula, variable: Expr | str, *, max_steps: int | None = None
    ) -> RealFormula:
        """Use virtual substitution to eliminate one existential real variable."""
    def find_univariate_witness(
        self, /, matrix: RealFormula, variable: Expr | str, *, max_steps: int | None = None
    ) -> RealAlgebraic | None:
        """Find an exact witness to a univariate conjunction, or None if infeasible."""
