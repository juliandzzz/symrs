//! Exact abstract gamma algebra with unit-weight antisymmetrization.
//!
//! The Clifford relation is `Γ^a Γ^b + Γ^b Γ^a = 2 g^{ab}`. The oriented
//! orthonormal frame puts the negative directions first and has
//! `ε^{0...D-1} = +1`. The normalized volume element is `K = i^u Γ^{0...D-1}`
//! with `u` chosen from `{0, 1}` so that `K² = 1`.

mod wick;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{DomainCondition, Expr};
use symrs_tensor::{
    Index, Sign, SignedPermutation, TensorError, TensorFactor, TensorHead, TensorMetric,
    TensorProduct, TensorSum, Variance,
};
use thiserror::Error;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum GammaError {
    #[error("the signature must have a positive, representable total dimension")]
    InvalidDimension,
    #[error("gamma rank {rank} exceeds dimension {dimension}")]
    RankExceedsDimension { rank: usize, dimension: usize },
    #[error("index {label:?} must occur once or as one lower and one upper occurrence")]
    InvalidContraction { label: String },
    #[error("abstract gamma algebra requires named indices")]
    UnnamedIndex,
    #[error("a normalized volume insertion is chiral only in even dimension")]
    OddChiralTrace,
    #[error("Wick matching work limit {limit} exceeded")]
    MatchLimit { limit: usize },
    #[error("the dimension {dimension} cannot be allocated as an abstract Hodge tensor")]
    HodgeAllocation { dimension: usize },
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Signature `(positive, negative)` for a nondegenerate Clifford algebra.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GammaSignature {
    dimension: NonZeroUsize,
    negative: usize,
}

/// An exact fourth root of unity, encoded by its power of `i`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum GammaPhase {
    One,
    I,
    MinusOne,
    MinusI,
}

/// Real type of an irreducible complex Spin module (a Weyl module in even dimension).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpinorReality {
    Real,
    Pseudoreal,
    Complex,
}

/// Charge conjugation convention `(Γ^a)^T = τ C Γ^a C⁻¹`, `C^T = ε C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChargeConjugation {
    transpose_sign: Sign,
    symmetry: Sign,
}

/// Dimension, reality class and bilinear symmetries for the complex spinor module.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpinorProperties {
    signature: GammaSignature,
}

/// Abstract Clifford operations over one fixed signature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GammaAlgebra {
    signature: GammaSignature,
    match_limit: usize,
}

/// One normalized monomial: commuting metric factors and one ordered gamma blade.
/// Each metric is covariant, contravariant, or the mixed identity according to its indices.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct GammaMonomial {
    blade: Vec<Index>,
    metrics: Vec<[Index; 2]>,
}

/// Sparse exact rational combination of abstract gamma monomials.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GammaExpansion {
    terms: BTreeMap<GammaMonomial, BigRational>,
    free_indices: Vec<Index>,
}

/// Exact scalar tensor trace, possibly with an imaginary epsilon term.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GammaTrace {
    expansion: GammaExpansion,
    volume_phase: GammaPhase,
}

impl GammaSignature {
    /// Constructs a signature from its positive and negative directions.
    pub fn new(positive: usize, negative: usize) -> Result<Self, GammaError> {
        let dimension = positive
            .checked_add(negative)
            .and_then(NonZeroUsize::new)
            .ok_or(GammaError::InvalidDimension)?;
        Ok(Self {
            dimension,
            negative,
        })
    }

    pub fn euclidean(dimension: usize) -> Result<Self, GammaError> {
        Self::new(dimension, 0)
    }

    /// The mostly-plus convention, with a single negative direction.
    pub fn lorentzian(dimension: usize) -> Result<Self, GammaError> {
        let positive = dimension
            .checked_sub(1)
            .ok_or(GammaError::InvalidDimension)?;
        Self::new(positive, 1)
    }

    pub fn dimension(self) -> usize {
        self.dimension.get()
    }

    pub fn negative(self) -> usize {
        self.negative
    }

    /// The phase multiplying the ordered volume blade in `K`.
    pub fn volume_phase(self) -> GammaPhase {
        if reversal_is_odd(self.dimension()) ^ is_odd(self.negative) {
            GammaPhase::I
        } else {
            GammaPhase::One
        }
    }

    pub fn volume_phase_exponent(self) -> u8 {
        self.volume_phase().exponent()
    }

    pub fn spinors(self) -> SpinorProperties {
        SpinorProperties { signature: self }
    }
}

impl GammaPhase {
    /// The unique exponent in `0..4` for which this phase is `i^exponent`.
    pub const fn exponent(self) -> u8 {
        self as u8
    }

    fn negated(self) -> Self {
        match self {
            Self::One => Self::MinusOne,
            Self::I => Self::MinusI,
            Self::MinusOne => Self::One,
            Self::MinusI => Self::I,
        }
    }

    fn inverse(self) -> Self {
        match self {
            Self::I => Self::MinusI,
            Self::MinusI => Self::I,
            phase => phase,
        }
    }
}

impl SpinorProperties {
    /// Dimension of a complex irreducible Clifford module (Dirac in even dimension).
    pub fn dimension(self) -> BigInt {
        BigInt::one() << (self.signature.dimension() / 2)
    }

    pub fn reality(self) -> SpinorReality {
        let difference_mod_eight =
            (self.signature.dimension() % 8 + 16 - 2 * (self.signature.negative() % 8)) % 8;
        match difference_mod_eight {
            0 | 1 | 7 => SpinorReality::Real,
            3..=5 => SpinorReality::Pseudoreal,
            _ => SpinorReality::Complex,
        }
    }

    pub fn supports_weyl(self) -> bool {
        !is_odd(self.signature.dimension())
    }

    /// Whether a Spin-equivariant Majorana condition exists on the full spinor module.
    pub fn supports_majorana(self) -> bool {
        self.reality() != SpinorReality::Pseudoreal
    }

    /// Whether a Spin-equivariant quaternionic structure exists on the full module.
    /// In the complex Weyl case, the two antilinear structures differ by
    /// chirality and their squares are opposite, so both conditions are available.
    pub fn supports_symplectic_majorana(self) -> bool {
        self.reality() != SpinorReality::Real
    }

    pub fn supports_majorana_weyl(self) -> bool {
        self.supports_weyl() && self.reality() == SpinorReality::Real
    }

    pub fn supports_symplectic_majorana_weyl(self) -> bool {
        self.supports_weyl() && self.reality() == SpinorReality::Pseudoreal
    }

    /// The convention from the product of the skew-transpose generators in a
    /// Pauli-tensor realization. In even dimension `C K` gives the other convention.
    pub fn charge_conjugation(self) -> ChargeConjugation {
        let pairs = self.signature.dimension() / 2;
        ChargeConjugation {
            transpose_sign: sign(is_odd(pairs)),
            symmetry: sign(reversal_is_odd(pairs) ^ is_odd(pairs)),
        }
    }

    pub fn alternate_charge_conjugation(self) -> Option<ChargeConjugation> {
        self.supports_weyl().then(|| {
            let pairs = self.signature.dimension() / 2;
            ChargeConjugation {
                transpose_sign: sign(!is_odd(pairs)),
                symmetry: sign(reversal_is_odd(pairs)),
            }
        })
    }

    /// Whether a bilinear `u^T C Γ_(rank) v` can pair equal rather than opposite chirality.
    /// Returns `None` when the signature has no Weyl splitting.
    pub fn bilinear_pairs_same_chirality(self, rank: usize) -> Option<bool> {
        self.supports_weyl()
            .then(|| is_odd(self.signature.dimension() / 2) == is_odd(rank))
    }
}

impl ChargeConjugation {
    pub fn transpose_sign(self) -> Sign {
        self.transpose_sign
    }

    pub fn symmetry(self) -> Sign {
        self.symmetry
    }

    /// Matrix transpose sign of `C Γ_(rank)` (not the exchange sign of odd spinor fields).
    pub fn bilinear_symmetry(self, rank: usize) -> Sign {
        sign(
            (self.symmetry == Sign::Negative)
                ^ (is_odd(rank) && self.transpose_sign == Sign::Negative)
                ^ reversal_is_odd(rank),
        )
    }
}

impl GammaAlgebra {
    pub fn new(signature: GammaSignature) -> Self {
        Self {
            signature,
            match_limit: 1_000_000,
        }
    }

    /// Sets the Wick matching step limit, shared by every intermediate product.
    pub fn with_match_limit(mut self, match_limit: usize) -> Self {
        self.match_limit = match_limit;
        self
    }

    pub fn signature(self) -> GammaSignature {
        self.signature
    }

    /// Multiplies two antisymmetrized blades. The empty slice denotes the identity.
    pub fn product(&self, left: &[Index], right: &[Index]) -> Result<GammaExpansion, GammaError> {
        self.contract(&[left, right], &[])
    }

    /// Multiplies a chain of antisymmetrized blades and any external metrics.
    /// Named bound indices occur exactly twice with opposite variances. Index
    /// loops evaluate to the dimension; a blade of rank above dimension is zero.
    pub fn contract(
        &self,
        blades: &[&[Index]],
        metrics: &[[Index; 2]],
    ) -> Result<GammaExpansion, GammaError> {
        let dimension = self.signature.dimension();
        wick::expand(
            dimension,
            self.match_limit,
            blades,
            metrics,
            wick::Grades::All(dimension),
        )
    }

    /// Irreducible complex Clifford trace. In odd dimension the sector is `K = +1`.
    pub fn trace(&self, blades: &[&[Index]]) -> Result<GammaTrace, GammaError> {
        self.trace_with_grades(
            blades,
            if self.signature.spinors().supports_weyl() {
                wick::Grades::Only(0)
            } else {
                wick::Grades::ScalarOrVolume(self.signature.dimension())
            },
        )
    }

    /// Computes `tr(K X)` on the full Dirac module of an even-dimensional signature.
    pub fn chiral_trace(&self, blades: &[&[Index]]) -> Result<GammaTrace, GammaError> {
        if !self.signature.spinors().supports_weyl() {
            return Err(GammaError::OddChiralTrace);
        }
        self.trace_with_grades(blades, wick::Grades::Only(self.signature.dimension()))
    }

    /// Computes `tr((1 ± K) X / 2)` with the indicated Weyl chirality.
    pub fn weyl_trace(
        &self,
        blades: &[&[Index]],
        positive: bool,
    ) -> Result<GammaTrace, GammaError> {
        if !self.signature.spinors().supports_weyl() {
            return Err(GammaError::OddChiralTrace);
        }
        let grades = wick::Grades::ScalarOrVolume(self.signature.dimension());
        let mut trace = self.trace_with_grades(blades, grades)?;
        if !positive {
            trace.volume_phase = trace.volume_phase.negated();
        }
        trace.scaled(BigRational::new(BigInt::one(), BigInt::from(2)))
    }

    /// Returns the phase in `Γ^A K = phase × ε^{A B} Γ_B / (D−rank)!`.
    /// For an odd-dimensional irreducible module of volume `K = +1` the left side is `Γ^A`.
    pub fn hodge_phase(&self, rank: usize) -> Result<GammaPhase, GammaError> {
        if rank > self.signature.dimension() {
            return Err(GammaError::RankExceedsDimension {
                rank,
                dimension: self.signature.dimension(),
            });
        }
        let phase = self.signature.volume_phase();
        Ok(
            if is_odd(self.signature.negative()) ^ reversal_is_odd(rank) {
                phase.negated()
            } else {
                phase
            },
        )
    }

    /// Returns `(phase, tensor)` with `Γ^A K = phase × tensor`.
    /// The tensor is `ε^{A B} Γ_B / (D−rank)!`, with fresh summed labels for `B`.
    /// The input slot order and index variances are preserved in epsilon.
    pub fn hodge_dual(
        &self,
        indices: &[Index],
        gamma_name: &str,
        epsilon_name: &str,
    ) -> Result<(GammaPhase, TensorSum), GammaError> {
        let phase = self.hodge_phase(indices.len())?;
        let free = wick::validate_names(&[indices], &[])?;
        if free.len() != indices.len() {
            return Ok((phase, zero_tensor(&free, epsilon_name)?));
        }
        let dimension = self.signature.dimension();
        let complement = dimension - indices.len();
        let mut epsilon = Vec::new();
        epsilon
            .try_reserve_exact(dimension)
            .map_err(|_| GammaError::HodgeAllocation { dimension })?;
        epsilon.extend_from_slice(indices);
        let used: BTreeSet<_> = indices.iter().filter_map(Index::name).collect();
        let fresh = (0..)
            .map(|id: usize| format!("_gamma_hodge_{id}"))
            .filter(|name| !used.contains(name.as_str()))
            .take(complement);
        epsilon.extend(fresh.map(Index::contravariant));
        let mut factors = vec![antisymmetric_factor(epsilon_name, &epsilon)?];
        if complement != 0 {
            let blade: Vec<_> = epsilon[indices.len()..]
                .iter()
                .filter_map(Index::name)
                .map(Index::covariant)
                .collect();
            factors.push(antisymmetric_factor(gamma_name, &blade)?);
        }
        let coefficient = BigRational::new(BigInt::one(), factorial(complement));
        let tensor = TensorSum::new([(coefficient, TensorProduct::new(factors)?)])?;
        Ok((phase, tensor))
    }

    /// Scalar multiplying `Γ^B` in `Γ^{a₁…aₖ} Γ^B Γ_{a₁…aₖ}`, where `B` has rank `r`.
    /// The summed indices are ordered, not restricted to increasing tuples.
    pub fn sandwich_coefficient(&self, k: usize, r: usize) -> BigInt {
        let sum = self.sandwich_blade_sum(k, r);
        if sum.is_zero() {
            sum
        } else {
            sum * factorial(k)
        }
    }

    // The rank sum over increasing multi-indices, also used in Fierz coefficients.
    pub(super) fn sandwich_blade_sum(&self, k: usize, r: usize) -> BigInt {
        let dimension = self.signature.dimension();
        if k > dimension || r > dimension {
            return BigInt::zero();
        }
        let complement = dimension - r;
        let first = k.saturating_sub(complement);
        let last = k.min(r);
        let mut weight = binomial(r, first) * binomial(complement, k - first);
        let mut sum = BigInt::zero();
        for j in first..=last {
            if is_odd(j) {
                sum -= &weight;
            } else {
                sum += &weight;
            }
            if j < last {
                weight *= BigInt::from(r - j) * BigInt::from(k - j);
                weight /= BigInt::from(j + 1) * BigInt::from(complement - (k - j) + 1);
            }
        }
        if reversal_is_odd(k) ^ (is_odd(k) && is_odd(r)) {
            -sum
        } else {
            sum
        }
    }

    fn trace_with_grades(
        &self,
        blades: &[&[Index]],
        grades: wick::Grades,
    ) -> Result<GammaTrace, GammaError> {
        let expansion = wick::expand(
            self.signature.dimension(),
            self.match_limit,
            blades,
            &[],
            grades,
        )?;
        let expansion = if expansion.is_zero() {
            expansion
        } else {
            expansion.scaled(BigRational::from_integer(
                self.signature.spinors().dimension(),
            ))?
        };
        Ok(GammaTrace {
            expansion,
            volume_phase: self.signature.volume_phase().inverse(),
        })
    }
}

impl GammaExpansion {
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&BigRational, &GammaMonomial)> {
        self.terms
            .iter()
            .map(|(monomial, coefficient)| (coefficient, monomial))
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Applies a symbolic prefactor to every coefficient and returns its global
    /// domain conditions, including when there are no surviving monomials.
    pub fn weighted_terms<'a>(
        &'a self,
        prefactor: &'a Expr,
    ) -> (
        &'a [DomainCondition],
        impl ExactSizeIterator<Item = (Expr, &'a GammaMonomial)> + 'a,
    ) {
        let terms = self.terms().map(move |(factor, monomial)| {
            (
                Expr::mul([
                    prefactor.clone(),
                    Expr::from_normalized_rational(factor.clone()),
                ]),
                monomial,
            )
        });
        (prefactor.domain_conditions(), terms)
    }

    /// Multiplies by an exact rational, preserving the free index signature even for zero.
    pub fn scaled(mut self, scalar: BigRational) -> Result<Self, GammaError> {
        let (numerator, denominator) = scalar.into_raw();
        if denominator.is_zero() {
            return Err(TensorError::ZeroDenominator.into());
        }
        if numerator.is_zero() {
            self.terms.clear();
        } else {
            let scalar = BigRational::new(numerator, denominator);
            for coefficient in self.terms.values_mut() {
                *coefficient *= &scalar;
            }
        }
        Ok(self)
    }

    /// Embeds the expansion as a tensor sum; each monomial has at most one gamma factor.
    pub fn to_tensor_sum(
        &self,
        metric: &TensorMetric,
        gamma_name: &str,
    ) -> Result<TensorSum, GammaError> {
        let terms = self
            .terms()
            .map(|(coefficient, monomial)| (coefficient.clone(), monomial));
        tensor_sum(terms, &self.free_indices, metric, gamma_name)
    }
}

impl GammaMonomial {
    pub fn blade(&self) -> &[Index] {
        &self.blade
    }

    pub fn metrics(&self) -> &[[Index; 2]] {
        &self.metrics
    }
}

impl GammaTrace {
    /// Rational terms with their phase. A nonempty blade denotes a volume form.
    pub fn terms(
        &self,
    ) -> impl ExactSizeIterator<Item = (GammaPhase, &BigRational, &GammaMonomial)> {
        self.expansion.terms().map(|(coefficient, monomial)| {
            let phase = if monomial.blade.is_empty() {
                GammaPhase::One
            } else {
                self.volume_phase
            };
            (phase, coefficient, monomial)
        })
    }

    /// Multiplies both parts of the trace by the same exact rational.
    pub fn scaled(mut self, scalar: BigRational) -> Result<Self, GammaError> {
        self.expansion = self.expansion.scaled(scalar)?;
        Ok(self)
    }

    /// Converts the trace into `(real, imaginary)` parts in the given tensor notation.
    pub fn to_tensor_sums(
        &self,
        metric: &TensorMetric,
        epsilon_name: &str,
    ) -> Result<(TensorSum, TensorSum), GammaError> {
        let part = |imaginary| {
            let terms = self
                .terms()
                .filter(|(phase, _, _)| is_odd(usize::from(phase.exponent())) == imaginary)
                .map(|(phase, coefficient, monomial)| {
                    let coefficient = if phase.exponent() >= 2 {
                        -coefficient
                    } else {
                        coefficient.clone()
                    };
                    (coefficient, monomial)
                });
            tensor_sum(terms, &self.expansion.free_indices, metric, epsilon_name)
        };
        Ok((part(false)?, part(true)?))
    }
}

fn tensor_sum<'a>(
    terms: impl Iterator<Item = (BigRational, &'a GammaMonomial)>,
    free_indices: &[Index],
    metric: &TensorMetric,
    blade_name: &str,
) -> Result<TensorSum, GammaError> {
    let mut products = Vec::new();
    for (coefficient, monomial) in terms {
        let mut factors = Vec::new();
        for [first, second] in &monomial.metrics {
            let a = first.name().ok_or(GammaError::UnnamedIndex)?;
            let b = second.name().ok_or(GammaError::UnnamedIndex)?;
            factors.push(match (first.variance(), second.variance()) {
                (Variance::Covariant, Variance::Covariant) => metric.covariant(a, b),
                (Variance::Contravariant, Variance::Contravariant) => metric.contravariant(a, b),
                (Variance::Covariant, Variance::Contravariant) => TensorMetric::identity(b, a),
                (Variance::Contravariant, Variance::Covariant) => TensorMetric::identity(a, b),
            });
        }
        if !monomial.blade.is_empty() {
            factors.push(antisymmetric_factor(blade_name, &monomial.blade)?);
        }
        products.push((coefficient, TensorProduct::new(factors)?));
    }
    if products.is_empty() {
        zero_tensor(free_indices, blade_name)
    } else {
        Ok(TensorSum::new(products)?)
    }
}

fn zero_tensor(indices: &[Index], name: &str) -> Result<TensorSum, GammaError> {
    if indices.is_empty() {
        return Ok(TensorSum::default());
    }
    let head = TensorHead::unsymmetric(name, indices.iter().map(Index::variance).collect());
    let tensor = TensorFactor::new(head, indices.to_vec())?;
    Ok(TensorSum::new([(
        BigRational::zero(),
        TensorProduct::new(vec![tensor])?,
    )])?)
}

fn antisymmetric_factor(name: &str, indices: &[Index]) -> Result<TensorFactor, TensorError> {
    let slots: Vec<_> = indices.iter().map(Index::variance).collect();
    let mut generators = Vec::new();
    for variance in [Variance::Covariant, Variance::Contravariant] {
        let axes: Vec<_> = slots
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v == variance).then_some(i))
            .collect();
        if let [first, second, ..] = axes.as_slice() {
            let mut swap: Vec<_> = (0..indices.len()).collect();
            swap.swap(*first, *second);
            generators.push(SignedPermutation::new(swap, Sign::Negative)?);
        }
        if axes.len() > 2 {
            let mut cycle: Vec<_> = (0..indices.len()).collect();
            for (&from, &to) in axes.iter().zip(axes.iter().cycle().skip(1)) {
                cycle[from] = to;
            }
            generators.push(SignedPermutation::new(cycle, sign(is_odd(axes.len() - 1)))?);
        }
    }
    TensorFactor::new(TensorHead::new(name, slots, generators)?, indices.to_vec())
}

fn factorial(n: usize) -> BigInt {
    (2..=n).fold(BigInt::one(), |acc, i| acc * i)
}

fn binomial(n: usize, k: usize) -> BigInt {
    let k = k.min(n - k);
    (1..=k).fold(BigInt::one(), |acc, i| acc * (n - k + i) / i)
}

fn is_odd(integer: usize) -> bool {
    integer % 2 == 1
}

fn reversal_is_odd(rank: usize) -> bool {
    is_odd(rank / 2)
}

fn sign(odd: bool) -> Sign {
    if odd { Sign::Negative } else { Sign::Positive }
}

#[cfg(test)]
mod tests;
