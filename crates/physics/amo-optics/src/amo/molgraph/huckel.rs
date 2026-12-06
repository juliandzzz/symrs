//! Homogeneous Hückel Hamiltonians and basis-independent spectral filling.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    RealAlgebraic, RealAlgebraicLimits, SymbolicExprMatrix, SymbolicMatrixLimits,
    real_roots_with_limits,
};
use symrs_algebra::{BinaryPrecision, Polynomial, UniPolynomial, ball::RealBall};
use symrs_core::{Expr, Symbol};

use super::{MolGraphError, MolecularGraph, Result, check_order};

const MAX_SITES: usize = 128;

/// Order, exact algebra, and interval refinement limits for homogeneous Hückel theory.
#[derive(Clone, Copy, Debug)]
pub struct HuckelLimits {
    max_sites: usize,
    matrix: SymbolicMatrixLimits,
    roots: RealAlgebraicLimits,
    max_refinement_rounds: usize,
}

impl Default for HuckelLimits {
    fn default() -> Self {
        Self {
            max_sites: 16,
            matrix: SymbolicMatrixLimits::default(),
            roots: RealAlgebraicLimits::default(),
            max_refinement_rounds: 128,
        }
    }
}

impl HuckelLimits {
    /// Bounds π-system order, with a hard ceiling of 128 sites.
    #[must_use]
    pub const fn with_max_sites(mut self, limit: usize) -> Self {
        self.max_sites = limit;
        self
    }

    /// Sets the limits sent to the symbolic matrix kernel, including determinant order.
    #[must_use]
    pub const fn with_matrix(mut self, limits: SymbolicMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }

    /// Sets the root isolation and refinement limits.
    #[must_use]
    pub const fn with_real_algebraic(mut self, limits: RealAlgebraicLimits) -> Self {
        self.roots = limits;
        self
    }

    /// Bounds enclosure refinement rounds, each refining every contributing root once.
    #[must_use]
    pub const fn with_max_refinement_rounds(mut self, limit: usize) -> Self {
        self.max_refinement_rounds = limit;
        self
    }
}

/// One eigenvalue λ of the adjacency matrix with its eigenspace occupancy.
#[derive(Clone, Debug)]
pub struct HuckelLevel {
    eigenvalue: RealAlgebraic,
    multiplicity: usize,
    occupation: BigRational,
}

impl HuckelLevel {
    /// The dimensionless eigenvalue λ; the orbital energy is α + βλ.
    pub const fn eigenvalue(&self) -> &RealAlgebraic {
        &self.eigenvalue
    }
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }
    /// Electrons per spatial orbital, equal across the eigenspace.
    pub const fn occupation(&self) -> &BigRational {
        &self.occupation
    }
}

/// The eigenspaces of a π skeleton, ordered from lowest to highest energy (β < 0).
#[derive(Debug)]
pub struct HuckelSpectrum<'a> {
    graph: &'a MolecularGraph,
    electrons: usize,
    levels: Vec<HuckelLevel>,
    minimal_polynomial: UniPolynomial,
}

/// An exact value `constant + sum_i weight_i * numerator(root_i) / denominator(root_i)`.
///
/// Every root has a polynomial and rational isolating interval; the shared
/// denominator is nonzero at all contributing roots. No decimal approximations
/// or choices of eigenvector basis are required for this representation.
#[derive(Debug)]
pub struct SpectralSum<'a> {
    constant: BigRational,
    terms: Vec<(&'a RealAlgebraic, BigRational)>,
    numerator: UniPolynomial,
    denominator: UniPolynomial,
}

/// Constructs `H = αI + βA`. Every vertex represents one equivalent π orbital,
/// and every bond has the same hopping strength, irrespective of label.
pub fn huckel_hamiltonian(
    graph: &MolecularGraph,
    alpha: &Expr,
    beta: &Expr,
    limits: HuckelLimits,
) -> Result<SymbolicExprMatrix> {
    let n = graph.order();
    check_order(n, limits.max_sites.min(MAX_SITES))?;
    let diagonal = (0..n)
        .filter(|_| !alpha.is_zero())
        .map(|i| (i, i, alpha.clone()));
    let hopping = graph.bonds().filter(|_| !beta.is_zero()).flat_map(|bond| {
        let [i, j] = bond.endpoints();
        [(i, j, beta.clone()), (j, i, beta.clone())]
    });
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        n,
        n,
        diagonal.chain(hopping),
        limits.matrix,
    )?)
}

/// Computes `det(xI - A)` of the unweighted adjacency matrix.
pub fn characteristic_polynomial(
    graph: &MolecularGraph,
    limits: HuckelLimits,
) -> Result<UniPolynomial> {
    let adjacency = huckel_hamiltonian(graph, &Expr::integer(0), &Expr::integer(1), limits)?;
    let x = Symbol::new("x");
    let expression = adjacency.characteristic_polynomial_with_limits(&x, limits.matrix)?;
    let polynomial = Polynomial::from_expr(&expression)
        .expect("characteristic polynomial over rational entries is polynomial");
    Ok(
        UniPolynomial::from_polynomial(&polynomial, &x, graph.order())
            .expect("characteristic polynomial is monic of matrix order"),
    )
}

/// Fills the exact eigenspaces with the supplied number of π electrons.
///
/// β is assumed strictly negative. Orbitals accommodate two electrons;
/// a partially occupied degenerate shell shares its electrons equally
/// among all orbitals. This is the symmetric ensemble convention (not a
/// spin-resolved or symmetry-broken state); in a neutral 4k-cycle the two
/// zero modes each have occupancy one.
pub fn huckel_spectrum(
    graph: &MolecularGraph,
    electrons: usize,
    limits: HuckelLimits,
) -> Result<HuckelSpectrum<'_>> {
    let n = graph.order();
    check_order(n, limits.max_sites.min(MAX_SITES))?;
    if electrons > 2 * n {
        return Err(MolGraphError::ElectronCapacity {
            sites: n,
            electrons,
        });
    }
    let characteristic = characteristic_polynomial(graph, limits)?;
    let repeats = characteristic.gcd(&characteristic.derivative());
    let minimal_polynomial = characteristic
        .exact_quotient(&repeats)
        .expect("GCD divides characteristic polynomial");
    let x = Symbol::new("x");
    let roots = real_roots_with_limits(&minimal_polynomial.to_polynomial(&x), limits.roots)?;
    let multiplicities = multiplicities(&roots, repeats, &x, limits.roots)?;
    debug_assert_eq!(multiplicities.iter().sum::<usize>(), n);
    let mut unfilled = electrons;
    let levels = roots
        .into_iter()
        .zip(multiplicities)
        .rev()
        .map(|(eigenvalue, multiplicity)| {
            let filled = unfilled.min(2 * multiplicity);
            unfilled -= filled;
            HuckelLevel {
                eigenvalue,
                multiplicity,
                occupation: BigRational::new(filled.into(), multiplicity.into()),
            }
        })
        .collect();
    Ok(HuckelSpectrum {
        graph,
        electrons,
        levels,
        minimal_polynomial,
    })
}

impl HuckelSpectrum<'_> {
    pub const fn electrons(&self) -> usize {
        self.electrons
    }
    pub fn levels(&self) -> &[HuckelLevel] {
        &self.levels
    }

    /// Returns the exact coefficient C in the energy `N α + C β`, where
    /// N is the number of electrons.
    pub fn pi_energy_beta_coefficient(&self) -> SpectralSum<'_> {
        let terms = self
            .occupied()
            .map(|level| {
                (
                    &level.eigenvalue,
                    &level.occupation * BigInt::from(level.multiplicity),
                )
            })
            .collect();
        SpectralSum {
            constant: BigRational::zero(),
            terms,
            numerator: UniPolynomial::monomial(1, BigRational::one()),
            denominator: UniPolynomial::one(),
        }
    }

    /// Returns the β coefficient of the energy relative to `N/2` isolated double bonds.
    ///
    /// Each hypothetical isolated bond has two electrons in its bonding orbital
    /// and contributes `2α + 2β`, so the reference has coefficient `N`. This
    /// does not require the π skeleton itself to admit a dimer covering.
    pub fn delocalization_beta_coefficient(&self) -> Result<SpectralSum<'_>> {
        if !self.electrons.is_multiple_of(2) {
            return Err(MolGraphError::OddLocalizedReference(self.electrons));
        }
        let mut energy = self.pi_energy_beta_coefficient();
        energy.constant = -BigRational::from_integer(self.electrons.into());
        Ok(energy)
    }

    /// The Coulson π bond order (`i != j`) or electron population (`i == j`),
    /// i.e. the (i, j) entry of the spin-summed density matrix.
    pub fn coulson_bond_order(&self, i: usize, j: usize) -> Result<SpectralSum<'_>> {
        self.graph.check_atom(i)?;
        self.graph.check_atom(j)?;
        let terms = self
            .occupied()
            .map(|level| (&level.eigenvalue, level.occupation.clone()))
            .collect();
        Ok(SpectralSum {
            constant: BigRational::zero(),
            terms,
            numerator: projector_numerator(self.graph, &self.minimal_polynomial, i, j),
            denominator: self.minimal_polynomial.derivative(),
        })
    }

    fn occupied(&self) -> impl Iterator<Item = &HuckelLevel> {
        self.levels
            .iter()
            .filter(|level| !level.occupation.is_zero())
    }
}

impl<'a> SpectralSum<'a> {
    pub const fn constant(&self) -> &BigRational {
        &self.constant
    }
    pub fn terms(&self) -> &[(&'a RealAlgebraic, BigRational)] {
        &self.terms
    }
    pub const fn numerator(&self) -> &UniPolynomial {
        &self.numerator
    }
    pub const fn denominator(&self) -> &UniPolynomial {
        &self.denominator
    }

    /// Encloses the exact sum in an interval of at most the requested width.
    /// Insufficient precision or exhausted refinement returns an error.
    pub fn enclosure(
        &self,
        max_width: &BigRational,
        precision: BinaryPrecision,
        limits: HuckelLimits,
    ) -> Result<RealBall> {
        if !max_width.is_positive() {
            return Err(MolGraphError::InvalidEnclosureWidth);
        }
        let mut roots: Vec<_> = self.terms.iter().map(|(root, _)| (*root).clone()).collect();
        for round in 0..=limits.max_refinement_rounds {
            if let Some(ball) = self.try_enclosure(&roots, precision)
                && ball.width() <= *max_width
            {
                return Ok(ball);
            }
            if round < limits.max_refinement_rounds {
                for root in &mut roots {
                    root.refine_with_limits(limits.roots)?;
                }
            }
        }
        Err(MolGraphError::EnclosureLimit(limits.max_refinement_rounds))
    }

    fn try_enclosure(
        &self,
        roots: &[RealAlgebraic],
        precision: BinaryPrecision,
    ) -> Option<RealBall> {
        let mut sum = RealBall::from_rational(&self.constant, precision);
        for (root, (_, weight)) in roots.iter().zip(&self.terms) {
            let interval = root.isolating_interval();
            let root = RealBall::from_bounds(
                interval.lower().clone(),
                interval.upper().clone(),
                precision,
            )
            .expect("isolating interval is ordered");
            let denominator = evaluate_ball(&self.denominator, &root);
            if denominator.contains_zero() {
                return None;
            }
            let numerator = evaluate_ball(&self.numerator, &root);
            let contribution = numerator
                .div(&denominator)
                .expect("denominator interval excludes zero");
            sum = sum.add(&contribution.mul(&RealBall::from_rational(weight, precision)));
        }
        Some(sum)
    }
}

fn multiplicities(
    roots: &[RealAlgebraic],
    mut repeats: UniPolynomial,
    x: &Symbol,
    limits: RealAlgebraicLimits,
) -> Result<Vec<usize>> {
    let mut counts = vec![1; roots.len()];
    // Each GCD layer decreases every repeated-root multiplicity by one.
    while repeats.degree().is_some_and(|degree| degree > 0) {
        let mut i = 0;
        for root in real_roots_with_limits(&repeats.to_polynomial(x), limits)? {
            // Repeated roots are an ordered subsequence of the original roots.
            while root
                .compare_rational_with_limits(roots[i].isolating_interval().upper(), limits)?
                == Ordering::Greater
            {
                i += 1;
            }
            counts[i] += 1;
            i += 1;
        }
        repeats = repeats.gcd(&repeats.derivative());
    }
    Ok(counts)
}

fn projector_numerator(
    graph: &MolecularGraph,
    minimal: &UniPolynomial,
    i: usize,
    j: usize,
) -> UniPolynomial {
    // If q is the square-free spectrum polynomial, P_r = (q(A) - q(r)) / (A - rI)
    // divided by q'(r), with the first quotient taken *formally* as a polynomial.
    let degree = minimal
        .degree()
        .expect("nonempty graph has nonempty spectrum");
    let mut state = vec![BigInt::zero(); graph.order()];
    state[j] = BigInt::one();
    let mut moments = vec![BigRational::from_integer(state[i].clone())];
    for _ in 1..degree {
        state = (0..graph.order())
            .map(|atom| {
                graph
                    .neighbors(atom)
                    .iter()
                    .map(|&(neighbor, _)| &state[neighbor])
                    .sum()
            })
            .collect();
        moments.push(BigRational::from_integer(state[i].clone()));
    }
    let coefficients = (0..degree).map(|power| {
        (power + 1..=degree)
            .map(|k| &minimal[k] * &moments[k - 1 - power])
            .sum()
    });
    UniPolynomial::from_coefficients(coefficients)
}

fn evaluate_ball(polynomial: &UniPolynomial, value: &RealBall) -> RealBall {
    let precision = value.precision();
    polynomial
        .coefficients()
        .iter()
        .rev()
        .fold(RealBall::zero(precision), |acc, coefficient| {
            acc.mul(value)
                .add(&RealBall::from_rational(coefficient, precision))
        })
}
