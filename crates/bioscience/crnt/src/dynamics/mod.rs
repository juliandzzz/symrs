//! Exact mass-action equilibria and local dynamics.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::Signed;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::decide_real_sentence;
use symrs::{
    Expr, Polynomial, Symbol, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits,
    SymbolicMatrixResource, differentiate,
};

use symrs_core::substitute;

use crate::deficiency::graph;
use crate::error::CrntError;
use crate::network::ReactionNetwork;
use crate::positive_exists;

pub use crate::network::SteadyStateSystem;

mod exact_point;

use exact_point::exact_sample;

const DEFAULT_POINT_VALUE_BITS: u64 = 4_096;

/// Exact possible signs of det(−J|_S) on strictly positive concentrations
/// and positive rate parameters, with numerical rates held fixed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeterminantSign {
    StrictlyPositive,
    StrictlyNegative,
    Nonnegative,
    Nonpositive,
    ChangesSign,
    IdenticallyZero,
}

/// Monic characteristic polynomial and leading Hurwitz determinants.
#[derive(Clone, Debug)]
pub struct HurwitzAnalysis {
    characteristic: Polynomial,
    coefficients: Vec<Polynomial>,
    determinants: Vec<Polynomial>,
}

impl ReactionNetwork {
    /// Checks balance at a complete strictly positive rational assignment.
    /// Each numerator and denominator is bounded to 4096 bits.
    pub fn is_complex_balanced(
        &self,
        point: &BTreeMap<Symbol, BigRational>,
    ) -> Result<bool, CrntError> {
        self.is_complex_balanced_with_limits(point, DEFAULT_POINT_VALUE_BITS)
    }

    /// Checks balance under an explicit bit bound on each rational in the assignment.
    pub fn is_complex_balanced_with_limits(
        &self,
        point: &BTreeMap<Symbol, BigRational>,
        max_value_bits: u64,
    ) -> Result<bool, CrntError> {
        #[expect(
            clippy::mutable_key_type,
            reason = "Expr only caches its immutable structural hash"
        )]
        let substitutions = self
            .species()
            .map(|species| species.symbol().clone())
            .chain(self.parameters())
            .map(|symbol| {
                let value = point
                    .get(&symbol)
                    .ok_or_else(|| CrntError::MissingValue(symbol.clone()))?;
                if value.numer().bits().max(value.denom().bits()) > max_value_bits {
                    return Err(CrntError::PointValueLimit {
                        symbol,
                        limit: max_value_bits,
                    });
                }
                let value = Expr::from_rational(value.clone())
                    .map_err(|_| CrntError::NonPositiveValue(symbol.clone()))?;
                if !value.as_rational().is_some_and(Signed::is_positive) {
                    return Err(CrntError::NonPositiveValue(symbol));
                }
                Ok((Expr::symbol(symbol.name()), value))
            })
            .collect::<Result<HashMap<_, _>, CrntError>>()?;
        for residual in self.complex_balance_residuals()? {
            let value = substitute(&residual.to_expr(), &substitutions)?;
            if !Polynomial::from_expr(&value)?.is_zero() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Checks balance at a complete assignment of exact positive constants.
    /// Rational values and rational multiples of positive square roots are
    /// converted to certified real algebraic numbers; every residual is then
    /// evaluated by the exact real-formula evaluator. Other exact constants
    /// are rejected instead of approximated.
    pub fn is_complex_balanced_exact(
        &self,
        point: &BTreeMap<Symbol, Expr>,
    ) -> Result<bool, CrntError> {
        let sample = exact_sample(
            self.species()
                .map(|species| species.symbol().clone())
                .chain(self.parameters()),
            point,
        )?;
        let formula = RealFormula::and_all(
            self.complex_balance_residuals()?
                .into_iter()
                .map(RealFormula::eq_zero),
        );
        Ok(formula.evaluate(&sample, CadLimits::default())?)
    }

    fn complex_balance_residuals(&self) -> Result<Vec<Polynomial>, CrntError> {
        let mut contributions = vec![Vec::new(); self.complex_count()];
        for ((a, b), rate) in self.complex_edges().zip(self.rates()?) {
            if a != b {
                contributions[a].push(Expr::mul([Expr::integer(-1), rate.clone()]));
                contributions[b].push(rate);
            }
        }
        contributions
            .into_iter()
            .map(|terms| Ok(Polynomial::from_expr(&Expr::add(terms))?))
            .collect()
    }

    /// Computes the full mass-action Jacobian in species order.
    pub fn jacobian(&self) -> Result<SymbolicExprMatrix, CrntError> {
        self.jacobian_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the Jacobian under explicit symbolic matrix limits.
    pub fn jacobian_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let dimension = self.species().len();
        for (resource, used, limit) in [
            (SymbolicMatrixResource::Rows, dimension, limits.max_rows),
            (
                SymbolicMatrixResource::Columns,
                dimension,
                limits.max_columns,
            ),
            (
                SymbolicMatrixResource::InputEntries,
                dimension.saturating_mul(dimension),
                limits.max_input_entries,
            ),
        ] {
            if used > limit {
                return Err(SymbolicMatrixError::ResourceLimit { resource, limit }.into());
            }
        }
        let rows = self
            .mass_action_odes()?
            .iter()
            .map(|ode| {
                self.species()
                    .map(|species| differentiate(ode, species.symbol()))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SymbolicExprMatrix::from_rows_with_limits(rows, limits)?)
    }
}

/// The column-conservative kinetic Laplacian Ak, indexed by complexes.
pub fn kinetic_laplacian(
    network: &ReactionNetwork,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    let entries = network
        .complex_edges()
        .zip(network.reactions())
        .filter(|((a, b), _)| a != b)
        .flat_map(|((a, b), reaction)| {
            let rate = reaction.rate_constant();
            [
                (a, a, Expr::mul([Expr::integer(-1), rate.clone()])),
                (b, a, rate.clone()),
            ]
        });
    let n = network.complex_count();
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        n, n, entries, limits,
    )?)
}

/// The polynomial residuals Ak Ψ(x), equivalent to complex balance when all vanish.
pub fn complex_balance_residuals(network: &ReactionNetwork) -> Result<Vec<Polynomial>, CrntError> {
    network.complex_balance_residuals()
}

/// Checks complex balance at a complete strictly positive rational assignment.
pub fn is_complex_balanced(
    network: &ReactionNetwork,
    point: &BTreeMap<Symbol, BigRational>,
    max_value_bits: u64,
) -> Result<bool, CrntError> {
    network.is_complex_balanced_with_limits(point, max_value_bits)
}

/// Positive complex-balance equations for a weakly reversible graph. In each
/// linkage class these equate Ψ_i/κ_i with the reference ratio Ψ_0/κ_0,
/// where κ_i is the sum of the weights of spanning trees oriented toward i.
/// The polynomials are binomial in concentration monomials; the coefficients
/// may be polynomial in the rate parameters.
pub fn complex_balance_binomials(
    network: &ReactionNetwork,
    limits: SymbolicMatrixLimits,
) -> Result<Vec<Polynomial>, CrntError> {
    let groups = graph::partition(network.complex_count(), network.complex_edges());
    if !groups.iter().all(|group| group.strongly_connected) {
        return Err(CrntError::NotWeaklyReversible);
    }
    let laplacian = kinetic_laplacian(network, limits)?;
    let mut equations = Vec::new();
    for group in groups {
        let [reference, rest @ ..] = group.complexes.as_slice() else {
            unreachable!("nonempty linkage class")
        };
        if rest.is_empty() {
            continue;
        }
        let monomial = |index| {
            network
                .complex(index)
                .expect("valid linkage index")
                .monomial()
        };
        let k_reference = tree_constant(&laplacian, &group.complexes, *reference, limits)?;
        let psi_reference = monomial(*reference)?;
        for &root in rest {
            let k_root = tree_constant(&laplacian, &group.complexes, root, limits)?;
            let equation = Expr::add([
                Expr::mul([k_reference.clone(), monomial(root)?]),
                Expr::mul([Expr::integer(-1), k_root, psi_reference.clone()]),
            ]);
            equations.push(Polynomial::from_expr(&equation)?);
        }
    }
    Ok(equations)
}

/// Full Jacobian in species order.
pub fn jacobian(
    network: &ReactionNetwork,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    network.jacobian_with_limits(limits)
}

/// Restricts J to the stoichiometric subspace S, omitting conserved directions.
/// At a boundary equilibrium this is the linearization on the entire
/// stoichiometric affine space, not just on the invariant boundary face.
pub fn reduced_jacobian(
    network: &ReactionNetwork,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    let space = network.stoichiometric_space(limits)?;
    space.restrict(&jacobian(network, limits)?, limits)
}

/// Classifies det(−J|_S) exactly. For independently variable reaction rates,
/// a strict sign certifies mass-action injectivity on every positive
/// compatibility class (the Craciun–Feinberg determinant criterion). A sign
/// change is not by itself a witness to multiple steady states. Shared or
/// fixed rate parameters are tested by CAD when the coefficient signs do not decide.
/// The classification is on the open positive orthant; it does not exclude
/// equilibria on boundary faces or classify their stability.
pub fn reduced_determinant_sign(
    network: &ReactionNetwork,
    matrix_limits: SymbolicMatrixLimits,
    cad_limits: CadLimits,
) -> Result<DeterminantSign, CrntError> {
    let matrix = reduced_jacobian(network, matrix_limits)?;
    let determinant = matrix.determinant_with_limits(matrix_limits)?;
    let sign = if matrix.rows().is_multiple_of(2) {
        1
    } else {
        -1
    };
    let polynomial = Polynomial::from_expr(&Expr::mul([Expr::integer(sign), determinant]))?;
    if polynomial.is_zero() {
        return Ok(DeterminantSign::IdenticallyZero);
    }
    if polynomial
        .terms()
        .all(|(_, coefficient)| coefficient.is_positive())
    {
        return Ok(DeterminantSign::StrictlyPositive);
    }
    if polynomial
        .terms()
        .all(|(_, coefficient)| coefficient.is_negative())
    {
        return Ok(DeterminantSign::StrictlyNegative);
    }
    if network.has_independent_rates() {
        // In reaction fluxes and inverse concentrations the restricted
        // determinant is separately square-free and homogeneous in both
        // groups (Cauchy–Binet). Each minor term can therefore dominate
        // by scaling its selected variables. With independent k, the change
        // of coordinates from (x, k) to (1/x, v) is a positive bijection.
        return Ok(DeterminantSign::ChangesSign);
    }
    classify_sign_by_cad(&polynomial, cad_limits)
}

impl HurwitzAnalysis {
    /// Computes p(λ) = det(λI − J) and Δ1 through Δ_(n−1) within matrix limits.
    /// Supply the restricted Jacobian when conserved directions are present.
    pub fn from_jacobian(
        jacobian: &SymbolicExprMatrix,
        lambda: &Symbol,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, CrntError> {
        let characteristic = Polynomial::from_expr(
            &jacobian.characteristic_polynomial_with_limits(lambda, limits)?,
        )?;
        let degree = jacobian.rows();
        let coefficients = characteristic_coefficients(&characteristic, lambda, degree)?;
        let determinants = (1..degree)
            .map(|size| hurwitz_minor(&coefficients, size, limits))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            characteristic,
            coefficients,
            determinants,
        })
    }

    /// The exact polynomial in λ with coefficients polynomial in state and rates.
    pub fn characteristic_polynomial(&self) -> &Polynomial {
        &self.characteristic
    }

    /// Coefficients a0 = 1, a1, …, an in descending powers of λ.
    pub fn coefficients(&self) -> impl ExactSizeIterator<Item = &Polynomial> {
        self.coefficients.iter()
    }

    pub fn determinants(&self) -> impl ExactSizeIterator<Item = &Polynomial> {
        self.determinants.iter()
    }

    /// Liu's spectral Hopf conditions: Δ_(n−1) = 0, all preceding Δ > 0,
    /// and an > 0. For a Hopf bifurcation, impose the steady-state and positivity
    /// equations and additionally check transversality and nonlinear nondegeneracy.
    pub fn spectral_hopf_conditions(&self) -> Result<RealFormula, CrntError> {
        let Some((last, previous)) = self.determinants.split_last() else {
            return Err(CrntError::NoHopfPair);
        };
        let constant = self
            .coefficients
            .last()
            .expect("monic polynomial has coefficients");
        let conditions = previous
            .iter()
            .cloned()
            .map(|delta| RealFormula::atom(delta, RelationOp::Gt))
            .chain([
                RealFormula::atom(last.clone(), RelationOp::Eq),
                RealFormula::atom(constant.clone(), RelationOp::Gt),
            ])
            .collect();
        Ok(RealFormula::And(conditions))
    }
}

fn tree_constant(
    laplacian: &SymbolicExprMatrix,
    group: &[usize],
    root: usize,
    limits: SymbolicMatrixLimits,
) -> Result<Expr, CrntError> {
    let retained = group.iter().copied().filter(|&index| index != root);
    let entries = retained.clone().enumerate().flat_map(|(i, row)| {
        retained.clone().enumerate().filter_map(move |(j, column)| {
            laplacian
                .get(row, column)
                .map(|entry| (i, j, Expr::mul([Expr::integer(-1), entry.clone()])))
        })
    });
    let size = group.len() - 1;
    let minor = SymbolicExprMatrix::from_triplets_with_limits(size, size, entries, limits)?;
    Ok(minor.determinant_with_limits(limits)?)
}

fn classify_sign_by_cad(
    polynomial: &Polynomial,
    limits: CadLimits,
) -> Result<DeterminantSign, CrntError> {
    let exists = |relation| -> Result<bool, CrntError> {
        let sentence = positive_exists(RealFormula::atom(polynomial.clone(), relation))?;
        Ok(decide_real_sentence(&sentence, limits)?.is_true())
    };
    if !exists(RelationOp::Gt)? {
        return Ok(if exists(RelationOp::Eq)? {
            DeterminantSign::Nonpositive
        } else {
            DeterminantSign::StrictlyNegative
        });
    }
    if exists(RelationOp::Lt)? {
        return Ok(DeterminantSign::ChangesSign);
    }
    Ok(if exists(RelationOp::Eq)? {
        DeterminantSign::Nonnegative
    } else {
        DeterminantSign::StrictlyPositive
    })
}

fn characteristic_coefficients(
    polynomial: &Polynomial,
    lambda: &Symbol,
    degree: usize,
) -> Result<Vec<Polynomial>, CrntError> {
    let variables = polynomial.variables();
    let spectral = variables.binary_search(lambda).ok();
    let mut groups = vec![Vec::new(); degree + 1];
    for (powers, coefficient) in polynomial.terms() {
        let power = spectral.map_or(0, |index| powers[index] as usize);
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (index, (variable, &exponent)) in variables.iter().zip(powers).enumerate() {
            if spectral != Some(index) && exponent != 0 {
                factors.push(Expr::pow(Expr::symbol(variable.name()), exponent)?);
            }
        }
        groups[degree - power].push(Expr::mul(factors));
    }
    groups
        .into_iter()
        .map(|group| Ok(Polynomial::from_expr(&Expr::add(group))?))
        .collect()
}

fn hurwitz_minor(
    coefficients: &[Polynomial],
    size: usize,
    limits: SymbolicMatrixLimits,
) -> Result<Polynomial, CrntError> {
    let entries = (0..size).flat_map(|row| {
        (0..size).filter_map(move |column| {
            let index = (2 * column + 1).checked_sub(row)?;
            coefficients
                .get(index)
                .filter(|coefficient| !coefficient.is_zero())
                .map(|coefficient| (row, column, coefficient.to_expr()))
        })
    });
    let matrix = SymbolicExprMatrix::from_triplets_with_limits(size, size, entries, limits)?;
    Ok(Polynomial::from_expr(
        &matrix.determinant_with_limits(limits)?,
    )?)
}
