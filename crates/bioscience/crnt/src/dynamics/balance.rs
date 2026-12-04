//! Kirchhoff stationarity and matrix-tree binomials for mass action.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix, SymbolicMatrixLimits};
use symrs_core::substitute;

use crate::deficiency::graph;
use crate::error::CrntError;
use crate::network::ReactionNetwork;

const DEFAULT_POINT_VALUE_BITS: u64 = 4_096;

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
