//! Exact Lorentz projection of tensor numerators, with one-loop dimension shifts.

use std::collections::{BTreeSet, HashMap};

use num_traits::Signed;
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, ExprError, ExprView, Symbol, expand, substitute};
use thiserror::Error;

use crate::index::{Dimension, Dimensions, Index, IndexPosition, IndexSpace};
use crate::kinematics::{Momentum, dot};
use crate::tensor::{TensorError, TensorExpr, TensorFactor, TensorTerm};

mod dimension_shift;
mod projection;

pub use dimension_shift::{DimensionShiftError, DimensionShiftTerm};
use projection::Projection;

/// Errors in the input or the exact tensor projection.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TensorReductionError {
    /// The external Gram basis repeats a vector.
    #[error("duplicate external basis momentum `{0}`")]
    DuplicateExternalMomentum(Momentum),
    /// An external basis vector cannot also be integrated.
    #[error("external basis momentum `{0}` is also integrated")]
    IntegratedExternalMomentum(Momentum),
    /// An indexed integrated momentum carries a non-Lorentz index.
    #[error("integrated momentum `{0}` requires Lorentz indices")]
    NonLorentzMomentum(Momentum),
    /// Legacy error retained for API compatibility; mixed moments are now supported.
    #[error("a symmetric PV moment cannot mix integrated momenta `{0}` and `{1}`")]
    MixedIntegratedMomenta(Momentum, Momentum),
    /// Legacy error retained for API compatibility; there is no rank ceiling.
    #[error("PV tensor rank {0} exceeds 4")]
    UnsupportedRank(usize),
    /// An exact Gram system is singular or could not be constructed.
    #[error(transparent)]
    Gram(#[from] RationalFunctionMatrixError),
    /// Conversion from the rational function field failed.
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    /// Scalar construction failed, for example at a zero transverse dimension.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// An indexed contraction failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Invalid data for a specialized external Gram matrix.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ExternalGramError {
    /// The matrix must contain one row and column per momentum.
    #[error("external Gram matrix must have shape {0}×{0}")]
    Shape(usize),
    /// Opposite entries must be equal in the exact rational function field.
    #[error("external Gram entries ({0}, {1}) and ({1}, {0}) differ")]
    NotSymmetric(usize, usize),
    /// A supplied entry is not an exact rational function.
    #[error(transparent)]
    Entry(#[from] RationalFunctionError),
    /// The exact matrix could not be constructed.
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

/// Projects Lorentz moments of selected loop momenta onto metric and
/// external-momentum covariants. Any number of factors and distinct loop
/// momenta may appear in a moment.
///
/// Equality holds under integration with a weight invariant under simultaneous
/// orthogonal transformations of the loop momenta fixing the external basis.
/// In particular the weight must not contain a parity-odd transverse tensor.
/// Scalar loop products remain unevaluated.
#[derive(Clone, Debug)]
pub struct TensorReducer {
    dimension: Expr,
    integrated: BTreeSet<Momentum>,
    external: Vec<Momentum>,
    gram: Option<RationalFunctionMatrix>,
}

impl TensorReducer {
    /// Creates a vacuum reducer selecting indexed momenta by name.
    pub fn new(dimension: Expr, integrated_momenta: Vec<String>) -> Self {
        Self {
            dimension,
            integrated: integrated_momenta.into_iter().map(Momentum::new).collect(),
            external: Vec::new(),
            gram: None,
        }
    }

    /// Declares an external basis with formal Gram entries `dot(p_i, p_j)`.
    /// Indexed spectators need not belong to this basis.
    #[must_use]
    pub fn with_external_momenta(mut self, external: Vec<Momentum>) -> Self {
        self.external = external;
        self.gram = None;
        self
    }

    /// Declares an external basis with exact, possibly specialized Gram entries.
    /// Entries must be defined rational functions in the declared kinematics.
    /// A singular matrix may be stored and queried, but cannot be projected.
    pub fn with_external_gram(
        mut self,
        external: Vec<Momentum>,
        gram: Vec<Vec<Expr>>,
    ) -> Result<Self, ExternalGramError> {
        let size = external.len();
        if gram.len() != size || gram.iter().any(|row| row.len() != size) {
            return Err(ExternalGramError::Shape(size));
        }
        let entries = gram
            .iter()
            .flatten()
            .map(RationalFunction::from_expr_algebraic)
            .collect::<Result<Vec<_>, _>>()?;
        for i in 0..size {
            for j in i + 1..size {
                if entries[i * size + j] != entries[j * size + i] {
                    return Err(ExternalGramError::NotSymmetric(i, j));
                }
            }
        }
        self.external = external;
        self.gram = Some(RationalFunctionMatrix::new(size, size, entries)?);
        Ok(self)
    }

    /// Computes the exact determinant of the external Gram matrix.
    /// The empty Gram determinant is one. Formal dot products do not encode
    /// kinematic relations; pass a specialized matrix to detect those zeros.
    pub fn gram_determinant(&self) -> Result<Expr, TensorReductionError> {
        self.validate_external()?;
        if self.exceeds_ambient_dimension(&expand(&self.dimension)?) {
            return Ok(Expr::integer(0));
        }
        let gram = GramSystem::new(self)?;
        gram.render(&gram.matrix.determinant()?)
    }

    /// Replaces the selected indexed loop factors in each term with their
    /// covariant moment, then contracts spectator indices.
    ///
    /// Scalar coefficients, including pre-contracted loop `dot` expressions,
    /// are opaque. Pass loop-dependent contractions in indexed form. A
    /// specialized Gram matrix also rewrites external products in the result.
    /// Expressions with no selected indexed factors are returned unchanged.
    ///
    /// # Errors
    /// Rejects invalid bases, non-Lorentz loop factors and singular Gram
    /// matrices. For a one-loop propagator family, use
    /// [`Self::reduce_dimension_shifted`] to avoid Gram denominators entirely.
    pub fn reduce(&self, expression: &TensorExpr) -> Result<TensorExpr, TensorReductionError> {
        if !expression.terms().iter().any(|term| {
            term.factors()
                .iter()
                .any(|factor| self.integrated_factor(factor).is_some())
        }) {
            return Ok(expression.clone());
        }
        self.validate_external()?;
        let dimension = expand(&self.dimension)?;
        if self.exceeds_ambient_dimension(&dimension) {
            return Err(RationalFunctionMatrixError::Singular.into());
        }
        let projection = Projection::new(
            &self.external,
            GramSystem::new(self)?.inverse()?,
            Expr::add([
                dimension,
                Expr::integer(-num_bigint::BigInt::from(self.external.len())),
            ]),
        );
        let mut terms = Vec::new();
        for term in expression.terms() {
            let selected = self.select(term)?;
            let spectator = TensorExpr::from_term(TensorTerm::new(
                term.coefficient().clone(),
                selected.spectators,
            ));
            terms.push(projection.moment(&selected.slots)?.mul(&spectator));
        }
        let contracted = tensor_sum(&terms).contract(&self.dimensions())?;
        self.specialize_external_products(contracted)
    }

    fn validate_external(&self) -> Result<(), TensorReductionError> {
        let mut seen = BTreeSet::new();
        for momentum in &self.external {
            if self.integrated.contains(momentum) {
                return Err(TensorReductionError::IntegratedExternalMomentum(
                    momentum.clone(),
                ));
            }
            if !seen.insert(momentum) {
                return Err(TensorReductionError::DuplicateExternalMomentum(
                    momentum.clone(),
                ));
            }
        }
        Ok(())
    }

    fn exceeds_ambient_dimension(&self, dimension: &Expr) -> bool {
        matches!(dimension.view(), ExprView::Rational(d)
            if d.is_integer() && !d.is_negative()
                && d.to_integer() < self.external.len().into())
    }

    fn dimensions(&self) -> Dimensions {
        Dimensions::new(
            Dimension::from_expr(self.dimension.clone()),
            Dimension::symbolic("Nc"),
        )
    }

    fn integrated_factor<'a>(&self, factor: &'a TensorFactor) -> Option<(&'a Momentum, &'a Index)> {
        match factor {
            TensorFactor::Momentum { momentum, index } if self.integrated.contains(momentum) => {
                Some((momentum, index))
            }
            _ => None,
        }
    }

    fn select<'a>(&self, term: &'a TensorTerm) -> Result<SelectedTerm<'a>, TensorReductionError> {
        let mut slots = Vec::new();
        let mut spectators = Vec::new();
        for factor in term.factors() {
            if let Some((momentum, index)) = self.integrated_factor(factor) {
                if index.space() != IndexSpace::Lorentz {
                    return Err(TensorReductionError::NonLorentzMomentum(momentum.clone()));
                }
                slots.push((momentum, index));
            } else {
                spectators.push(factor.clone());
            }
        }
        Ok(SelectedTerm { slots, spectators })
    }

    fn specialize_external_products(
        &self,
        tensor: TensorExpr,
    ) -> Result<TensorExpr, TensorReductionError> {
        let Some(gram) = &self.gram else {
            return Ok(tensor);
        };
        let mut replacements = HashMap::new();
        for (i, p) in self.external.iter().enumerate() {
            for (j, q) in self.external.iter().enumerate().skip(i) {
                replacements.insert(dot(p, q), gram[(i, j)].to_expr()?);
            }
        }
        let terms = tensor
            .terms()
            .iter()
            .map(|term| {
                Ok(TensorExpr::from_term(TensorTerm::new(
                    substitute(term.coefficient(), &replacements)?,
                    term.factors().to_vec(),
                )))
            })
            .collect::<Result<Vec<_>, ExprError>>()?
            .into_iter()
            .filter(|term| !term.is_zero())
            .collect::<Vec<_>>();
        Ok(tensor_sum(&terms))
    }
}

struct SelectedTerm<'a> {
    slots: Vec<(&'a Momentum, &'a Index)>,
    spectators: Vec<TensorFactor>,
}

struct GramSystem {
    matrix: RationalFunctionMatrix,
    aliases: HashMap<Expr, Expr>,
}

impl GramSystem {
    fn new(reducer: &TensorReducer) -> Result<Self, TensorReductionError> {
        let mut aliases = HashMap::new();
        let matrix = if let Some(gram) = &reducer.gram {
            gram.clone()
        } else {
            let external = &reducer.external;
            let rows = (0..external.len())
                .map(|row| {
                    (0..external.len())
                        .map(|column| {
                            let (i, j) = (row.min(column), row.max(column));
                            let symbol = Symbol::new(format!("__pv_gram_{i}_{j}"));
                            aliases.insert(
                                Expr::symbol(symbol.name()),
                                dot(&external[i], &external[j]),
                            );
                            RationalFunction::variable(symbol)
                        })
                        .collect()
                })
                .collect();
            RationalFunctionMatrix::from_rows(rows)?
        };
        Ok(Self { matrix, aliases })
    }

    fn render(&self, value: &RationalFunction) -> Result<Expr, TensorReductionError> {
        let expression = value.to_expr()?;
        if self.aliases.is_empty() {
            Ok(expression)
        } else {
            Ok(substitute(&expression, &self.aliases)?)
        }
    }

    fn inverse(&self) -> Result<Vec<Expr>, TensorReductionError> {
        let determinant = self.matrix.determinant()?;
        if determinant.is_zero() {
            return Err(RationalFunctionMatrixError::Singular.into());
        }
        let inverse_determinant = Expr::pow(self.render(&determinant)?, -1)?;
        // Cofactors share a denominator, avoiding a multivariate GCD for each entry.
        let size = self.matrix.rows();
        let mut inverse = vec![Expr::integer(0); size * size];
        for i in 0..size {
            for j in i..size {
                let minor = (0..size)
                    .filter(|&row| row != i)
                    .map(|row| {
                        (0..size)
                            .filter(|&column| column != j)
                            .map(|column| self.matrix[(row, column)].clone())
                            .collect()
                    })
                    .collect();
                let cofactor = RationalFunctionMatrix::from_rows(minor)?.determinant()?;
                let sign = if (i + j) % 2 == 0 { 1 } else { -1 };
                let entry = Expr::mul([
                    Expr::integer(sign),
                    self.render(&cofactor)?,
                    inverse_determinant.clone(),
                ]);
                inverse[i * size + j] = entry.clone();
                inverse[j * size + i] = entry;
            }
        }
        Ok(inverse)
    }
}

fn visit_subsets<E>(
    size: usize,
    count: usize,
    mut visit: impl FnMut(&[usize]) -> Result<(), E>,
) -> Result<(), E> {
    let mut subset: Vec<_> = (0..count).collect();
    loop {
        visit(&subset)?;
        let Some(i) = (0..count).rfind(|&i| subset[i] < size - count + i) else {
            return Ok(());
        };
        let next = subset[i] + 1;
        for (offset, entry) in subset[i..].iter_mut().enumerate() {
            *entry = next + offset;
        }
    }
}

fn pairings(size: usize) -> Vec<Vec<usize>> {
    fn collect(partners: &mut [usize], output: &mut Vec<Vec<usize>>) {
        let Some(first) = partners.iter().position(|&slot| slot == usize::MAX) else {
            output.push(partners.to_vec());
            return;
        };
        for second in first + 1..partners.len() {
            if partners[second] == usize::MAX {
                partners[first] = second;
                partners[second] = first;
                collect(partners, output);
                partners[second] = usize::MAX;
            }
        }
        partners[first] = usize::MAX;
    }
    let mut output = Vec::new();
    collect(&mut vec![usize::MAX; size], &mut output);
    output
}

fn pairs(partners: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    partners.iter().copied().enumerate().filter(|&(i, j)| i < j)
}

fn metric_factor(left: &Index, right: &Index) -> TensorFactor {
    match (left.position(), right.position()) {
        (IndexPosition::Upper, IndexPosition::Lower) => TensorFactor::Delta {
            upper: left.clone(),
            lower: right.clone(),
        },
        (IndexPosition::Lower, IndexPosition::Upper) => TensorFactor::Delta {
            upper: right.clone(),
            lower: left.clone(),
        },
        _ => TensorFactor::Metric {
            left: left.clone(),
            right: right.clone(),
        },
    }
}

fn tensor_sum(terms: &[TensorExpr]) -> TensorExpr {
    match terms {
        [] => TensorExpr::zero(),
        [term] => term.clone(),
        _ => {
            let (left, right) = terms.split_at(terms.len() / 2);
            tensor_sum(left).add(&tensor_sum(right))
        }
    }
}
