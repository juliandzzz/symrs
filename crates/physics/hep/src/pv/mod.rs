//! Exact Lorentz projection of tensor numerators, with one-loop dimension shifts.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_traits::Signed;
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, ExprError, ExprView, Symbol, expand, substitute};
use thiserror::Error;

use crate::index::{Dimension, Dimensions, Index, IndexPosition, IndexSpace};
use crate::kinematics::{Momentum, dot};
use crate::tensor::{TensorError, TensorExpr, TensorFactor, TensorTerm};

mod projection;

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

/// One scalar integral multiplied by an external tensor coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DimensionShiftTerm {
    tensor: TensorExpr,
    dimension_shift: usize,
    propagator_powers: Vec<u32>,
}

impl DimensionShiftTerm {
    /// The external tensor coefficient multiplying the scalar integral.
    pub fn tensor(&self) -> &TensorExpr {
        &self.tensor
    }

    /// The even additive dimension offset relative to the original integral.
    pub fn dimension_shift(&self) -> usize {
        self.dimension_shift
    }

    /// The shifted integral's powers, in the supplied propagator order.
    pub fn propagator_powers(&self) -> &[u32] {
        &self.propagator_powers
    }
}

/// Errors in the one-loop dimension shift.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DimensionShiftError {
    /// One-loop shifts require exactly one selected integration momentum.
    #[error("one-loop dimension shift requires one integrated momentum, got {0}")]
    LoopCount(usize),
    /// Each propagator needs a shift (possibly zero) and a positive power.
    #[error("dimension shift requires equally many nonempty propagator shifts and powers")]
    PropagatorCount,
    /// A propagator power must be positive.
    #[error("propagator {0} has zero power")]
    ZeroPower(usize),
    /// Raising a propagator power exceeded its representation.
    #[error("raised propagator power at position {0} does not fit in u32")]
    PowerOverflow(usize),
    /// A propagator offset must be external to the integrated loop.
    #[error("propagator {0} uses the integrated momentum as its offset")]
    IntegratedOffset(usize),
    /// Precontracted loop scalars must be given as explicit indexed factors.
    #[error(
        "dimension shift requires loop-independent scalar coefficients; use indexed loop factors"
    )]
    IntegratedCoefficient,
    /// A loop factor did not carry a Lorentz index.
    #[error(transparent)]
    Input(#[from] TensorReductionError),
    /// The external tensor coefficient could not be contracted.
    #[error(transparent)]
    Tensor(#[from] TensorError),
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

    /// Reduces a one-loop numerator without an external Gram inverse. The supplied
    /// denominators are `(q - r_i)^2 - m_i^2 + i0` (`None` means `r_i=0`), with
    /// the conventional Minkowski measure `d^D q / (i π^(D/2))` at each dimension.
    /// The integrals in the result keep the same routing and masses.
    ///
    /// In the Schwinger Gaussian, each mean slot `r_i` raises propagator `i`
    /// with factor `-ν_i`; each paired slot contributes `-g/2`. Both contribute
    /// one inverse total Schwinger parameter, shifting the dimension by two.
    /// All index contractions in the tensor coefficient use the original `d`.
    /// The method ignores the projection basis, so is valid on singular Gram loci.
    ///
    /// # Errors
    /// Requires one selected loop, positive powers, and explicitly indexed loop
    /// numerators with loop-independent scalar coefficients.
    pub fn reduce_dimension_shifted(
        &self,
        expression: &TensorExpr,
        propagator_shifts: &[Option<Momentum>],
        powers: &[u32],
    ) -> Result<Vec<DimensionShiftTerm>, DimensionShiftError> {
        if self.integrated.len() != 1 {
            return Err(DimensionShiftError::LoopCount(self.integrated.len()));
        }
        let loop_momentum = self.integrated.first().expect("one selected momentum");
        if powers.is_empty() || propagator_shifts.len() != powers.len() {
            return Err(DimensionShiftError::PropagatorCount);
        }
        for (i, (shift, &power)) in propagator_shifts.iter().zip(powers).enumerate() {
            if power == 0 {
                return Err(DimensionShiftError::ZeroPower(i));
            }
            if shift.as_ref() == Some(loop_momentum) {
                return Err(DimensionShiftError::IntegratedOffset(i));
            }
        }
        let vacuum = propagator_shifts.iter().all(Option::is_none);
        let mut integrals = BTreeMap::<_, Vec<_>>::new();
        for term in expression.terms() {
            if term
                .coefficient()
                .free_symbols_iter()
                .any(|symbol| symbol.name() == loop_momentum.name())
            {
                return Err(DimensionShiftError::IntegratedCoefficient);
            }
            let selected = self.select(term)?;
            let indices: Vec<_> = selected.slots.iter().map(|&(_, index)| index).collect();
            let rank = indices.len();
            if vacuum && rank % 2 == 1 {
                continue;
            }
            let min = if vacuum { rank } else { 0 };
            for pairs_count in (min / 2)..=(rank / 2) {
                let dimension_shift = 2 * (rank - pairs_count);
                let covariance =
                    Expr::pow(Expr::rational(-1, 2).expect("valid rational"), pairs_count)
                        .expect("nonnegative power of a constant");
                let coefficient = Expr::mul([term.coefficient().clone(), covariance]);
                let pairings = pairings(2 * pairs_count);
                visit_subsets(rank, 2 * pairs_count, |subset| {
                    let singles: Vec<_> = indices
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &index)| {
                            subset.binary_search(&i).is_err().then_some(index)
                        })
                        .collect();
                    for pairing in &pairings {
                        let mut factors = selected.spectators.clone();
                        factors.extend(
                            pairs(pairing).map(|(i, j)| {
                                metric_factor(indices[subset[i]], indices[subset[j]])
                            }),
                        );
                        assign_shifts(
                            &singles,
                            propagator_shifts,
                            &mut powers.to_vec(),
                            &mut factors,
                            &coefficient,
                            &mut |powers, factors, coefficient| {
                                integrals
                                    .entry((dimension_shift, powers.to_vec()))
                                    .or_default()
                                    .push(TensorExpr::from_term(TensorTerm::new(
                                        coefficient.clone(),
                                        factors.to_vec(),
                                    )));
                            },
                        )?;
                    }
                    Ok::<(), DimensionShiftError>(())
                })?;
            }
        }
        let mut result = Vec::new();
        for ((dimension_shift, propagator_powers), tensors) in integrals {
            let tensor = tensor_sum(&tensors).contract(&self.dimensions())?;
            if !tensor.is_zero() {
                result.push(DimensionShiftTerm {
                    tensor,
                    dimension_shift,
                    propagator_powers,
                });
            }
        }
        Ok(result)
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

fn assign_shifts(
    indices: &[&Index],
    shifts: &[Option<Momentum>],
    powers: &mut [u32],
    factors: &mut Vec<TensorFactor>,
    coefficient: &Expr,
    emit: &mut impl FnMut(&[u32], &[TensorFactor], &Expr),
) -> Result<(), DimensionShiftError> {
    let Some((&index, rest)) = indices.split_first() else {
        emit(powers, factors, coefficient);
        return Ok(());
    };
    for (i, shift) in shifts.iter().enumerate() {
        let Some(momentum) = shift else { continue };
        let power = powers[i];
        powers[i] = power
            .checked_add(1)
            .ok_or(DimensionShiftError::PowerOverflow(i))?;
        factors.push(TensorFactor::Momentum {
            momentum: momentum.clone(),
            index: index.clone(),
        });
        let coefficient = Expr::mul([coefficient.clone(), Expr::integer(-i64::from(power))]);
        assign_shifts(rest, shifts, powers, factors, &coefficient, emit)?;
        factors.pop();
        powers[i] = power;
    }
    Ok(())
}
