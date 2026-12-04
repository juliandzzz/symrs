//! Symbolic covariant derivatives in a metric-compatible connection.
//!
//! Derivatives are written outermost first; a raised derivative is raised by
//! the connection's metric. Odd derivations support the graded Leibniz rule;
//! the Ricci and metric-volume divergence identities apply to even manifold directions.

mod commutator;
mod parts;

use std::collections::BTreeSet;
use std::sync::Arc;

use num_rational::BigRational;

use super::budget::Budget;
use super::model::{Label, TensorTerms, add_term};
use super::{
    Grading, Index, Sign, TensorError, TensorFactor, TensorHead, TensorLimits, TensorMetric,
    TensorProduct, TensorSum, Variance,
};

/// An indexed derivation with explicit parity, even by default.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CovariantDerivative {
    index: Index,
    grading: Grading,
}

/// A tensor factor with an ordered (outermost-first) covariant derivative prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CovariantFactor(TensorFactor);

/// An ordered product of possibly differentiated factors with Einstein contractions.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CovariantTerm(TensorProduct);

/// An exact rational combination of covariant terms with a common free signature.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CovariantExpr(TensorSum);

/// A metric-compatible connection and its curvature and optional torsion symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CovariantConnection {
    metric: TensorMetric,
    curvature: TensorHead,
    torsion: Option<TensorHead>,
    limits: TensorLimits,
}

impl CovariantDerivative {
    /// An even covariant derivative in the given (possibly raised) direction.
    pub fn new(index: Index) -> Self {
        Self {
            index,
            grading: Grading::Bosonic,
        }
    }

    /// Sets the parity used in the Leibniz rule and the grading of derived factors.
    #[must_use]
    pub fn with_grading(mut self, grading: Grading) -> Self {
        self.grading = grading;
        self
    }

    /// Index occurrence of this derivative.
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Parity of this derivative.
    pub fn grading(&self) -> Grading {
        self.grading
    }
}

impl CovariantFactor {
    /// Applies a derivative prefix to a tensor occurrence, outermost first.
    pub fn new(base: TensorFactor, derivatives: Vec<CovariantDerivative>) -> Self {
        Self(
            base.with_derivative_slots(
                derivatives
                    .into_iter()
                    .map(|d| (d.index, d.grading))
                    .collect(),
            ),
        )
    }

    /// Returns the base tensor occurrence without derivative slots.
    pub fn tensor(&self) -> TensorFactor {
        self.0.undifferentiated()
    }

    /// Returns the derivatives in outermost-first order.
    pub fn derivatives(&self) -> impl ExactSizeIterator<Item = CovariantDerivative> + '_ {
        derivatives(&self.0)
    }

    /// The combined parity of the tensor and its derivative prefix.
    pub fn grading(&self) -> Grading {
        self.0.head().grading()
    }
}

impl From<TensorFactor> for CovariantFactor {
    fn from(base: TensorFactor) -> Self {
        Self(base)
    }
}

impl CovariantTerm {
    /// Builds a product. Derivative indices participate in the same contractions as tensor slots.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidContraction`] for an invalid Einstein binding.
    pub fn new(factors: Vec<CovariantFactor>) -> Result<Self, TensorError> {
        Ok(Self(TensorProduct::new(
            factors.into_iter().map(|factor| factor.0).collect(),
        )?))
    }

    /// Returns the factors in their current product order.
    pub fn factors(&self) -> impl ExactSizeIterator<Item = CovariantFactor> + '_ {
        self.0.factors().iter().cloned().map(CovariantFactor)
    }

    /// The free tensor and derivative indices, in name order.
    pub fn free_indices(&self) -> Vec<Index> {
        self.0.free_indices()
    }
}

impl From<TensorProduct> for CovariantTerm {
    fn from(product: TensorProduct) -> Self {
        Self(product)
    }
}

impl CovariantExpr {
    /// Builds an exact linear combination of covariant terms.
    ///
    /// # Errors
    /// Returns an error if summands have different free signatures or an invalid denominator.
    pub fn new(
        terms: impl IntoIterator<Item = (BigRational, CovariantTerm)>,
    ) -> Result<Self, TensorError> {
        Ok(Self(TensorSum::new(
            terms
                .into_iter()
                .map(|(coefficient, term)| (coefficient, term.0)),
        )?))
    }

    /// The free index signature, also retained on zero tensors.
    pub fn free_indices(&self) -> &[Index] {
        self.0.free_indices()
    }

    /// Returns exact coefficients and their products.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&BigRational, CovariantTerm)> + '_ {
        self.0
            .terms()
            .map(|(coefficient, product)| (coefficient, CovariantTerm(product.clone())))
    }

    /// Whether there are no nonzero terms in this representation.
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Applies the graded Leibniz rule without commuting derivative slots.
    ///
    /// Existing dummy bindings are scoped to their products; the new index may
    /// contract a matching free index of opposite variance.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidContraction`] if the direction is anonymous or
    /// its name already occurs free with the same variance.
    pub fn differentiate(&self, derivative: CovariantDerivative) -> Result<Self, TensorError> {
        let zero = self.0.indexed_zero(&[&derivative.index])?;
        let mut terms = TensorTerms::new();
        for (coefficient, product) in self.0.terms() {
            let factors = product.freshened_factors(&mut 0);
            for (sign, factors) in differentiate_product(&factors, &derivative) {
                add_term(
                    &mut terms,
                    TensorProduct::from_valid_factors(factors),
                    sign.apply(coefficient.clone()),
                );
            }
        }
        Ok(Self(zero.normal_form(terms)))
    }

    /// Applies tensor slot identities and Koszul signs without commuting derivative slots.
    /// Differentiated Levi-Civita curvature also obeys differential Bianchi.
    ///
    /// # Errors
    /// Returns [`TensorError::LimitExceeded`] when tensor reduction exhausts its default budget.
    pub fn canonicalize(&self) -> Result<Self, TensorError> {
        Ok(Self(self.0.canonicalize()?))
    }
}

impl From<TensorSum> for CovariantExpr {
    fn from(sum: TensorSum) -> Self {
        Self(sum)
    }
}

impl CovariantConnection {
    /// Declares a Levi-Civita connection, with pair exchange and both Bianchi identities.
    pub fn torsion_free(metric: TensorMetric, curvature: impl Into<Arc<str>>) -> Self {
        Self {
            metric,
            curvature: TensorHead::levi_civita_curvature(curvature.into()),
            torsion: None,
            limits: TensorLimits::default(),
        }
    }

    /// Declares a metric-compatible connection with torsion `T^e_ab`.
    ///
    /// Lowered curvature is skew in each pair, but does not have pair exchange or
    /// the torsion-free algebraic Bianchi identity.
    pub fn torsionful(
        metric: TensorMetric,
        curvature: impl Into<Arc<str>>,
        torsion: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            metric,
            curvature: TensorHead::curvature_with_torsion(curvature.into()),
            torsion: Some(TensorHead::torsion(torsion.into())),
            limits: TensorLimits::default(),
        }
    }

    /// Sets limits for commutator, derivative straightening, and IBP operations.
    #[must_use]
    pub fn with_limits(mut self, limits: TensorLimits) -> Self {
        self.limits = limits;
        self
    }

    /// The metric used for raising derivative and curvature slots.
    pub fn metric(&self) -> &TensorMetric {
        &self.metric
    }

    /// The all-lowered curvature head `R_{cdab}` for this connection.
    pub fn curvature(&self) -> &TensorHead {
        &self.curvature
    }

    /// The torsion head `T^e_ab`, if the connection has torsion.
    pub fn torsion(&self) -> Option<&TensorHead> {
        self.torsion.as_ref()
    }

    fn lower_axis(
        &self,
        axis: &Index,
        fresh: &mut FreshLabels,
        metrics: &mut Vec<TensorFactor>,
    ) -> Label {
        match axis.variance() {
            Variance::Covariant => axis.label().clone(),
            Variance::Contravariant => {
                let lowered = fresh.next();
                metrics.push(self.metric.with_labels(
                    Variance::Contravariant,
                    [axis.label().clone(), lowered.clone()],
                ));
                lowered
            }
        }
    }
}

struct FreshLabels {
    used: BTreeSet<usize>,
    next: usize,
}

impl FreshLabels {
    fn for_product(product: &TensorProduct) -> Self {
        let used = product
            .indices()
            .filter_map(|index| match index.label() {
                Label::Dummy(id) => Some(*id),
                Label::Named(_) => None,
            })
            .collect();
        Self { used, next: 0 }
    }

    fn next(&mut self) -> Label {
        while self.used.contains(&self.next) {
            self.next += 1;
        }
        let label = Label::Dummy(self.next);
        self.next += 1;
        label
    }
}

fn derivatives(factor: &TensorFactor) -> impl ExactSizeIterator<Item = CovariantDerivative> + '_ {
    factor
        .derivative_slots()
        .map(|(index, grading)| CovariantDerivative {
            index: index.clone(),
            grading,
        })
}

fn parallel(factor: &TensorFactor) -> bool {
    let (base, _) = factor.head().derivative_data();
    base.is_metric() || base.is_identity()
}

fn prepend(factor: &TensorFactor, derivative: &CovariantDerivative) -> TensorFactor {
    factor.undifferentiated().with_derivative_slots(
        std::iter::once((derivative.index.clone(), derivative.grading))
            .chain(
                factor
                    .derivative_slots()
                    .map(|(index, grading)| (index.clone(), grading)),
            )
            .collect(),
    )
}

fn differentiate_product<'a>(
    factors: &'a [TensorFactor],
    derivative: &'a CovariantDerivative,
) -> impl Iterator<Item = (Sign, Vec<TensorFactor>)> + 'a {
    let mut sign = Sign::Positive;
    factors
        .iter()
        .enumerate()
        .filter_map(move |(position, factor)| {
            let coefficient = sign;
            sign = sign.times(derivative.grading.exchange_sign(factor.head().grading()));
            if parallel(factor) {
                return None;
            }
            let mut next = factors.to_vec();
            next[position] = prepend(factor, derivative);
            Some((coefficient, next))
        })
}

#[cfg(test)]
mod tests;
