//! Symbolic covariant derivatives in a metric-compatible connection.
//!
//! Derivatives are written outermost first; a raised derivative is raised by
//! the connection's metric. Odd derivations support the graded Leibniz rule;
//! the Ricci and metric-volume divergence identities apply to even manifold directions.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::One;

use super::budget::Budget;
use super::model::{Label, TensorTerms, add_term};
use super::straightening::{self, Relation};
use super::{
    Grading, Index, Sign, TensorCoefficient, TensorError, TensorFactor, TensorHead, TensorLimits,
    TensorMetric, TensorProduct, TensorSum, Variance,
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

/// An exact combination of covariant terms with constant coefficients and a common free signature.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CovariantExpr<C = BigRational>(TensorSum<C>);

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

impl<C: TensorCoefficient> CovariantExpr<C> {
    /// Builds an exact linear combination of covariant terms.
    ///
    /// # Errors
    /// Returns an error if summands have different free signatures or an invalid denominator.
    pub fn new(terms: impl IntoIterator<Item = (C, CovariantTerm)>) -> Result<Self, TensorError> {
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
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&C, CovariantTerm)> + '_ {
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
                    coefficient.scaled(&sign.apply(BigRational::one())),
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

    /// Applies tensor slot identities and Schouten relations in a fixed dimension.
    pub fn canonicalize_in_dimension(&self, dimension: NonZeroUsize) -> Result<Self, TensorError> {
        Ok(Self(self.0.reduce_in_dimension(
            Some(dimension),
            TensorLimits::default(),
        )?))
    }
}

impl<C> From<TensorSum<C>> for CovariantExpr<C> {
    fn from(sum: TensorSum<C>) -> Self {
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

    /// Expands `[∇_a, ∇_b]` on a tensor expression in curvature and torsion.
    ///
    /// The commutator acts positively on upper slots and negatively on lower slots,
    /// including slots of any inner derivatives. The torsion term is `-T^e_ab ∇_e`.
    /// Derivatives in raised directions use this connection's inverse metric.
    ///
    /// # Errors
    /// The two direction indices must be named and form valid Einstein bindings
    /// with the expression. Returns [`TensorError::LimitExceeded`] on budget exhaustion.
    pub fn commutator<C: TensorCoefficient>(
        &self,
        a: Index,
        b: Index,
        expr: &CovariantExpr<C>,
    ) -> Result<CovariantExpr<C>, TensorError> {
        let mut budget = Budget::new(self.limits);
        let zero = expr.0.indexed_zero(&[&b, &a])?;
        let mut expanded = TensorTerms::new();
        for (coefficient, product) in expr.0.terms() {
            budget.check_size(
                product.factors().len(),
                product.indices().count().saturating_add(2),
            )?;
            let factors = product.freshened_factors(&mut 0);
            for (position, factor) in factors.iter().enumerate() {
                if parallel(factor) {
                    continue;
                }
                let mut selected = factors.clone();
                selected[position] = factor.undifferentiated().with_derivative_slots(
                    [(a.clone(), Grading::Bosonic), (b.clone(), Grading::Bosonic)]
                        .into_iter()
                        .chain(
                            factor
                                .derivative_slots()
                                .map(|(index, grade)| (index.clone(), grade)),
                        )
                        .collect(),
                );
                let product = TensorProduct::from_valid_factors(selected);
                for (term, scale) in self.ricci_terms(&product, position, 0, &mut budget)? {
                    add_term(&mut expanded, term, coefficient.scaled(&scale));
                }
            }
        }
        let raw = zero.normal_form(expanded);
        let terms = straightening::reduce(raw.terms(), None, &mut budget)?;
        Ok(CovariantExpr(raw.normal_form(terms)))
    }

    /// Canonicalizes ordered derivatives by adjacent even Ricci commutations.
    ///
    /// Raised even derivatives are expanded with this connection's inverse metric.
    /// If there is torsion, differential Bianchi includes the cyclic torsion–curvature term.
    ///
    /// For free covariant axes this orders derivative indices lexicographically.
    /// With contractions, it additionally quotients by dummy relabeling and slot
    /// symmetries; the result can include lower-order curvature and torsion products.
    /// Odd derivative directions are not commuted.
    ///
    /// # Errors
    /// Returns [`TensorError::LimitExceeded`] without a partial result on budget exhaustion.
    pub fn sort_derivatives<C: TensorCoefficient>(
        &self,
        expr: &CovariantExpr<C>,
    ) -> Result<CovariantExpr<C>, TensorError> {
        let mut budget = Budget::new(self.limits);
        let lowered = self.lower_raised_derivatives(&expr.0, &mut budget)?;
        let terms = straightening::reduce_with_relations(
            lowered.terms(),
            None,
            &mut budget,
            |product, budget| self.derivative_relations(product, budget),
        )?;
        Ok(CovariantExpr(lowered.normal_form(terms)))
    }

    fn lower_raised_derivatives<C: TensorCoefficient>(
        &self,
        sum: &TensorSum<C>,
        budget: &mut Budget,
    ) -> Result<TensorSum<C>, TensorError> {
        let mut lowered = TensorTerms::new();
        for (coefficient, product) in sum.terms() {
            budget.check_size(product.factors().len(), product.indices().count())?;
            let mut fresh = FreshLabels::for_product(product);
            let mut metrics = Vec::new();
            let mut factors = product.factors().to_vec();
            for factor in &mut factors {
                if !factor.derivative_slots().any(|(index, grade)| {
                    grade == Grading::Bosonic && index.variance() == Variance::Contravariant
                }) {
                    continue;
                }
                let slots = factor
                    .derivative_slots()
                    .map(|(index, grade)| {
                        let index = if grade == Grading::Bosonic {
                            Index::with_label(
                                self.lower_axis(index, &mut fresh, &mut metrics),
                                Variance::Covariant,
                            )
                        } else {
                            index.clone()
                        };
                        (index, grade)
                    })
                    .collect();
                *factor = factor.undifferentiated().with_derivative_slots(slots);
            }
            budget.relation_steps(metrics.len())?;
            factors.extend(metrics);
            add_term(
                &mut lowered,
                TensorProduct::from_valid_factors(factors),
                coefficient.clone(),
            );
        }
        Ok(sum.normal_form(lowered))
    }

    pub(super) fn derivative_relations(
        &self,
        product: &TensorProduct,
        budget: &mut Budget,
    ) -> Result<Vec<Relation>, TensorError> {
        let mut relations = Vec::new();
        for (position, factor) in product.factors().iter().enumerate() {
            if let Some(torsion) = &self.torsion
                && let Some(relation) = self.torsion_bianchi(product, position, torsion, budget)?
            {
                relations.push(relation);
            }
            let slots: Vec<_> = factor
                .derivative_slots()
                .map(|(index, grade)| (index.clone(), grade))
                .collect();
            for (offset, pair) in slots.windows(2).enumerate() {
                if pair.iter().any(|(_, grade)| *grade == Grading::Fermionic) {
                    continue;
                }
                let mut swapped = slots.clone();
                swapped.swap(offset, offset + 1);
                let mut factors = product.factors().to_vec();
                factors[position] = factor.undifferentiated().with_derivative_slots(swapped);
                let mut relation = vec![
                    (product.clone(), BigRational::one()),
                    (
                        TensorProduct::from_valid_factors(factors),
                        -BigRational::one(),
                    ),
                ];
                relation.extend(
                    self.ricci_terms(product, position, offset, budget)?
                        .into_iter()
                        .map(|(term, scale)| (term, -scale)),
                );
                relations.push(relation);
            }
        }
        Ok(relations)
    }

    fn torsion_bianchi(
        &self,
        product: &TensorProduct,
        selected: usize,
        torsion: &TensorHead,
        budget: &mut Budget,
    ) -> Result<Option<Relation>, TensorError> {
        let factor = &product.factors()[selected];
        if factor.head().derivative_data().0 != self.curvature() {
            return Ok(None);
        }
        let slots: Vec<_> = derivatives(factor).collect();
        let Some((inner, prefix)) = slots.split_last() else {
            return Ok(None);
        };
        if inner.grading != Grading::Bosonic || inner.index.variance() != Variance::Covariant {
            return Ok(None);
        }
        let base = factor.undifferentiated();
        let [d, e, b, c] = base.indices() else {
            unreachable!("curvature has rank four")
        };
        let a = inner.index.label();
        let [d, e, b, c] = [d, e, b, c].map(Index::label);
        let p = FreshLabels::for_product(product).next();
        let mut cyclic = Vec::new();
        let mut corrections = Vec::new();
        for [a, b, c] in [[a, b, c], [b, c, a], [c, a, b]] {
            let curvature = |b: &Label| {
                TensorFactor::with_labels(
                    self.curvature.clone(),
                    [d.clone(), e.clone(), b.clone(), c.clone()],
                )
            };
            let slots = prefix
                .iter()
                .map(|d| (d.index.clone(), d.grading))
                .chain([(
                    Index::with_label(a.clone(), Variance::Covariant),
                    Grading::Bosonic,
                )])
                .collect();
            let derivative = curvature(b).with_derivative_slots(slots);
            cyclic.push((
                replace_factor(product, selected, [derivative]),
                BigRational::one(),
            ));
            corrections.push((
                Sign::Positive,
                vec![
                    TensorFactor::with_labels(torsion.clone(), [p.clone(), a.clone(), b.clone()]),
                    curvature(&p),
                ],
            ));
        }
        // The outer derivatives differentiate the whole torsion–curvature product.
        for (sign, fragment) in apply_prefix(corrections, prefix, budget)? {
            cyclic.push((
                replace_factor(product, selected, fragment),
                sign.apply(BigRational::one()),
            ));
        }
        Ok(Some(cyclic))
    }

    fn ricci_terms(
        &self,
        product: &TensorProduct,
        selected: usize,
        offset: usize,
        budget: &mut Budget,
    ) -> Result<Relation, TensorError> {
        let factor = &product.factors()[selected];
        let slots: Vec<_> = derivatives(factor).collect();
        let suffix: Vec<_> = slots[offset + 2..]
            .iter()
            .map(|d| (d.index.clone(), d.grading))
            .collect();
        let operand = factor.undifferentiated().with_derivative_slots(suffix);
        let mut fresh = FreshLabels::for_product(product);
        let mut metrics = Vec::new();
        let [a, b] = [offset, offset + 1]
            .map(|i| self.lower_axis(&slots[i].index, &mut fresh, &mut metrics));
        let mut fragments = Vec::new();
        for (slot, axis) in operand.indices().iter().enumerate() {
            budget.relation_steps(1)?;
            let original = axis.label().clone();
            let replacement = fresh.next();
            let raised = fresh.next();
            let (second, raised_name, sign) = match axis.variance() {
                Variance::Contravariant => (replacement.clone(), original, Sign::Positive),
                Variance::Covariant => (original, replacement.clone(), Sign::Negative),
            };
            let mut fragment = vec![
                operand.with_slot_label(slot, replacement),
                TensorFactor::with_labels(
                    self.curvature.clone(),
                    [raised.clone(), second, a.clone(), b.clone()],
                ),
                self.metric
                    .with_labels(Variance::Contravariant, [raised_name, raised]),
            ];
            fragment.extend(metrics.iter().cloned());
            fragments.push((sign, fragment));
        }
        if let Some(torsion) = &self.torsion {
            budget.relation_steps(1)?;
            let e = fresh.next();
            let derivative =
                CovariantDerivative::new(Index::with_label(e.clone(), Variance::Covariant));
            let mut fragment = vec![
                prepend(&operand, &derivative),
                TensorFactor::with_labels(torsion.clone(), [e, a, b]),
            ];
            fragment.extend(metrics);
            fragments.push((Sign::Negative, fragment));
        }
        let mut expanded = Vec::new();
        for (sign, fragment) in apply_prefix(fragments, &slots[..offset], budget)? {
            expanded.push((
                replace_factor(product, selected, fragment),
                sign.apply(BigRational::one()),
            ));
        }
        Ok(expanded)
    }

    /// Integrates the outer derivative off one selected factor of a scalar expression.
    ///
    /// `term` and `factor` are zero-based positions in the expression's current order.
    /// The other summands are unchanged modulo tensor slot identities. A discarded
    /// total divergence contributes zero in the torsion-free case. In the convention
    /// `[∇_a, ∇_b] = R_{ab} - T^c_ab ∇_c`, the metric-volume identity is
    /// `∫ ∇_a J^a = ∫ T^b_ba J^a` modulo boundary terms.
    ///
    /// # Errors
    /// Requires a scalar integrand and an existing even outer derivative on the
    /// selected factor. Returns [`TensorError::LimitExceeded`] on budget exhaustion.
    pub fn integrate_by_parts<C: TensorCoefficient>(
        &self,
        expr: &CovariantExpr<C>,
        term: usize,
        factor: usize,
    ) -> Result<CovariantExpr<C>, TensorError> {
        require_scalar(expr)?;
        let mut budget = Budget::new(self.limits);
        let (coefficient, product) = expr
            .0
            .terms()
            .nth(term)
            .ok_or(TensorError::MissingDerivative { term, factor })?;
        let source = product
            .factors()
            .get(factor)
            .ok_or(TensorError::MissingDerivative { term, factor })?;
        let derivative = derivatives(source)
            .next()
            .ok_or(TensorError::MissingDerivative { term, factor })?;
        if derivative.grading == Grading::Fermionic {
            return Err(TensorError::OddManifoldDerivative);
        }

        budget.check_size(product.factors().len(), product.indices().count())?;
        let replacements = self.parts_terms(product, factor, &derivative, &mut budget)?;
        let mut terms = TensorTerms::new();
        for (i, (coefficient, product)) in expr.0.terms().enumerate() {
            if i != term {
                add_term(&mut terms, product.clone(), coefficient.clone());
            }
        }
        for (product, scale) in replacements {
            add_term(&mut terms, product, coefficient.scaled(&scale));
        }
        let raw = expr.0.normal_form(terms);
        let normalized = straightening::reduce(raw.terms(), None, &mut budget)?;
        Ok(CovariantExpr(raw.normal_form(normalized)))
    }

    /// Reduces a scalar expression modulo IBP, even derivative commutators, and tensor identities.
    ///
    /// The bounded relation closure prefers lower derivative order, then lower
    /// maximum derivative order of any factor, then ordinary structural tensor order.
    /// Odd outer derivatives are not integrated by parts.
    ///
    /// # Errors
    /// Returns [`TensorError::NonScalarIntegrand`] if any index is free, or
    /// [`TensorError::LimitExceeded`] if the relation closure exhausts its budget.
    pub fn normalize_ibp<C: TensorCoefficient>(
        &self,
        expr: &CovariantExpr<C>,
    ) -> Result<CovariantExpr<C>, TensorError> {
        require_scalar(expr)?;
        let mut budget = Budget::new(self.limits);
        let terms = straightening::reduce_with_relations(
            expr.0.terms(),
            None,
            &mut budget,
            |product, budget| {
                let mut rows = self.derivative_relations(product, budget)?;
                for (position, factor) in product.factors().iter().enumerate() {
                    if let Some(outer) = derivatives(factor).next()
                        && outer.grading == Grading::Bosonic
                    {
                        let mut row = vec![(product.clone(), BigRational::one())];
                        row.extend(
                            self.parts_terms(product, position, &outer, budget)?
                                .into_iter()
                                .map(|(product, coefficient)| (product, -coefficient)),
                        );
                        rows.push(row);
                    }
                }
                Ok(rows)
            },
        )?;
        Ok(CovariantExpr(expr.0.normal_form(terms)))
    }

    fn parts_terms(
        &self,
        product: &TensorProduct,
        selected: usize,
        derivative: &CovariantDerivative,
        budget: &mut Budget,
    ) -> Result<Relation, TensorError> {
        let mut current = product.factors().to_vec();
        if parallel(&current[selected]) {
            return Ok(Vec::new());
        }
        current[selected] = current[selected].undifferentiated().with_derivative_slots(
            current[selected]
                .derivative_slots()
                .skip(1)
                .map(|(index, grade)| (index.clone(), grade))
                .collect(),
        );
        let mut replacements = Vec::new();
        for (position, factor) in current.iter().enumerate() {
            if position != selected && !parallel(factor) {
                budget.relation_steps(1)?;
                let mut factors = current.clone();
                factors[position] = prepend(factor, derivative);
                replacements.push((
                    TensorProduct::from_valid_factors(factors),
                    -BigRational::one(),
                ));
            }
        }
        if let Some(torsion) = &self.torsion {
            budget.relation_steps(1)?;
            let mut fresh = FreshLabels::for_product(product);
            let a = self.lower_axis(&derivative.index, &mut fresh, &mut current);
            let b = fresh.next();
            current.push(TensorFactor::with_labels(
                torsion.clone(),
                [b.clone(), b, a],
            ));
            replacements.push((
                TensorProduct::from_valid_factors(current),
                BigRational::one(),
            ));
        }
        Ok(replacements)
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

fn apply_prefix(
    mut terms: Vec<(Sign, Vec<TensorFactor>)>,
    prefix: &[CovariantDerivative],
    budget: &mut Budget,
) -> Result<Vec<(Sign, Vec<TensorFactor>)>, TensorError> {
    for derivative in prefix.iter().rev() {
        let mut expanded = Vec::new();
        for (sign, factors) in terms {
            for (exchange, differentiated) in differentiate_product(&factors, derivative) {
                budget.relation_steps(1)?;
                expanded.push((sign.times(exchange), differentiated));
            }
        }
        terms = expanded;
    }
    Ok(terms)
}

fn require_scalar<C: TensorCoefficient>(expr: &CovariantExpr<C>) -> Result<(), TensorError> {
    if expr.0.is_scalar() {
        Ok(())
    } else {
        Err(TensorError::NonScalarIntegrand)
    }
}

fn replace_factor(
    product: &TensorProduct,
    selected: usize,
    replacement: impl IntoIterator<Item = TensorFactor>,
) -> TensorProduct {
    let mut factors = product.factors().to_vec();
    factors.splice(selected..=selected, replacement);
    TensorProduct::from_valid_factors(factors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SignedPermutation;
    use Variance::{Contravariant as Up, Covariant as Down};

    #[test]
    fn graded_leibniz_moves_past_odd_factors_with_the_koszul_sign() {
        let psi = scalar("psi").with_grading(Grading::Fermionic);
        let chi = scalar("chi").with_grading(Grading::Fermionic);
        let p = tensor(&psi, []);
        let q = tensor(&chi, []);
        let input = expression([(1, vec![p.clone().into(), q.clone().into()])]);
        for (grading, sign) in [(Grading::Bosonic, 1), (Grading::Fermionic, -1)] {
            let d = CovariantDerivative::new(Index::covariant("a")).with_grading(grading);
            let dp = CovariantFactor::new(p.clone(), vec![d.clone()]);
            let dq = CovariantFactor::new(q.clone(), vec![d.clone()]);
            assert_eq!(dp.grading(), Grading::Fermionic.combine(grading));
            let expected = expression([
                (1, vec![dp, q.clone().into()]),
                (sign, vec![p.clone().into(), dq]),
            ]);
            let actual = input.differentiate(d).unwrap();
            assert_eq!(canonical(&actual), canonical(&expected));
        }
    }

    #[test]
    fn differentiation_preserves_free_signatures_without_capturing_bound_names() {
        let connection = levi_civita();
        let metric = connection.metric().covariant("b", "c");
        let result = expression([(1, vec![metric.into()])])
            .differentiate(CovariantDerivative::new(Index::covariant("a")))
            .unwrap();
        assert!(result.is_zero());
        assert_eq!(
            result.free_indices(),
            &[
                Index::covariant("a"),
                Index::covariant("b"),
                Index::covariant("c")
            ]
        );
        let vector = TensorHead::unsymmetric("V", vec![Up]);
        let div = expression([(
            1,
            vec![derived(tensor(&vector, [("a", Up)]), [("a", Down)])],
        )]);
        let differentiated = div
            .differentiate(CovariantDerivative::new(Index::covariant("a")))
            .unwrap();
        assert_eq!(differentiated.free_indices(), &[Index::covariant("a")]);
        assert!(!differentiated.is_zero());
    }

    #[test]
    fn torsionful_ricci_identity_acts_with_opposite_signs_on_mixed_slots() {
        let connection = torsionful();
        let x = TensorHead::unsymmetric("X", vec![Up, Down]);
        let q = tensor(&x, [("c", Up), ("d", Down)]);
        let input = expression([(1, vec![q.clone().into()])]);
        let actual = connection
            .commutator(Index::covariant("a"), Index::covariant("b"), &input)
            .unwrap();
        let r = connection.curvature();
        let t = connection.torsion().unwrap();
        let g = connection.metric();
        let expected = expression([
            (
                1,
                vec![
                    curvature(r, ["i", "j", "a", "b"]),
                    g.contravariant("c", "i").into(),
                    tensor(&x, [("j", Up), ("d", Down)]).into(),
                ],
            ),
            (
                -1,
                vec![
                    curvature(r, ["i", "d", "a", "b"]),
                    g.contravariant("j", "i").into(),
                    tensor(&x, [("c", Up), ("j", Down)]).into(),
                ],
            ),
            (
                -1,
                vec![
                    tensor(t, [("i", Up), ("a", Down), ("b", Down)]).into(),
                    derived(q, [("i", Down)]),
                ],
            ),
        ]);
        assert_eq!(actual, canonical(&expected));
    }

    #[test]
    fn torsionful_ricci_identity_acts_positively_on_both_upper_slots() {
        let connection = torsionful();
        let x = TensorHead::unsymmetric("X", vec![Up, Up]);
        let q = tensor(&x, [("c", Up), ("d", Up)]);
        let actual = connection
            .commutator(
                Index::covariant("a"),
                Index::covariant("b"),
                &expression([(1, vec![q.clone().into()])]),
            )
            .unwrap();
        let r = connection.curvature();
        let g = connection.metric();
        let expected = expression([
            (
                1,
                vec![
                    curvature(r, ["i", "j", "a", "b"]),
                    g.contravariant("c", "i").into(),
                    tensor(&x, [("j", Up), ("d", Up)]).into(),
                ],
            ),
            (
                1,
                vec![
                    curvature(r, ["i", "j", "a", "b"]),
                    g.contravariant("d", "i").into(),
                    tensor(&x, [("c", Up), ("j", Up)]).into(),
                ],
            ),
            (
                -1,
                vec![
                    tensor(
                        connection.torsion().unwrap(),
                        [("i", Up), ("a", Down), ("b", Down)],
                    )
                    .into(),
                    derived(q, [("i", Down)]),
                ],
            ),
        ]);
        assert_eq!(actual, canonical(&expected));
    }

    #[test]
    fn ricci_identity_counts_inner_derivative_slots_and_expands_outer_prefixes() {
        let connection = levi_civita();
        let phi = tensor(&scalar("phi"), []);
        let dphi = expression([(1, vec![derived(phi.clone(), [("c", Down)])])]);
        let correction = connection
            .commutator(Index::covariant("b"), Index::covariant("a"), &dphi)
            .unwrap();
        let explicit = expression([(
            -1,
            vec![
                curvature(connection.curvature(), ["i", "c", "b", "a"]),
                connection.metric().contravariant("e", "i").into(),
                derived(phi.clone(), [("e", Down)]),
            ],
        )]);
        assert_eq!(correction, canonical(&explicit));
        let differentiated = correction
            .differentiate(CovariantDerivative::new(Index::covariant("z")))
            .unwrap();
        let difference = expression([
            (
                1,
                vec![derived(
                    phi.clone(),
                    [("z", Down), ("b", Down), ("a", Down), ("c", Down)],
                )],
            ),
            (
                -1,
                vec![derived(
                    phi,
                    [("z", Down), ("a", Down), ("b", Down), ("c", Down)],
                )],
            ),
        ]);
        let normal = connection.sort_derivatives(&difference).unwrap();
        assert_eq!(
            normal,
            connection.sort_derivatives(&differentiated).unwrap()
        );
        assert_eq!(normal, connection.sort_derivatives(&normal).unwrap());
    }

    #[test]
    fn derivative_sorting_uses_signed_dummy_stabilizers() {
        let phi = tensor(&scalar("phi"), []);
        let f = TensorHead::new(
            "F",
            vec![Up, Up],
            vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
        )
        .unwrap();
        let fab = tensor(&f, [("a", Up), ("b", Up)]);
        let input = expression([(
            1,
            vec![
                fab.clone().into(),
                derived(phi.clone(), [("a", Down), ("b", Down)]),
            ],
        )]);
        assert!(levi_civita().sort_derivatives(&input).unwrap().is_zero());
        let connection = torsionful();
        let expected = CovariantExpr::new([(
            BigRational::new((-1).into(), 2.into()),
            CovariantTerm::new(vec![
                fab.into(),
                tensor(
                    connection.torsion().unwrap(),
                    [("e", Up), ("a", Down), ("b", Down)],
                )
                .into(),
                derived(phi, [("e", Down)]),
            ])
            .unwrap(),
        )])
        .unwrap();
        assert_eq!(
            connection.sort_derivatives(&input).unwrap(),
            canonical(&expected)
        );
    }

    #[test]
    fn bianchi_straightens_differentiated_levi_civita_curvature_only() {
        let cyclic = |connection: &CovariantConnection| {
            let r = connection.curvature();
            expression([
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "a", "b", "c"]).tensor(),
                        [("e", Down)],
                    )],
                ),
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "b", "c", "a"]).tensor(),
                        [("e", Down)],
                    )],
                ),
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "c", "a", "b"]).tensor(),
                        [("e", Down)],
                    )],
                ),
            ])
        };
        assert!(canonical(&cyclic(&levi_civita())).is_zero());
        assert!(!canonical(&cyclic(&torsionful())).is_zero());

        let differential = |r: &TensorHead| {
            expression([
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "e", "b", "c"]).tensor(),
                        [("a", Down)],
                    )],
                ),
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "e", "c", "a"]).tensor(),
                        [("b", Down)],
                    )],
                ),
                (
                    1,
                    vec![derived(
                        curvature(r, ["d", "e", "a", "b"]).tensor(),
                        [("c", Down)],
                    )],
                ),
            ])
        };
        assert!(canonical(&differential(levi_civita().curvature())).is_zero());
        assert!(!canonical(&differential(&TensorHead::riemann("R"))).is_zero());
    }

    #[test]
    fn contracted_bianchi_agrees_for_lowered_and_raised_derivatives() {
        let connection = levi_civita();
        let r = connection.curvature();
        let g = connection.metric();
        let gradient = vec![
            derived(curvature(r, ["a", "b", "c", "d"]).tensor(), [("e", Down)]),
            g.contravariant("a", "c").into(),
            g.contravariant("b", "d").into(),
        ];
        let a_c = CovariantFactor::from(g.contravariant("a", "c"));
        let div = curvature(r, ["a", "b", "c", "e"]).tensor();
        let raised = vec![derived(div.clone(), [("b", Up)]), a_c.clone()];
        let explicit = vec![
            derived(div, [("d", Down)]),
            a_c,
            g.contravariant("b", "d").into(),
        ];
        assert_eq!(
            connection
                .sort_derivatives(&expression([(1, raised.clone())]))
                .unwrap(),
            connection
                .sort_derivatives(&expression([(1, explicit.clone())]))
                .unwrap(),
        );
        for divergence in [raised, explicit] {
            let residual = expression([(2, divergence), (-1, gradient.clone())]);
            assert!(connection.sort_derivatives(&residual).unwrap().is_zero());
        }
    }

    #[test]
    fn differential_bianchi_with_torsion_includes_the_graded_leibniz_prefix() {
        let connection = torsionful();
        let r = connection.curvature();
        let t = connection.torsion().unwrap();
        let mut terms = Vec::new();
        for [a, b, c] in [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]] {
            let r_bc = curvature(r, ["d", "e", b, c]).tensor();
            terms.push((1, vec![derived(r_bc, [(a, Down)])]));
            terms.push((
                1,
                vec![
                    tensor(t, [("p", Up), (a, Down), (b, Down)]).into(),
                    curvature(r, ["d", "e", "p", c]),
                ],
            ));
        }
        let derivative_only = expression([terms[0].clone(), terms[2].clone(), terms[4].clone()]);
        assert!(
            !connection
                .sort_derivatives(&derivative_only)
                .unwrap()
                .is_zero()
        );
        let residual = expression(terms);
        assert!(connection.sort_derivatives(&residual).unwrap().is_zero());
        let derivative = CovariantDerivative::new(Index::covariant("f"));
        let differentiated = residual.differentiate(derivative).unwrap();
        assert!(
            connection
                .sort_derivatives(&differentiated)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn ibp_normalizes_the_scalar_kinetic_identity_and_keeps_nonzero_actions() {
        let connection = levi_civita();
        let phi = tensor(&scalar("phi"), []);
        let g = connection.metric().contravariant("a", "b");
        let laplacian = vec![
            phi.clone().into(),
            derived(phi.clone(), [("a", Down), ("b", Down)]),
            g.clone().into(),
        ];
        let kinetic = vec![
            derived(phi.clone(), [("a", Down)]),
            derived(phi, [("b", Down)]),
            g.into(),
        ];
        let zero = expression([(1, laplacian.clone()), (1, kinetic.clone())]);
        assert!(connection.normalize_ibp(&zero).unwrap().is_zero());
        let reduced = connection
            .normalize_ibp(&expression([(1, kinetic.clone())]))
            .unwrap();
        assert!(!reduced.is_zero());
        assert_eq!(reduced, connection.normalize_ibp(&reduced).unwrap());
        let moved = connection
            .integrate_by_parts(&expression([(1, laplacian)]), 0, 1)
            .unwrap();
        assert_eq!(moved, canonical(&expression([(-1, kinetic)])));
    }

    #[test]
    fn ibp_uses_the_metric_volume_torsion_trace_with_ricci_sign_convention() {
        let connection = torsionful();
        let j = TensorHead::unsymmetric("J", vec![Up]);
        let div = expression([(1, vec![derived(tensor(&j, [("a", Up)]), [("a", Down)])])]);
        let expected = canonical(&expression([(
            -1,
            vec![
                tensor(
                    connection.torsion().unwrap(),
                    [("b", Up), ("a", Down), ("b", Down)],
                )
                .into(),
                tensor(&j, [("a", Up)]).into(),
            ],
        )]));
        assert_eq!(connection.integrate_by_parts(&div, 0, 0).unwrap(), expected);
        assert_eq!(connection.normalize_ibp(&div).unwrap(), expected);
        assert!(levi_civita().normalize_ibp(&div).unwrap().is_zero());
    }

    #[test]
    fn ibp_normalizes_crossed_two_form_derivative_contractions() {
        let connection = levi_civita();
        let f = TensorHead::new(
            "F",
            vec![Down, Down],
            vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
        )
        .unwrap();
        let g = connection.metric();
        // (∇_a F_bc)(∇^b F^ac)
        let crossed = expression([(
            1,
            vec![
                derived(tensor(&f, [("b", Down), ("c", Down)]), [("a", Down)]),
                derived(tensor(&f, [("e", Down), ("f", Down)]), [("d", Down)]),
                g.contravariant("b", "d").into(),
                g.contravariant("a", "e").into(),
                g.contravariant("c", "f").into(),
            ],
        )]);
        let moved = connection.integrate_by_parts(&crossed, 0, 0).unwrap();
        let normal = connection.normalize_ibp(&crossed).unwrap();
        assert!(!normal.is_zero());
        assert_eq!(normal, connection.normalize_ibp(&moved).unwrap());
        assert_eq!(normal, connection.normalize_ibp(&normal).unwrap());

        // Integration by parts and the Ricci identity give div(F)^2 − F[∇,∇]F.
        let divergence_squared = CovariantTerm::new(vec![
            derived(tensor(&f, [("v", Down), ("c", Down)]), [("u", Down)]),
            derived(tensor(&f, [("x", Down), ("f", Down)]), [("w", Down)]),
            g.contravariant("u", "v").into(),
            g.contravariant("w", "x").into(),
            g.contravariant("c", "f").into(),
        ])
        .unwrap();
        let target = expression([(1, vec![tensor(&f, [("e", Down), ("f", Down)]).into()])]);
        let commutator = connection
            .commutator(Index::covariant("a"), Index::covariant("d"), &target)
            .unwrap();
        let mut expected = vec![(BigRational::from_integer(1.into()), divergence_squared)];
        for (coefficient, term) in commutator.terms() {
            let factors = term
                .factors()
                .chain([
                    tensor(&f, [("b", Down), ("c", Down)]).into(),
                    g.contravariant("b", "d").into(),
                    g.contravariant("a", "e").into(),
                    g.contravariant("c", "f").into(),
                ])
                .collect();
            expected.push((-coefficient, CovariantTerm::new(factors).unwrap()));
        }
        let expected = CovariantExpr::new(expected).unwrap();
        assert_eq!(normal, connection.normalize_ibp(&expected).unwrap());
    }

    #[test]
    fn invalid_selections_and_exhausted_budgets_are_reported() {
        let connection = levi_civita();
        let phi = tensor(&scalar("phi"), []);
        let nonscalar = expression([(1, vec![derived(phi.clone(), [("a", Down)])])]);
        assert_eq!(
            connection.normalize_ibp(&nonscalar),
            Err(TensorError::NonScalarIntegrand)
        );
        let scalar = expression([(1, vec![phi.clone().into()])]);
        assert_eq!(
            connection.integrate_by_parts(&scalar, 0, 0),
            Err(TensorError::MissingDerivative { term: 0, factor: 0 })
        );
        let odd = CovariantDerivative::new(Index::covariant("a")).with_grading(Grading::Fermionic);
        let j = tensor(&TensorHead::unsymmetric("J", vec![Up]), [("a", Up)]);
        let odd_div = expression([(1, vec![CovariantFactor::new(j, vec![odd])])]);
        assert_eq!(
            connection.integrate_by_parts(&odd_div, 0, 0),
            Err(TensorError::OddManifoldDerivative)
        );
        let hessian = expression([(1, vec![derived(phi, [("b", Down), ("a", Down)])])]);
        let limited = connection.with_limits(TensorLimits::new(32, 500, 0));
        assert!(matches!(
            limited.sort_derivatives(&hessian),
            Err(TensorError::LimitExceeded { .. })
        ));
    }

    fn canonical(expr: &CovariantExpr) -> CovariantExpr {
        expr.canonicalize().unwrap()
    }

    fn levi_civita() -> CovariantConnection {
        CovariantConnection::torsion_free(TensorMetric::new("g"), "R")
    }

    fn torsionful() -> CovariantConnection {
        CovariantConnection::torsionful(TensorMetric::new("g"), "R", "T")
    }

    fn scalar(name: &str) -> TensorHead {
        TensorHead::unsymmetric(name, Vec::new())
    }

    fn curvature(head: &TensorHead, axes: [&str; 4]) -> CovariantFactor {
        tensor(head, axes.map(|axis| (axis, Down))).into()
    }

    fn tensor<const N: usize>(head: &TensorHead, axes: [(&str, Variance); N]) -> TensorFactor {
        TensorFactor::new(
            head.clone(),
            axes.into_iter()
                .map(|(name, variance)| Index::new(name, variance))
                .collect(),
        )
        .unwrap()
    }

    fn derived<const N: usize>(
        tensor: TensorFactor,
        prefix: [(&str, Variance); N],
    ) -> CovariantFactor {
        CovariantFactor::new(
            tensor,
            prefix
                .into_iter()
                .map(|(name, variance)| CovariantDerivative::new(Index::new(name, variance)))
                .collect(),
        )
    }

    fn expression(terms: impl IntoIterator<Item = (i64, Vec<CovariantFactor>)>) -> CovariantExpr {
        CovariantExpr::new(terms.into_iter().map(|(n, factors)| {
            (
                BigRational::from_integer(n.into()),
                CovariantTerm::new(factors).unwrap(),
            )
        }))
        .unwrap()
    }
}
