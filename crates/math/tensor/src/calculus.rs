//! Symbolic covariant derivatives in a metric-compatible connection.
//!
//! Derivatives are written outermost first; a raised derivative is raised by
//! the connection's metric. Odd derivations support the graded Leibniz rule;
//! the Ricci and metric-volume divergence identities apply to even manifold directions.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::One;

use super::budget::Budget;
use super::butler_portugal::ProductCanonicalization;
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

    /// Domain restrictions inherited from the scalar coefficients, including on zero.
    pub fn domain_conditions(&self) -> &[symrs::DomainCondition] {
        self.0.domain_conditions()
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
    /// Metrics, identities and fully alternating even volume tensors named
    /// `eps`, `epsilon`, `ε` or `ϵ` are parallel.
    ///
    /// Existing dummy bindings are scoped to their products; the new index may
    /// contract a matching free index of opposite variance.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidContraction`] if the direction is anonymous or
    /// its name already occurs free with the same variance.
    pub fn differentiate(&self, derivative: CovariantDerivative) -> Result<Self, TensorError> {
        symrs::check_cancelled()?;
        let zero = self.0.indexed_zero(&[&derivative.index])?;
        let mut terms = TensorTerms::new();
        for (coefficient, product) in self.0.terms() {
            symrs::check_cancelled()?;
            let factors = product.freshened_factors(&mut 0);
            differentiate_product(&factors, &derivative, |sign, factors| {
                add_term(
                    &mut terms,
                    TensorProduct::from_valid_factors(factors),
                    coefficient.scaled(&sign.apply(BigRational::one())),
                );
                Ok(())
            })?;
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

    /// Applies slot identities including differential Bianchi, preserving input
    /// support. As in [`Self::canonicalize`], no derivatives are commuted.
    pub fn meld(&self, canonicalizer: &crate::TensorCanonicalizer) -> Result<Self, TensorError> {
        Ok(Self(canonicalizer.meld(&self.0)?))
    }

    /// Applies tensor slot identities and Schouten relations in a fixed dimension.
    /// Scalar curvature jets prefer explicit Ricci traces; no field equation is imposed.
    pub fn canonicalize_in_dimension(&self, dimension: NonZeroUsize) -> Result<Self, TensorError> {
        Ok(Self(self.0.reduce_in_dimension(
            Some(dimension),
            TensorLimits::default(),
        )?))
    }

    /// Shares a fixed-dimensional slot and Schouten quotient across expressions.
    pub fn canonicalize_batch_in_dimension(
        expressions: &[Self],
        dimension: NonZeroUsize,
    ) -> Result<Vec<Self>, TensorError> {
        let reducer = crate::TensorCanonicalizer::new(Some(dimension), TensorLimits::unbounded());
        Ok(reducer
            .reduce_batch(expressions.iter().map(|e| &e.0))?
            .into_iter()
            .map(Self)
            .collect())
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
        symrs::check_cancelled()?;
        let mut budget = Budget::new(self.limits);
        let zero = expr.0.indexed_zero(&[&b, &a])?;
        let mut expanded = TensorTerms::new();
        for (coefficient, product) in expr.0.terms() {
            budget.check_size(
                product.factors().len(),
                product
                    .indices()
                    .count()
                    .checked_add(2)
                    .ok_or(TensorError::SizeOverflow)?,
            )?;
            let mut factors = product.freshened_factors(&mut 0);
            for factor in &mut factors {
                factor.bind_curvature(&self.curvature);
            }
            for (position, factor) in factors.iter().enumerate() {
                symrs::check_cancelled()?;
                if factor.head().is_parallel()? {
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
    /// A matching named [`TensorHead::riemann`] is treated as this connection's
    /// curvature only when torsion is absent. Raised even derivatives are
    /// expanded with this connection's inverse metric.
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
        symrs::check_cancelled()?;
        let mut budget = Budget::new(self.limits);
        let lowered = self.lower_raised_derivatives(&expr.0, &mut budget)?;
        let lowered = self.contract_skew_derivatives(lowered, &mut budget)?;
        let terms = straightening::eliminate(
            lowered.terms(),
            None,
            &mut budget,
            straightening::ColumnOrder::Canonical,
            |product, budget, _| self.derivative_relations(product, budget),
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
                factor.bind_curvature(&self.curvature);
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

    // If interchanging two even derivatives negates the contraction,
    // twice the contraction is a telescoping sum of Ricci commutators.
    // This lowers the jet order even when the skew pair is not adjacent.
    fn contract_skew_derivatives<C: TensorCoefficient>(
        &self,
        sum: TensorSum<C>,
        budget: &mut Budget,
    ) -> Result<TensorSum<C>, TensorError> {
        if !sum.terms().any(|(_, product)| {
            product
                .factors()
                .iter()
                .any(|f| f.derivative_slots().len() >= 2)
        }) {
            return Ok(sum);
        }
        let mut canonicalization = ProductCanonicalization::default();
        let mut reduced = TensorTerms::new();
        let mut pending = TensorTerms::new();
        for (coefficient, product) in sum.terms() {
            symrs::check_cancelled()?;
            add_term(&mut pending, product.clone(), coefficient.clone());
        }
        while !pending.is_empty() {
            let mut next = TensorTerms::new();
            'terms: for (product, coefficient) in pending {
                let Some((key, sign)) = canonicalization.slot_minimum(&product, budget)? else {
                    continue;
                };
                for position in 0..key.factors().len() {
                    let Some((left, right)) =
                        skew_derivatives(&key, position, &mut canonicalization, budget)?
                    else {
                        continue;
                    };
                    let half =
                        coefficient.scaled(&sign.apply(BigRational::new(1.into(), 2.into())));
                    let mut current = key;
                    // (i j) = s_i ... s_{j-1} s_{j-2} ... s_i. Each difference
                    // is evaluated on the *current* word with its ordered prefix.
                    for offset in (left..right).chain((left..right - 1).rev()) {
                        for (term, scale) in self.ricci_terms(&current, position, offset, budget)? {
                            add_term(&mut next, term, half.scaled(&scale));
                        }
                        current = exchange_derivatives(&current, position, offset, offset + 1);
                    }
                    continue 'terms;
                }
                add_term(
                    &mut reduced,
                    key,
                    coefficient.scaled(&sign.apply(BigRational::one())),
                );
            }
            pending = next;
        }
        Ok(sum.normal_form(reduced))
    }

    pub(super) fn derivative_relations(
        &self,
        product: &TensorProduct,
        budget: &mut Budget,
    ) -> Result<Vec<Relation>, TensorError> {
        let mut relations = Vec::new();
        for position in 0..product.factors().len() {
            symrs::check_cancelled()?;
            if let Some(torsion) = &self.torsion
                && let Some(relation) = self.torsion_bianchi(product, position, torsion, budget)?
            {
                relations.push(relation);
            }
            for (offset, swapped) in derivative_swaps(product, position) {
                symrs::check_cancelled()?;
                let mut relation = vec![
                    (product.clone(), BigRational::one()),
                    (swapped, -BigRational::one()),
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
            symrs::check_cancelled()?;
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
        symrs::check_cancelled()?;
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
        let replacements = self.parts_terms(
            remove_outer(product, factor),
            factor,
            &derivative,
            &mut budget,
        )?;
        let mut terms = TensorTerms::new();
        for (i, (coefficient, product)) in expr.0.terms().enumerate() {
            symrs::check_cancelled()?;
            if i != term {
                add_term(&mut terms, product.clone(), coefficient.clone());
            }
        }
        for (product, scale) in replacements {
            symrs::check_cancelled()?;
            add_term(&mut terms, product, coefficient.scaled(&scale));
        }
        let raw = self.lower_raised_derivatives(&expr.0.normal_form(terms), &mut budget)?;
        let normalized = straightening::reduce(raw.terms(), None, &mut budget)?;
        Ok(CovariantExpr(raw.normal_form(normalized)))
    }

    /// Reduces a scalar expression modulo IBP, even derivative commutators, and tensor identities.
    ///
    /// The relation closure prefers lower derivative order, then loopless curvature
    /// contractions beyond quadratic order, balanced derivatives and structural order.
    /// Odd outer derivatives are not integrated by parts.
    ///
    /// # Errors
    /// Returns [`TensorError::NonScalarIntegrand`] if any index is free, or
    /// [`TensorError::LimitExceeded`] if the relation closure exhausts its budget.
    pub fn normalize_ibp<C: TensorCoefficient>(
        &self,
        expr: &CovariantExpr<C>,
    ) -> Result<CovariantExpr<C>, TensorError> {
        symrs::check_cancelled()?;
        require_scalar(expr)?;
        let mut budget = Budget::new(self.limits);
        let lowered = self.lower_raised_derivatives(&expr.0, &mut budget)?;
        let lowered = self.contract_skew_derivatives(lowered, &mut budget)?;
        let mut sectors = BTreeMap::new();
        for (coefficient, product) in lowered.terms() {
            symrs::check_cancelled()?;
            sectors
                .entry(self.ibp_sector(product))
                .or_insert_with(Vec::new)
                .push((coefficient, product));
        }
        let mut terms = TensorTerms::new();
        for sector in sectors.into_values() {
            let mut currents = IbpCurrents::default();
            terms.extend(straightening::eliminate(
                sector,
                None,
                &mut budget,
                straightening::ColumnOrder::Integral {
                    curvature: self.curvature.clone(),
                    metric: self.metric.clone(),
                },
                |product, budget, need_currents| {
                    let mut rows = self.derivative_relations(product, budget)?;
                    if need_currents {
                        currents.extend(self, product, &mut rows, budget)?;
                    }
                    Ok(rows)
                },
            )?);
        }
        Ok(CovariantExpr(expr.0.normal_form(terms)))
    }

    // Ricci commutation trades two derivatives for R or one for T. The
    // torsion corrections to Bianchi and divergence have the same weight.
    // All other fields survive with multiplicity; metric edges and δ can contract.
    fn ibp_sector<'a>(&self, product: &'a TensorProduct) -> (Vec<&'a TensorHead>, usize) {
        let mut fields = Vec::new();
        let mut weight = 0;
        for factor in product.factors() {
            let (base, derivatives) = factor.head().derivative_data();
            weight += derivatives.len();
            if base == self.curvature() {
                weight += 2;
            } else if Some(base) == self.torsion() {
                weight += 1;
            } else if !base.is_metric() && !base.is_identity() {
                fields.push(base);
            }
        }
        fields.sort_unstable();
        (fields, weight)
    }

    fn parts_terms(
        &self,
        mut current: Vec<TensorFactor>,
        selected: usize,
        derivative: &CovariantDerivative,
        budget: &mut Budget,
    ) -> Result<Relation, TensorError> {
        if current[selected].head().is_parallel()? {
            return Ok(Vec::new());
        }
        let mut replacements = Vec::new();
        for (position, factor) in current.iter().enumerate() {
            if position != selected && !factor.head().is_parallel()? {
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
            let mut fresh = FreshLabels::for_factors(&current);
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

// Every term in the divergence of a current generates the same IBP row.
// Remove the derivative and name its now-free partner before comparing
// currents modulo dummy relabeling, slot symmetries and overall sign.
#[derive(Default)]
struct IbpCurrents {
    canonicalization: ProductCanonicalization,
    seen: BTreeSet<TensorProduct>,
}

impl IbpCurrents {
    fn extend(
        &mut self,
        connection: &CovariantConnection,
        product: &TensorProduct,
        rows: &mut Vec<Relation>,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        for (position, factor) in product.factors().iter().enumerate() {
            symrs::check_cancelled()?;
            if let Some(outer) = derivatives(factor).next()
                && outer.grading == Grading::Bosonic
            {
                let current = remove_outer(product, position);
                if !self.insert(&current, &outer, budget)? {
                    continue;
                }
                let mut row = vec![(product.clone(), BigRational::one())];
                row.extend(
                    connection
                        .parts_terms(current, position, &outer, budget)?
                        .into_iter()
                        .map(|(product, coefficient)| (product, -coefficient)),
                );
                rows.push(row);
            }
        }
        Ok(())
    }

    fn insert(
        &mut self,
        current: &[TensorFactor],
        derivative: &CovariantDerivative,
        budget: &mut Budget,
    ) -> Result<bool, TensorError> {
        let mut factors = current.to_vec();
        let axis = Label::Named(Arc::from("j"));
        for factor in &mut factors {
            factor.rename(derivative.index.label(), &axis);
        }
        let current = TensorProduct::from_valid_factors(factors);
        let key = self.canonicalization.slot_minimum(&current, budget)?;
        Ok(key.is_some_and(|(product, _)| self.seen.insert(product)))
    }
}

fn remove_outer(product: &TensorProduct, selected: usize) -> Vec<TensorFactor> {
    let mut current = product.factors().to_vec();
    current[selected] = current[selected].undifferentiated().with_derivative_slots(
        current[selected]
            .derivative_slots()
            .skip(1)
            .map(|(index, grade)| (index.clone(), grade))
            .collect(),
    );
    current
}

struct FreshLabels {
    used: BTreeSet<usize>,
    next: usize,
}

impl FreshLabels {
    fn for_product(product: &TensorProduct) -> Self {
        Self::for_factors(product.factors())
    }

    fn for_factors(factors: &[TensorFactor]) -> Self {
        let used = factors
            .iter()
            .flat_map(TensorFactor::indices)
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

fn skew_derivatives(
    product: &TensorProduct,
    position: usize,
    canonicalization: &mut ProductCanonicalization,
    budget: &mut Budget,
) -> Result<Option<(usize, usize)>, TensorError> {
    let factor = &product.factors()[position];
    let (_, grades) = factor.head().derivative_data();
    for distance in 1..grades.len() {
        for left in 0..grades.len() - distance {
            symrs::check_cancelled()?;
            let right = left + distance;
            // BP fixes each derivative slot of a head. A named free axis
            // cannot move to another slot under any dummy relabeling.
            if factor.indices()[left].dummy_id().is_none()
                || factor.indices()[right].dummy_id().is_none()
                || grades[left..=right].contains(&Grading::Fermionic)
            {
                continue;
            }
            let swapped = exchange_derivatives(product, position, left, right);
            if let Some((other, Sign::Negative)) =
                canonicalization.slot_minimum(&swapped, budget)?
                && other == *product
            {
                return Ok(Some((left, right)));
            }
        }
    }
    Ok(None)
}

fn exchange_derivatives(
    product: &TensorProduct,
    position: usize,
    left: usize,
    right: usize,
) -> TensorProduct {
    let factor = &product.factors()[position];
    let mut factors = product.factors().to_vec();
    factors[position] = factor
        .with_slot_label(left, factor.indices()[right].label().clone())
        .with_slot_label(right, factor.indices()[left].label().clone());
    TensorProduct::from_valid_factors(factors)
}

fn derivative_swaps(
    product: &TensorProduct,
    position: usize,
) -> impl Iterator<Item = (usize, TensorProduct)> + '_ {
    let factor = &product.factors()[position];
    let slots = factor.derivative_slots();
    factor
        .derivative_slots()
        .zip(slots.skip(1))
        .enumerate()
        .filter_map(move |(offset, ((a, left), (b, right)))| {
            if left == Grading::Fermionic || right == Grading::Fermionic {
                return None;
            }
            // A symmetric metric kills the entire commutator, including its torsion term.
            if product.factors().iter().any(|metric| {
                metric.head().is_metric()
                    && metric
                        .indices()
                        .iter()
                        .all(|i| i.label() == a.label() || i.label() == b.label())
            }) {
                return None;
            }
            Some((
                offset,
                exchange_derivatives(product, position, offset, offset + 1),
            ))
        })
}

fn derivatives(factor: &TensorFactor) -> impl ExactSizeIterator<Item = CovariantDerivative> + '_ {
    factor
        .derivative_slots()
        .map(|(index, grading)| CovariantDerivative {
            index: index.clone(),
            grading,
        })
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

fn differentiate_product(
    factors: &[TensorFactor],
    derivative: &CovariantDerivative,
    mut visit: impl FnMut(Sign, Vec<TensorFactor>) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    let mut sign = Sign::Positive;
    for (position, factor) in factors.iter().enumerate() {
        symrs::check_cancelled()?;
        if !factor.head().is_parallel()? {
            let mut next = factors.to_vec();
            next[position] = prepend(factor, derivative);
            visit(sign, next)?;
        }
        sign = sign.times(derivative.grading.exchange_sign(factor.head().grading()));
    }
    Ok(())
}

fn apply_prefix(
    mut terms: Vec<(Sign, Vec<TensorFactor>)>,
    prefix: &[CovariantDerivative],
    budget: &mut Budget,
) -> Result<Vec<(Sign, Vec<TensorFactor>)>, TensorError> {
    for derivative in prefix.iter().rev() {
        symrs::check_cancelled()?;
        let mut expanded = Vec::new();
        for (sign, factors) in terms {
            differentiate_product(&factors, derivative, |exchange, differentiated| {
                budget.relation_steps(1)?;
                expanded.push((sign.times(exchange), differentiated));
                Ok(())
            })?;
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
    use crate::jet_tests::curvature_graph;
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

        let algebraic = differential(&TensorHead::riemann("R"));
        assert!(
            levi_civita()
                .sort_derivatives(&algebraic)
                .unwrap()
                .is_zero()
        );
        assert!(!torsionful().sort_derivatives(&algebraic).unwrap().is_zero());
        let unrelated = differential(&TensorHead::riemann("S"));
        assert!(
            !levi_civita()
                .sort_derivatives(&unrelated)
                .unwrap()
                .is_zero()
        );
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
    fn ibp_recognizes_parallel_volume_but_not_unrelated_forms_or_names() {
        let connection = levi_civita();
        let alternating = |name| {
            TensorHead::new(
                name,
                vec![Down; 4],
                vec![
                    SignedPermutation::new([1, 0, 2, 3], Sign::Negative).unwrap(),
                    SignedPermutation::new([0, 2, 1, 3], Sign::Negative).unwrap(),
                    SignedPermutation::new([0, 1, 3, 2], Sign::Negative).unwrap(),
                ],
            )
            .unwrap()
        };
        let volume = alternating("eps");
        let expr = curvature_graph("01230124345656", &[2], Some(&volume));
        let moved = connection.integrate_by_parts(&expr, 0, 0).unwrap();
        assert_eq!(moved.terms().len(), 1);
        assert!(moved.terms().all(|(_, term)| {
            term.factors()
                .all(|f| f.tensor().head() != &volume || f.derivatives().len() == 0)
        }));
        let gradient = |head: &TensorHead| {
            expression([(1, vec![curvature(head, ["a", "b", "c", "d"])])])
                .differentiate(CovariantDerivative::new(Index::covariant("e")))
                .unwrap()
        };
        assert!(gradient(&volume).is_zero());
        assert!(!gradient(&alternating("F")).is_zero());
        assert!(!gradient(&TensorHead::unsymmetric("eps", vec![Down; 4])).is_zero());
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
        let residual = CovariantExpr::new(
            div.terms()
                .map(|(q, t)| (q.clone(), t))
                .chain(expected.terms().map(|(q, t)| (-q, t))),
        )
        .unwrap();
        assert!(connection.normalize_ibp(&residual).unwrap().is_zero());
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
    fn fourth_order_skew_curvature_jet_reduces_at_default_limits() {
        let connection = levi_civita();
        let jet = curvature_graph("0123012345674567", &[4], None);
        let result = connection.normalize_ibp(&jet).unwrap();
        assert!(!result.is_zero());
        assert_eq!(connection.normalize_ibp(&result).unwrap(), result);
    }

    #[test]
    fn contracted_cubic_curvature_jet_is_half_the_ricci_commutator() {
        let connection = levi_civita();
        let jet = curvature_graph("01230124345656", &[2], None);
        let normal = connection.normalize_ibp(&jet).unwrap();
        assert!(!normal.is_zero());
        assert_eq!(normal, connection.sort_derivatives(&jet).unwrap());
        assert_eq!(normal, connection.normalize_ibp(&normal).unwrap());

        let term = jet.terms().next().unwrap().1;
        let mut factors = term.factors();
        let target = factors.next().unwrap();
        let base = expression([(1, vec![target.tensor().into()])]);
        let mut indices = target.derivatives().map(|d| d.index);
        let commutator = connection
            .commutator(indices.next().unwrap(), indices.next().unwrap(), &base)
            .unwrap();
        let rest: Vec<_> = factors.collect();
        let expected = CovariantExpr::new(commutator.terms().map(|(coefficient, term)| {
            let all = term.factors().chain(rest.iter().cloned()).collect();
            (
                coefficient / BigRational::from_integer(2.into()),
                CovariantTerm::new(all).unwrap(),
            )
        }))
        .unwrap();
        assert_eq!(normal, canonical(&expected));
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

    #[test]
    fn cancelled_manifold_operations_preserve_the_reason() {
        let connection = levi_civita().with_limits(TensorLimits::unbounded());
        let j = tensor(&TensorHead::unsymmetric("J", vec![Up]), [("a", Up)]);
        let div = expression([(1, vec![derived(j, [("a", Down)])])]);
        let token = symrs::CancellationToken::new();
        token.cancel();
        symrs::with_cancellation(&token, || {
            let cancelled = Err(TensorError::Cancelled(symrs::Cancelled::requested()));
            let b = Index::covariant("b");
            assert_eq!(
                div.differentiate(CovariantDerivative::new(b.clone())),
                cancelled
            );
            assert_eq!(
                connection.commutator(b, Index::covariant("c"), &div),
                cancelled
            );
            assert_eq!(connection.sort_derivatives(&div), cancelled);
            assert_eq!(connection.integrate_by_parts(&div, 0, 0), cancelled);
            assert_eq!(connection.normalize_ibp(&div), cancelled);
        });
        assert!(connection.integrate_by_parts(&div, 0, 0).unwrap().is_zero());
    }

    #[test]
    fn crossed_skew_derivatives_preserve_the_ordered_prefix() {
        let connection = levi_civita();
        let f = TensorHead::new(
            "F",
            vec![Up, Up],
            vec![SignedPermutation::new([1, 0], Sign::Negative).unwrap()],
        )
        .unwrap();
        let contraction = |order| {
            expression([(
                1,
                vec![
                    tensor(&f, [("a", Up), ("c", Up)]).into(),
                    derived(tensor(&scalar("phi"), []), order),
                ],
            )])
        };
        // The innermost two derivatives commute on a scalar. Moving c next
        // to a leaves the same nonzero commutator acting on the gradient.
        let crossed = contraction([("a", Down), ("b", Down), ("c", Down)]);
        let adjacent = contraction([("a", Down), ("c", Down), ("b", Down)]);
        let expected = connection.sort_derivatives(&adjacent).unwrap();
        assert!(!expected.is_zero());
        assert_eq!(connection.sort_derivatives(&crossed).unwrap(), expected);
    }

    #[test]
    fn ibp_curvature_gradient_square_agrees_with_its_divergence() {
        let connection =
            levi_civita().with_limits(TensorLimits::unbounded().with_relation_steps(500_000));
        let graph = |orders: &[usize]| curvature_graph("01230123456745678899", orders, None);
        let jet = graph(&[1; 4]);
        let normal = connection.normalize_ibp(&jet).unwrap();
        // ∇ₐ[(R·∇ᵃR)(∇R·∇R)] = (∇R·∇R)² + (R·ΔR)(∇R·∇R)
        //                          + 2(R·∇ᵃR)(∇ₐ∇ᵦR·∇ᵇR).
        let parts = expression([(-1, [0, 2, 1, 1]), (-2, [0, 1, 2, 1])].map(|(q, orders)| {
            (
                q,
                graph(&orders).terms().next().unwrap().1.factors().collect(),
            )
        }));
        let moved = connection.integrate_by_parts(&jet, 0, 0).unwrap();
        assert_eq!(moved, canonical(&parts));
        assert_eq!(connection.normalize_ibp(&parts).unwrap(), normal);
        assert_eq!(connection.normalize_ibp(&moved).unwrap(), normal);
        let divergence = CovariantExpr::new(
            jet.terms()
                .map(|(q, term)| (q.clone(), term))
                .chain(parts.terms().map(|(q, term)| (-q, term))),
        )
        .unwrap();
        assert!(connection.normalize_ibp(&divergence).unwrap().is_zero());

        // A homogeneous divergence can resolve to the standard pairing
        // before closing the rest of the jet orbit, even with a lower grade.
        let sextic = curvature_graph("01012323454567678989abab", &[], None);
        let plus_sextic = |value: &CovariantExpr| {
            CovariantExpr::new(
                value
                    .terms()
                    .chain(sextic.terms())
                    .map(|(q, t)| (q.clone(), t)),
            )
            .unwrap()
        };
        let bounded = connection.with_limits(TensorLimits::unbounded().with_relation_steps(4096));
        assert_eq!(
            bounded.normalize_ibp(&plus_sextic(&parts)).unwrap(),
            bounded.normalize_ibp(&plus_sextic(&jet)).unwrap()
        );
    }

    #[test]
    fn crossed_cubic_jet_lowers_derivative_order() {
        let connection =
            levi_civita().with_limits(TensorLimits::default().with_relation_steps(500_000));
        let jet = curvature_graph("0123012346574567", &[4], None);
        let normal = connection.normalize_ibp(&jet).unwrap();
        assert_eq!(normal.terms().len(), 9);
        assert!(normal.terms().all(|(_, term)| {
            term.factors()
                .map(|factor| factor.derivatives().len())
                .sum::<usize>()
                <= 2
        }));
    }

    fn quartic_jets() -> [CovariantExpr; 7] {
        [
            "012301234567456788",
            "012301243567456788",
            "012301452367456788",
            "012301452467356788",
            "012335670124456788",
            "012304152768467853",
            "012305142546386778",
        ]
        .map(|word| curvature_graph(word, &[1, 1, 0, 0], None))
    }

    #[test]
    fn quartic_jet_schouten() {
        let jets = quartic_jets();
        // Off shell there is no Ricci-flat projection or IBP. These rows
        // have nonzero four-dimensional representatives.
        let cases = [
            ([0, 1, 0, 0, 0, 0, 0], 1),
            ([-1, 4, 0, 0, 0, 0, 0], 12),
            ([-1, 0, 18, 4, 0, 0, 0], 15),
            ([1, 0, -6, 0, 8, 0, 0], 20),
            ([-1, 0, 0, 0, 0, 32, 0], 46),
            ([0, 0, -1, 0, 0, 0, 8], 91),
        ];
        let inputs = cases.map(|(row, _)| {
            expression(
                row.into_iter()
                    .zip(&jets)
                    .filter(|(q, _)| *q != 0)
                    .map(|(q, jet)| (q, jet.terms().next().unwrap().1.factors().collect())),
            )
        });
        let normals =
            CovariantExpr::canonicalize_batch_in_dimension(&inputs, NonZeroUsize::new(4).unwrap())
                .unwrap();
        assert_eq!(normals.len(), inputs.len());
        // J2 and J6 vanish in vacuum. Check the actual metric edges, not
        // the elimination priority, and keep a nonvanishing control.
        let has_ricci = |product: &TensorProduct| {
            let factors = product.factors();
            for metric in factors.iter().filter(|f| f.head().is_metric()) {
                for jet in factors
                    .iter()
                    .filter(|f| f.head().bianchi_offset().is_some())
                {
                    let (_, slots) = jet.indices().split_last_chunk::<4>().unwrap();
                    if metric
                        .indices()
                        .iter()
                        .all(|edge| slots.iter().any(|s| s.label() == edge.label()))
                    {
                        return true;
                    }
                }
            }
            false
        };
        for (i, vacuum_zero) in [(0, false), (1, true), (4, true)] {
            assert_eq!(normals[i].0.terms().all(|(_, p)| has_ricci(p)), vacuum_zero);
        }
        for ((expr, normal), (_, terms)) in inputs.iter().zip(&normals).zip(cases) {
            assert_eq!(normal.terms().len(), terms);
            assert_eq!(sectional_value(normal), sectional_value(expr));
        }
    }

    // Independent Euclidean component evaluation. Only R_abab and its skew
    // images are nonzero, and D_e R_abab vanishes unless e is a or b, which
    // enforces differential Bianchi without invoking the abstract reducer.
    fn sectional_value(expr: &CovariantExpr) -> BigRational {
        expr.0
            .terms()
            .map(|(q, product)| {
                let mut shifts = std::collections::BTreeMap::new();
                for metric in product.factors().iter().filter(|f| f.head().is_metric()) {
                    let shift = shifts.len();
                    for axis in metric.indices() {
                        shifts.insert(axis.label(), shift);
                    }
                }
                let factors: Vec<Vec<_>> = product
                    .factors()
                    .iter()
                    .filter(|f| !f.head().is_metric())
                    .map(|f| f.indices().iter().map(|i| shifts[i.label()]).collect())
                    .collect();
                let mut sum = 0i64;
                'assignment: for assignment in 0..1i64 << shifts.len() {
                    let index = |shift: usize| (assignment >> shift) & 3;
                    let mut value = 1;
                    for axes in &factors {
                        let (prefix, pair) = axes.split_last_chunk::<4>().unwrap();
                        let [a, b, c, d] = pair.map(index);
                        if a == b {
                            continue 'assignment;
                        }
                        if a == d && b == c {
                            value = -value;
                        } else if a != c || b != d {
                            continue 'assignment;
                        }
                        value *= if let &[e] = prefix {
                            let e = index(e);
                            if e != a && e != b {
                                continue 'assignment;
                            }
                            2 + e + a * b
                        } else {
                            1 + a + b + a * b
                        };
                    }
                    sum += value;
                }
                q * num_bigint::BigInt::from(sum)
            })
            .sum()
    }

    #[test]
    fn scalar_jet_schouten_preserves_limits_and_deadlines() {
        let jet = &quartic_jets()[1];
        let d = NonZeroUsize::new(4).unwrap();
        let timed = symrs::with_timeout(std::time::Duration::ZERO, || {
            jet.canonicalize_in_dimension(d)
        });
        assert_eq!(
            timed,
            Err(TensorError::Cancelled(symrs::Cancelled::timeout()))
        );
        let limits = TensorLimits::default().with_relation_steps(1000);
        assert_eq!(
            jet.0.reduce_in_dimension(Some(d), limits),
            Err(TensorError::LimitExceeded {
                resource: crate::TensorLimit::RelationSteps,
                limit: 1000,
            })
        );
    }

    #[test]
    fn quadratic_curvature_jet_identity_stops_in_dimension_four() {
        // In 3D |∇Riem|² − 4 |∇Ric|² + |∇Scal|² = 0.
        let combination = expression(
            [(1, "0123012344"), (-4, "0102313244"), (1, "0101232344")].map(|(q, word)| {
                let jet = curvature_graph(word, &[1, 1], None);
                (q, jet.terms().next().unwrap().1.factors().collect())
            }),
        );
        for (d, zero) in [(1, true), (2, true), (3, true), (4, false)] {
            let normal = combination
                .canonicalize_in_dimension(NonZeroUsize::new(d).unwrap())
                .unwrap();
            assert_eq!(normal.is_zero(), zero, "dimension={d}");
        }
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
