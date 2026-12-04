//! Ricci commutation and derivative ordering.

use num_traits::One;

use super::{
    BigRational, Budget, CovariantConnection, CovariantDerivative, CovariantExpr, FreshLabels,
    Grading, Index, Sign, TensorError, TensorFactor, TensorProduct, TensorTerms, Variance,
    add_term, derivatives, differentiate_product, parallel,
};
use crate::straightening::{self, Relation};

impl CovariantConnection {
    /// Expands `[∇_a, ∇_b]` on a tensor expression in curvature and torsion.
    ///
    /// The commutator acts positively on upper slots and negatively on lower slots,
    /// including slots of any inner derivatives. The torsion term is `-T^e_ab ∇_e`.
    /// Derivatives in raised directions use this connection's inverse metric.
    ///
    /// # Errors
    /// The two direction indices must be named and form valid Einstein bindings
    /// with the expression. Returns [`TensorError::LimitExceeded`] on budget exhaustion.
    pub fn commutator(
        &self,
        a: Index,
        b: Index,
        expr: &CovariantExpr,
    ) -> Result<CovariantExpr, TensorError> {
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
                    add_term(&mut expanded, term, scale * coefficient);
                }
            }
        }
        let raw = zero.normal_form(expanded);
        let terms = straightening::reduce(raw.terms(), None, &mut budget)?;
        Ok(CovariantExpr(raw.normal_form(terms)))
    }

    /// Canonicalizes ordered derivatives by adjacent even Ricci commutations.
    ///
    /// For free covariant axes this orders derivative indices lexicographically.
    /// With contractions, it additionally quotients by dummy relabeling and slot
    /// symmetries; the result can include lower-order curvature and torsion products.
    /// Odd derivative directions are not commuted.
    ///
    /// # Errors
    /// Returns [`TensorError::LimitExceeded`] without a partial result on budget exhaustion.
    pub fn sort_derivatives(&self, expr: &CovariantExpr) -> Result<CovariantExpr, TensorError> {
        let mut budget = Budget::new(self.limits);
        let terms = straightening::reduce_with_relations(
            expr.0.terms(),
            None,
            &mut budget,
            |product, budget| self.derivative_relations(product, budget),
        )?;
        Ok(CovariantExpr(expr.0.normal_form(terms)))
    }

    pub(super) fn derivative_relations(
        &self,
        product: &TensorProduct,
        budget: &mut Budget,
    ) -> Result<Vec<Relation>, TensorError> {
        let mut relations = Vec::new();
        for (position, factor) in product.factors().iter().enumerate() {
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
                super::prepend(&operand, &derivative),
                TensorFactor::with_labels(torsion.clone(), [e, a, b]),
            ];
            fragment.extend(metrics);
            fragments.push((Sign::Negative, fragment));
        }
        let mut expanded = Vec::new();
        for (sign, fragment) in apply_prefix(fragments, &slots[..offset], budget)? {
            let mut factors = product.factors().to_vec();
            factors.splice(selected..=selected, fragment);
            let term = TensorProduct::from_valid_factors(factors);
            expanded.push((term, sign.apply(BigRational::one())));
        }
        Ok(expanded)
    }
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
