//! Scalar integration by parts with respect to the metric volume.

use num_traits::One;

use super::{
    BigRational, Budget, CovariantConnection, CovariantDerivative, CovariantExpr, FreshLabels,
    Grading, TensorError, TensorFactor, TensorProduct, TensorTerms, derivatives, parallel, prepend,
};
use crate::model::add_term;
use crate::straightening::{self, Relation};

impl CovariantConnection {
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
    pub fn integrate_by_parts(
        &self,
        expr: &CovariantExpr,
        term: usize,
        factor: usize,
    ) -> Result<CovariantExpr, TensorError> {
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
            add_term(&mut terms, product, scale * coefficient);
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
    pub fn normalize_ibp(&self, expr: &CovariantExpr) -> Result<CovariantExpr, TensorError> {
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

fn require_scalar(expr: &CovariantExpr) -> Result<(), TensorError> {
    if expr.0.is_scalar() {
        Ok(())
    } else {
        Err(TensorError::NonScalarIntegrand)
    }
}
