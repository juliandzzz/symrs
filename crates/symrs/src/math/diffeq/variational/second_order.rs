//! Second-variation densities, Jacobi operators, and principal Legendre forms.

use std::collections::BTreeMap;

use crate::{
    Assumptions, Expr, Predicate, PredicateDecision, Symbol, SymbolicExprMatrix, differentiate,
};

use super::{JetPartial, VariationalError, VariationalProblem, guarded_zero, sum};

impl VariationalProblem<'_> {
    /// Returns the bilinear density `δ²L[left, right]` with both directions
    /// held fixed during the variation. Use the same direction twice for
    /// the quadratic second variation (without a factor of `1/2`).
    ///
    /// Components are ordered by field and are prolonged by total derivatives.
    /// Additional formal test fields can be declared in the jet space; use
    /// zero components for fields that are not being perturbed.
    ///
    /// # Errors
    /// Rejects malformed direction vectors and propagates differentiation failures.
    pub fn second_variation(
        &self,
        left: &[Expr],
        right: &[Expr],
    ) -> Result<Expr, VariationalError> {
        self.validate_components(left, self.jet.field_count(), "left variation", None)?;
        self.validate_components(right, self.jet.field_count(), "right variation", None)?;
        let partials = self.partials(&self.density)?;
        let left_jets = self.prolonged(&partials, left)?;
        let right_jets = self.prolonged(&partials, right)?;
        let mut terms = vec![variation_zero(&self.density, left.iter().chain(right))];
        for (outer, left_jet) in partials.iter().zip(left_jets) {
            for (inner, right_jet) in partials.iter().zip(&right_jets) {
                let Some(hessian) = hessian_entry(outer, &inner.symbol)? else {
                    continue;
                };
                terms.push(Expr::mul([hessian, left_jet.clone(), right_jet.clone()]));
            }
        }
        Ok(sum(terms))
    }

    /// Linearizes the Euler–Lagrange residuals in the given direction.
    /// Along a stationary background, setting the returned expressions to
    /// zero gives the Jacobi equations, with the same sign as the residuals.
    ///
    /// # Errors
    /// Rejects malformed directions and propagates symbolic differentiation errors.
    pub fn jacobi(&self, direction: &[Expr]) -> Result<Vec<Expr>, VariationalError> {
        self.validate_components(direction, self.jet.field_count(), "Jacobi variation", None)?;
        self.euler_lagrange()?
            .iter()
            .map(|residual| {
                let partials = self.partials(residual)?;
                let derivatives = self.prolonged(&partials, direction)?;
                let terms = partials
                    .into_iter()
                    .zip(derivatives)
                    .map(|(partial, value)| Expr::mul([partial.value, value]));
                Ok(sum(
                    std::iter::once(variation_zero(residual, direction)).chain(terms)
                ))
            })
            .collect()
    }

    /// Returns the principal Legendre form evaluated on a spatial covector.
    /// Entry `(a,b)` is `Σ_{|α|=|β|=r} L_{qᵃ_α qᵇ_β} ξ^α ξ^β`.
    ///
    /// In one independent dimension pass `[1]` for the ordinary highest-jet
    /// Hessian. In multiple dimensions, positive semidefiniteness for all
    /// real covectors is the pointwise Legendre–Hadamard test; this method
    /// constructs the matrix and does not decide positivity.
    ///
    /// # Errors
    /// Rejects malformed covectors and propagates differentiation, expression,
    /// and symbolic matrix errors.
    pub fn legendre_matrix(
        &self,
        covector: &[Expr],
    ) -> Result<SymbolicExprMatrix, VariationalError> {
        self.validate_components(covector, self.jet.dimension(), "Legendre covector", None)?;
        let mut principal = Vec::new();
        for partial in self.partials(&self.density)? {
            if partial.coordinate.order == self.order {
                let weight = monomial(covector, &partial.coordinate.orders)?;
                principal.push((partial, weight));
            }
        }
        let mut cells = BTreeMap::from([((0, 0), vec![variation_zero(&self.density, covector)])]);
        for (outer, left) in &principal {
            for (inner, right) in &principal {
                let Some(hessian) = hessian_entry(outer, &inner.symbol)? else {
                    continue;
                };
                cells
                    .entry((outer.coordinate.field, inner.coordinate.field))
                    .or_default()
                    .push(Expr::mul([hessian, left.clone(), right.clone()]));
            }
        }
        let entries = cells
            .into_iter()
            .map(|((row, col), terms)| (row, col, sum(terms)));
        let fields = self.jet.field_count();
        Ok(SymbolicExprMatrix::from_triplets(fields, fields, entries)?)
    }

    /// Decides whether the principal form is nonnegative for the supplied
    /// real covector and field polarization, at jets satisfying `assumptions`.
    /// Neither the covector nor the polarization is universally quantified.
    /// If signs or definedness are unresolved, returns [`PredicateDecision::Unknown`].
    ///
    /// # Errors
    /// Rejects malformed components and propagates Legendre matrix construction errors.
    pub fn legendre_nonnegativity(
        &self,
        covector: &[Expr],
        polarization: &[Expr],
        assumptions: &Assumptions,
    ) -> Result<PredicateDecision, VariationalError> {
        self.validate_components(
            polarization,
            self.jet.field_count(),
            "Legendre polarization",
            None,
        )?;
        let matrix = self.legendre_matrix(covector)?;
        let form = sum(matrix.iter_stored().map(|(row, col, entry)| {
            Expr::mul([
                polarization[row].clone(),
                entry.clone(),
                polarization[col].clone(),
            ])
        }))
        .with_conditions(matrix.domain_conditions().iter().cloned())
        .with_conditions(
            polarization
                .iter()
                .flat_map(|value| value.domain_conditions().iter().cloned()),
        );
        Ok(assumptions.decide(&Predicate::nonnegative(form)))
    }
}

fn hessian_entry(outer: &JetPartial, inner: &Symbol) -> Result<Option<Expr>, VariationalError> {
    if !outer.value.contains_symbol(inner) {
        return Ok(None);
    }
    Ok(Some(differentiate(&outer.value, inner)?))
}

fn variation_zero<'a>(source: &Expr, direction: impl IntoIterator<Item = &'a Expr>) -> Expr {
    guarded_zero(source).with_conditions(
        direction
            .into_iter()
            .flat_map(|value| value.domain_conditions().iter().cloned()),
    )
}

fn monomial(covector: &[Expr], orders: &[usize]) -> Result<Expr, VariationalError> {
    let factors = covector
        .iter()
        .zip(orders)
        .filter(|(_, exponent)| **exponent != 0)
        .map(|(value, &exponent)| Expr::pow(value.clone(), exponent))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul(factors))
}
