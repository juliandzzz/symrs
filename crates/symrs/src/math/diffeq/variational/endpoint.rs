//! Boundary covectors for one-dimensional variational problems.

use crate::Expr;

use super::{JetSpace, VariationalError, VariationalProblem, check_size, guarded_zero, neg, sum};

/// The first-variation boundary form in actual endpoint coordinates.
#[derive(Clone, Debug)]
pub struct EndpointTerms<'a> {
    jet: &'a JetSpace,
    momenta: Vec<Vec<Expr>>,
    time: Expr,
}

impl EndpointTerms<'_> {
    /// Rows are fields; entry `k` multiplies the actual endpoint change in
    /// `q^(k)`. At a free endpoint with fixed time, put the entries for all
    /// independently free jets equal to zero.
    pub fn momenta(&self) -> &[Vec<Expr>] {
        &self.momenta
    }

    /// Coefficient of endpoint time displacement with the actual endpoint
    /// jets held fixed: `L - Σ p_k q^(k+1)`.
    pub fn time_coefficient(&self) -> &Expr {
        &self.time
    }

    /// Contracts with a tangent to the admissible endpoint set. Set this
    /// expression to zero at the endpoint for each independent tangent.
    ///
    /// Jet displacements are actual changes evaluated at the moving endpoint,
    /// not variations at fixed time. The boundary contribution to the action
    /// variation is this form at the upper endpoint minus the lower endpoint.
    ///
    /// # Errors
    /// Rejects wrong displacement dimensions and undeclared variables.
    pub fn transversality(
        &self,
        time_displacement: &Expr,
        jet_displacements: &[Vec<Expr>],
    ) -> Result<Expr, VariationalError> {
        check_size(
            jet_displacements.len(),
            self.momenta.len(),
            "endpoint field displacements",
        )?;
        self.jet.validate(time_displacement, None)?;
        let mut terms = vec![Expr::mul([self.time.clone(), time_displacement.clone()])];
        for (row, displacements) in self.momenta.iter().zip(jet_displacements) {
            check_size(displacements.len(), row.len(), "endpoint jet displacements")?;
            for (coefficient, displacement) in row.iter().zip(displacements) {
                self.jet.validate(displacement, None)?;
                terms.push(Expr::mul([coefficient.clone(), displacement.clone()]));
            }
        }
        Ok(sum(terms))
    }
}

impl<'a> VariationalProblem<'a> {
    /// Computes natural boundary momenta and the free-time coefficient.
    /// `p_k = Σ_{j=k+1}^r (-D)^(j-k-1) L_{q^(j)}` for each field.
    ///
    /// # Errors
    /// Requires one independent axis; may fail on symbolic differentiation,
    /// jet-order overflow, or inability to allocate the dense endpoint covector.
    pub fn endpoint_terms(&self) -> Result<EndpointTerms<'a>, VariationalError> {
        if self.jet.dimension() != 1 {
            return Err(VariationalError::NotTemporal);
        }
        let zero = guarded_zero(&self.density);
        let mut momenta = Vec::with_capacity(self.jet.field_count());
        for _ in 0..self.jet.field_count() {
            let mut row = Vec::new();
            row.try_reserve_exact(self.order)
                .map_err(|_| VariationalError::EndpointCapacity)?;
            row.resize(self.order, zero.clone());
            momenta.push(row);
        }
        for partial in self.partials(&self.density)? {
            if let Some(index) = partial.coordinate.order.checked_sub(1) {
                momenta[partial.coordinate.field][index] = partial.value;
            }
        }
        let mut time_terms = vec![self.density.clone()];
        for (field, row) in momenta.iter_mut().enumerate() {
            let mut momentum = zero.clone();
            for (k, coefficient) in row.iter_mut().enumerate().rev() {
                let derivative = self.jet.total_axis(&momentum, 0)?;
                momentum = sum([coefficient.clone(), neg(derivative)]);
                let next_jet = self.jet.coordinate_at(field, &[k + 1], k + 1);
                time_terms.push(neg(Expr::mul([momentum.clone(), next_jet])));
                *coefficient = momentum.clone();
            }
        }
        Ok(EndpointTerms {
            jet: self.jet,
            momenta,
            time: sum(time_terms),
        })
    }
}
