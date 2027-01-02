//! Optional budgets shared by the symbolic, real-algebraic and simplex phases.

use super::{
    CadLimits, F, LinearProgramLimits, ParametricLpError, Polynomial, RealAlgebraicLimits, Result,
};

/// Limits on the input, lifted certificates, and each individual exact LP solve.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParametricLpLimits {
    /// Number of open intervals plus singleton cells, excluding input poles.
    pub max_chambers: usize,
    /// Number of decision variables.
    pub max_variables: usize,
    /// Number of equality constraints.
    pub max_constraints: usize,
    /// Total degree of each polynomial numerator and denominator.
    pub max_polynomial_degree: usize,
    /// Maximum bit length of each rational coefficient numerator and denominator.
    pub max_coefficient_bits: u64,
    /// Independent simplex budgets, including tableau size and pivot count.
    pub lp_limits: LinearProgramLimits,
}

impl Default for ParametricLpLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ParametricLpLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_chambers: usize::MAX,
            max_variables: usize::MAX,
            max_constraints: usize::MAX,
            max_polynomial_degree: usize::MAX,
            max_coefficient_bits: u64::MAX,
            lp_limits: LinearProgramLimits::unbounded(),
        }
    }

    /// Sets the cell count.
    #[must_use]
    pub const fn with_max_chambers(mut self, value: usize) -> Self {
        self.max_chambers = value;
        self
    }

    /// Sets the variable count.
    #[must_use]
    pub const fn with_max_variables(mut self, value: usize) -> Self {
        self.max_variables = value;
        self
    }

    /// Sets the constraint count.
    #[must_use]
    pub const fn with_max_constraints(mut self, value: usize) -> Self {
        self.max_constraints = value;
        self
    }

    /// Sets the total degree.
    #[must_use]
    pub const fn with_max_polynomial_degree(mut self, value: usize) -> Self {
        self.max_polynomial_degree = value;
        self
    }

    /// Sets the coefficient bit length.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }

    /// Sets the exact simplex budgets.
    #[must_use]
    pub const fn with_lp_limits(mut self, value: LinearProgramLimits) -> Self {
        self.lp_limits = value;
        self
    }

    pub(super) fn algebraic(self) -> RealAlgebraicLimits {
        RealAlgebraicLimits::unbounded()
            .with_max_degree(self.max_polynomial_degree)
            .with_max_coefficient_bits(self.max_coefficient_bits)
    }

    pub(super) fn cad(self) -> CadLimits {
        CadLimits::unbounded().with_real_algebraic_limits(self.algebraic())
    }

    pub(super) fn check_function(self, f: &F) -> Result<()> {
        self.check_polynomial(f.numerator())?;
        self.check_polynomial(f.denominator())
    }

    pub(super) fn check_polynomial(self, polynomial: &Polynomial) -> Result<()> {
        crate::check_cancelled()?;
        for (powers, value) in polynomial.terms() {
            let degree = powers
                .iter()
                .try_fold(0_u64, |sum, &power| sum.checked_add(u64::from(power)));
            if degree.is_none_or(|degree| degree > self.max_polynomial_degree as u64) {
                return Err(ParametricLpError::Limit("polynomial degree"));
            }
            if value.numer().bits().max(value.denom().bits()) > self.max_coefficient_bits {
                return Err(ParametricLpError::Limit("coefficient bits"));
            }
        }
        Ok(())
    }
}
