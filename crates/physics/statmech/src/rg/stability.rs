//! Exact spectra of fixed-point linearizations. The RG convention is `β = μ dg/dμ`:
//! positive real parts are infrared-attractive; zero real part is inconclusive.

use std::collections::HashMap;

use super::flow::{RgError, RgFlow};
use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::{
    AlgebraicExpressionRootError, RealAlgebraic, SymbolicMatrixError,
    evaluate_real_algebraic_expression,
};
use symrs::{SymbolicExprMatrix, simplify_full};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::traversal::substitute_symbols;
use symrs_core::{Expr, Symbol};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct FixedPointStability {
    derivative: RationalFunctionMatrix,
}

#[derive(Debug, Error)]
pub enum StabilityError {
    #[error("coordinate vector is not a fixed point: beta component {component} does not vanish")]
    NotFixed { component: usize },
    #[error("spectral variable already occurs in the stability matrix")]
    SpectralConflict,
    #[error(transparent)]
    Flow(#[from] RgError),
    #[error(transparent)]
    Field(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Roots(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Algebraic(#[from] AlgebraicExpressionRootError),
    #[error(
        "stability at this algebraic point could not certify a rational Jacobian coefficient at ({row}, {column})"
    )]
    UnsupportedAlgebraicJacobian { row: usize, column: usize },
}

impl FixedPointStability {
    /// Linearize at an exact zero of the supplied beta polynomials. For formal epsilon
    /// series, use the order-by-order linearizations in [`super::flow`] instead.
    pub fn analyze(flow: &RgFlow, point: &[RationalFunction]) -> Result<Self, StabilityError> {
        if let Some(component) = flow.beta_at(point)?.iter().position(|v| !v.is_zero()) {
            return Err(StabilityError::NotFixed { component });
        }
        Ok(Self {
            derivative: flow.stability_matrix_at(point)?,
        })
    }

    /// Linearize at a rational-function point or a closed exact real algebraic
    /// specialization with a rational Jacobian. The latter is checked on its real branch
    /// before the specialized Jacobian is accepted. Unresolved guards error.
    pub fn analyze_expressions(flow: &RgFlow, point: &[Expr]) -> Result<Self, StabilityError> {
        if point
            .iter()
            .all(|coordinate| coordinate.domain_conditions().is_empty())
        {
            let rational = point
                .iter()
                .map(RationalFunction::from_expr_algebraic)
                .collect::<Result<Vec<_>, _>>();
            match rational {
                Ok(rational) => return Self::analyze(flow, &rational),
                Err(RationalFunctionError::UnsupportedExpression(_)) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Self::analyze_closed_algebraic(flow, point)
    }

    /// Exact Jacobian of the beta functions at the fixed point.
    #[must_use]
    pub fn linearization(&self) -> &RationalFunctionMatrix {
        &self.derivative
    }

    /// `det(ωI − ∂β/∂g)` over the parameter field. Roots with their orders are the
    /// complete spectrum with algebraic multiplicity, even when radicals do not exist.
    pub fn characteristic_polynomial(
        &self,
        omega: &Symbol,
    ) -> Result<RationalFunction, StabilityError> {
        let n = self.derivative.rows();
        let indeterminate = RationalFunction::variable(omega.clone());
        let mut entries = Vec::with_capacity(n * n);
        for (i, coefficient) in self.derivative.entries().iter().enumerate() {
            if coefficient.numerator().variables().contains(omega)
                || coefficient.denominator().variables().contains(omega)
            {
                return Err(StabilityError::SpectralConflict);
            }
            entries.push(if i / n == i % n {
                indeterminate.sub(coefficient)?
            } else {
                coefficient.neg()
            });
        }
        Ok(RationalFunctionMatrix::new(n, n, entries)?.determinant()?)
    }

    /// Explicit eigenvalues and algebraic multiplicities where the matrix solver can
    /// factor the characteristic polynomial into supported radical factors.
    pub fn eigenvalues(&self, omega: &Symbol) -> Result<Vec<(Expr, usize)>, StabilityError> {
        let rows = self
            .derivative
            .iter_rows()
            .map(|r| r.iter().map(RationalFunction::to_expr).collect())
            .collect::<Result<_, _>>()?;
        Ok(SymbolicExprMatrix::from_rows(rows)?.eigenvalues(omega)?)
    }

    fn analyze_closed_algebraic(flow: &RgFlow, point: &[Expr]) -> Result<Self, StabilityError> {
        let n = flow.couplings().len();
        if point.len() != n {
            return Err(RgError::WrongArity {
                expected: n,
                actual: point.len(),
            }
            .into());
        }
        for coordinate in point {
            evaluate_real_algebraic_expression(coordinate)?;
        }
        let coordinates: HashMap<_, _> = flow
            .couplings()
            .iter()
            .cloned()
            .zip(point.iter().cloned())
            .collect();
        let specialize = |expression: &Expr| {
            substitute_symbols(expression, &coordinates, |head, args| {
                Ok(Expr::apply(head, args))
            })
        };
        for (component, beta) in flow.beta_functions().iter().enumerate() {
            let beta = specialize(&beta.to_expr())?;
            if !evaluate_real_algebraic_expression(&beta)?.is_zero() {
                return Err(StabilityError::NotFixed { component });
            }
        }
        let mut entries = Vec::with_capacity(n * n);
        for (i, entry) in flow.stability_matrix()?.entries().iter().enumerate() {
            let specialized = simplify_full(&specialize(&entry.to_expr()?)?, None);
            let certified = evaluate_real_algebraic_expression(&specialized)?;
            let rational = rational_from_linear_certificate(&certified).ok_or(
                StabilityError::UnsupportedAlgebraicJacobian {
                    row: i / n,
                    column: i % n,
                },
            )?;
            entries.push(RationalFunction::from_rational(rational));
        }
        Ok(Self {
            derivative: RationalFunctionMatrix::new(n, n, entries)?,
        })
    }
}

fn rational_from_linear_certificate(value: &RealAlgebraic) -> Option<BigRational> {
    let mut constant = BigRational::zero();
    let mut linear = None;
    for (exponents, coefficient) in value.defining_polynomial().terms() {
        match exponents[0] {
            0 => constant = coefficient.clone(),
            1 => linear = Some(coefficient),
            _ => return None,
        }
    }
    Some(-constant / linear?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_algebraic_fixed_points_are_checked_before_rationalizing_the_jacobian()
    -> Result<(), StabilityError> {
        let g = Expr::symbol("g");
        let coupling = g.as_symbol().unwrap().clone();
        let sqrt_two = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into()))?;
        let square = g.pow_i64(2)?;
        let flow = RgFlow::new(vec![coupling.clone()], &[&g * (&square - 2)])?;
        let result =
            FixedPointStability::analyze_expressions(&flow, std::slice::from_ref(&sqrt_two))?;
        assert_eq!(
            result.eigenvalues(&Symbol::new("omega"))?,
            [(Expr::integer(4), 1)]
        );
        assert!(matches!(
            FixedPointStability::analyze_expressions(&flow, &[sqrt_two.clone() + 1]),
            Err(StabilityError::NotFixed { component: 0 })
        ));
        let irrational_jacobian = RgFlow::new(vec![coupling], &[&square - 2])?;
        assert!(matches!(
            FixedPointStability::analyze_expressions(&irrational_jacobian, &[sqrt_two]),
            Err(StabilityError::UnsupportedAlgebraicJacobian { row: 0, column: 0 })
        ));
        Ok(())
    }

    #[test]
    fn non_diagonal_coupling_has_repulsive_and_attractive_directions() -> Result<(), StabilityError>
    {
        let g = Expr::symbol("g");
        let h = Expr::symbol("h");
        let beta = [
            Expr::add([g.clone(), Expr::mul([Expr::integer(2), h.clone()])]),
            Expr::add([h, Expr::mul([Expr::integer(2), g])]),
        ];
        let flow = RgFlow::new(vec![Symbol::new("g"), Symbol::new("h")], &beta)?;
        let fixed = FixedPointStability::analyze(
            &flow,
            &[RationalFunction::zero(), RationalFunction::zero()],
        )?;
        let w = Symbol::new("omega");
        let eigen = fixed.eigenvalues(&w)?;
        assert!(eigen.contains(&(Expr::integer(-1), 1)) && eigen.contains(&(Expr::integer(3), 1)));
        assert!(matches!(
            FixedPointStability::analyze(
                &flow,
                &[RationalFunction::one(), RationalFunction::zero()]
            ),
            Err(StabilityError::NotFixed { .. })
        ));
        Ok(())
    }

    #[test]
    fn stability_roots_over_the_parameter_field() -> Result<(), StabilityError> {
        let g = Expr::symbol("g");
        let a = Symbol::new("a");
        let beta = [
            Expr::add([
                Expr::integer(-1),
                Expr::mul([Expr::symbol(a.name()), g.clone()]),
            ]),
            Expr::mul([g, Expr::symbol("h")]),
        ];
        let flow = RgFlow::new(vec![Symbol::new("g"), Symbol::new("h")], &beta)?;
        let scale = RationalFunction::variable(a.clone());
        let inv = RationalFunction::one().div(&scale)?;
        let fixed = FixedPointStability::analyze(&flow, &[inv.clone(), RationalFunction::zero()])?;
        let w = Symbol::new("omega");
        let z = RationalFunction::variable(w.clone());
        assert_eq!(
            fixed.characteristic_polynomial(&w)?,
            z.sub(&scale)?.mul(&z.sub(&inv)?)?
        );
        assert!(matches!(
            fixed.characteristic_polynomial(&a),
            Err(StabilityError::SpectralConflict)
        ));
        Ok(())
    }
}
