//! Scalar Picard–Fuchs equations from exact derivatives of rational row observables.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionField, RationalFunctionMatrix,
};
use symrs_core::{Symbol, check_cancelled};
use thiserror::Error;

use super::pfaffian::derivative;

type Row = BTreeMap<usize, RationalFunction>;

/// Minimal monic scalar equation over the rational function field, with the
/// independent derivative rows needed to transport initial conditions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CyclicVectorOperator {
    coefficients: Vec<RationalFunction>,
    jet_rows: Vec<Row>,
    dimension: usize,
}

#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum CyclicVectorError {
    #[error("expected a nonempty square matrix and a matching vector")]
    Shape,
    #[error("the projected observable must be nonzero")]
    ZeroRow,
    #[error("nonzero residual in cyclic row dependence")]
    Residual,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Elimination(#[from] FieldError<RationalFunctionError>),
}

/// Project `Y' = A Y` onto `y = row Y`. The first dependence of successive
/// rows `rₖ₊₁ = rₖ' + rₖ A` is replayed exactly before returning the operator.
/// The order can be less than the dimension if the observable is not cyclic.
///
/// # Errors
/// Rejects invalid dimensions or a zero observable and reports failed exact operations.
pub fn cyclic_vector_operator(
    matrix: &RationalFunctionMatrix,
    variable: &Symbol,
    row: &[RationalFunction],
) -> Result<CyclicVectorOperator, CyclicVectorError> {
    if matrix.shape() != (row.len(), row.len()) {
        return Err(CyclicVectorError::Shape);
    }
    let sparse = |entries: &[RationalFunction]| {
        entries
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.is_zero())
            .map(|(i, f)| (i, f.clone()))
            .collect::<Row>()
    };
    let matrix = matrix.iter_rows().map(sparse).collect::<Vec<_>>();
    CyclicVectorOperator::from_sparse(&matrix, variable, sparse(row))
}

impl CyclicVectorOperator {
    /// Project a square system given as sparse rows keyed by zero-based column.
    /// Absent entries are zero; explicit zeros are also accepted.
    pub fn from_sparse(
        matrix: &[Row],
        variable: &Symbol,
        mut row: Row,
    ) -> Result<Self, CyclicVectorError> {
        check_cancelled()?;
        let dimension = matrix.len();
        if dimension == 0
            || matrix
                .iter()
                .chain([&row])
                .any(|r| r.last_key_value().is_some_and(|(&i, _)| i >= dimension))
        {
            return Err(CyclicVectorError::Shape);
        }
        row.retain(|_, f| !f.is_zero());
        if row.is_empty() {
            return Err(CyclicVectorError::ZeroRow);
        }
        let mut basis = OnlineBasis::new(RationalFunctionField, PivotDirection::Ascending);
        let mut jet_rows: Vec<Row> = Vec::new();
        loop {
            check_cancelled()?;
            if let Some(coordinates) = basis.insert_with_coordinates(row.clone())? {
                let mut coefficients = vec![RationalFunction::zero(); jet_rows.len()];
                for (order, value) in coordinates {
                    coefficients[order] = value.neg();
                    accumulate(&mut row, &coefficients[order], &jet_rows[order])?;
                }
                if row.values().any(|f| !f.is_zero()) {
                    return Err(CyclicVectorError::Residual);
                }
                coefficients.push(RationalFunction::one());
                return Ok(Self {
                    coefficients,
                    jet_rows,
                    dimension,
                });
            }
            let mut next = Row::new();
            for (&i, value) in &row {
                let d = derivative(value, variable)?;
                if !d.is_zero() {
                    next.insert(i, d);
                }
            }
            for (&i, value) in &row {
                accumulate(&mut next, value, &matrix[i])?;
            }
            next.retain(|_, f| !f.is_zero());
            jet_rows.push(row);
            row = next;
        }
    }

    /// Coefficients in ascending derivative order, including the leading one.
    pub fn coefficients(&self) -> &[RationalFunction] {
        &self.coefficients
    }

    /// Sparse rows mapping `Y` to `y, y', …` up to (but excluding) the operator order.
    pub fn jet_rows(&self) -> &[Row] {
        &self.jet_rows
    }

    /// Evaluate the derivative rows at an ordinary rational point with spectator
    /// values supplied in the same map. Derivatives are not factorial-scaled.
    pub fn initial_jet(
        &self,
        point: &HashMap<Symbol, BigRational>,
        initial: &[BigRational],
    ) -> Result<Vec<BigRational>, CyclicVectorError> {
        if initial.len() != self.dimension {
            return Err(CyclicVectorError::Shape);
        }
        self.jet_rows
            .iter()
            .map(|row| {
                row.iter().try_fold(BigRational::default(), |sum, (&i, f)| {
                    check_cancelled()?;
                    Ok(sum + f.evaluate(point)? * &initial[i])
                })
            })
            .collect()
    }
}

fn accumulate(
    target: &mut Row,
    factor: &RationalFunction,
    row: &Row,
) -> Result<(), CyclicVectorError> {
    for (&column, entry) in row {
        check_cancelled()?;
        let value = target.entry(column).or_default();
        *value = value.add(&factor.mul(entry)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::diffeq::PfaffianConnection;
    use RationalFunction as R;
    use RationalFunctionMatrix as Matrix;

    fn q(i: i64) -> BigRational {
        BigRational::from_integer(i.into())
    }

    #[test]
    fn pulled_system_has_exact_scalar_residual_and_initial_jet()
    -> Result<(), Box<dyn std::error::Error>> {
        // Along (x,y) = (t²/2,t), u′ = t v, v′ = u, so u″ = t u + v.
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let t = Symbol::new("t");
        let z = R::variable(t.clone());
        let dx = Matrix::new(2, 2, vec![R::zero(), R::one(), R::zero(), R::zero()])?;
        let connection = PfaffianConnection::new(vec![x, y], vec![dx.clone(), dx.transpose()?])?;
        let matrix =
            connection.pullback(&t, &[z.pow(2)?.div(&R::from_rational(q(2)))?, z.clone()])?;
        let op = cyclic_vector_operator(&matrix, &t, &[R::one(), R::zero()])?;
        let [a, b, c] = op.coefficients() else {
            panic!("expected a second-order equation")
        };
        assert!(c.is_one());
        assert!(a.add(&c.mul(&z)?)?.is_zero());
        assert!(b.mul(&z)?.add(c)?.is_zero());
        assert_eq!(
            op.initial_jet(&HashMap::from([(t, q(2))]), &[q(3), q(5)])?,
            [q(3), q(10)]
        );
        assert_eq!(
            op.initial_jet(&HashMap::new(), &[]),
            Err(CyclicVectorError::Shape)
        );
        Ok(())
    }

    #[test]
    fn variable_observable_closes_early_and_its_pole_is_not_evaluated()
    -> Result<(), Box<dyn std::error::Error>> {
        let x = Symbol::new("x");
        let inv = R::variable(x.clone()).reciprocal()?;
        let matrix = Matrix::zeros(3, 3)?;
        let op = cyclic_vector_operator(&matrix, &x, &[R::zero(), inv.clone(), R::zero()])?;
        assert_eq!(op.coefficients(), &[inv, R::one()]);
        assert_eq!(op.jet_rows().len(), 1);
        assert!(
            op.initial_jet(&HashMap::from([(x, q(0))]), &[q(0), q(1), q(0)])
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn sparse_input_checks_inactive_rows_and_zero_observables() {
        let x = Symbol::new("x");
        let seed = Row::from([(0, R::one())]);
        let bad = [Row::new(), Row::from([(2, R::one())])];
        assert_eq!(
            CyclicVectorOperator::from_sparse(&bad, &x, seed),
            Err(CyclicVectorError::Shape)
        );
        let zero = Row::from([(0, R::zero())]);
        assert_eq!(
            CyclicVectorOperator::from_sparse(&[Row::new()], &x, zero),
            Err(CyclicVectorError::ZeroRow)
        );
    }
}
