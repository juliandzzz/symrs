//! Rational matrix one-forms in the column convention `dY = A Y`.

use std::collections::{BTreeSet, HashMap};

use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix as Matrix,
    RationalFunctionMatrixError,
};
use symrs_core::{Symbol, check_cancelled};
use thiserror::Error;

use crate::math::simplify::polynomial::ScaledPolynomial;

/// One square rational matrix per independent coordinate. Other symbols are constants.
/// Flatness is not presumed: [`Self::curvature`] also works on non-integrable data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PfaffianConnection {
    parameters: Vec<Symbol>,
    matrices: Vec<Matrix>,
}

/// A malformed rational system or an exact operation that could not be completed.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum PfaffianError {
    #[error("expected one matrix per distinct coordinate and at least one coordinate")]
    Parameters,
    #[error("expected nonempty square matrices of the same size")]
    Shape,
    #[error("coordinate index {0} out of range")]
    Direction(usize),
    #[error("expected one path coordinate per matrix")]
    PathDimension,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

impl PfaffianConnection {
    /// Construct `A = Σ A_i dx_i` in the given coordinate order.
    ///
    /// # Errors
    /// Rejects repeated or missing coordinates and inconsistent matrix shapes.
    pub fn new(parameters: Vec<Symbol>, matrices: Vec<Matrix>) -> Result<Self, PfaffianError> {
        check_cancelled()?;
        if parameters.is_empty()
            || parameters.len() != matrices.len()
            || parameters.iter().collect::<BTreeSet<_>>().len() != parameters.len()
        {
            return Err(PfaffianError::Parameters);
        }
        let n = matrices[0].rows();
        if n == 0 || matrices.iter().any(|a| a.shape() != (n, n)) {
            return Err(PfaffianError::Shape);
        }
        Ok(Self {
            parameters,
            matrices,
        })
    }

    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
    }
    pub fn matrices(&self) -> &[Matrix] {
        &self.matrices
    }

    /// The `(i, j)` component of `dA - A ∧ A`: `∂ᵢ Aⱼ - ∂ⱼ Aᵢ + Aⱼ Aᵢ - Aᵢ Aⱼ`.
    ///
    /// # Errors
    /// Reports invalid coordinate indices, cancellation or exact arithmetic failure.
    pub fn curvature(&self, i: usize, j: usize) -> Result<Matrix, PfaffianError> {
        check_cancelled()?;
        let a = self.matrices.get(i).ok_or(PfaffianError::Direction(i))?;
        let b = self.matrices.get(j).ok_or(PfaffianError::Direction(j))?;
        let db = map(b, |f| derivative(f, &self.parameters[i]))?;
        let da = map(a, |f| derivative(f, &self.parameters[j]))?;
        Ok(db.sub(&da)?.add(&b.mul(a)?)?.sub(&a.mul(b)?)?)
    }

    /// Under `Y = T Z`, the new coefficient is `T⁻¹(Aᵢ T - ∂ᵢ T)` in each direction.
    ///
    /// # Errors
    /// Rejects wrong-sized or singular gauges and propagates arithmetic or cancellation errors.
    pub fn gauge_transform(&self, gauge: &Matrix) -> Result<Self, PfaffianError> {
        check_cancelled()?;
        if gauge.shape() != self.matrices[0].shape() {
            return Err(PfaffianError::Shape);
        }
        let inverse = gauge.inverse()?;
        let matrices = self
            .matrices
            .iter()
            .zip(&self.parameters)
            .map(|(matrix, variable)| inverse.mul(&gauge_numerator(matrix, gauge, variable)?))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            parameters: self.parameters.clone(),
            matrices,
        })
    }

    /// Pull back along `xᵢ = γᵢ(t)` by simultaneous substitution followed by the chain rule.
    /// Coordinates may contain constant symbols; choose `t` distinct from any spectators.
    ///
    /// # Errors
    /// Rejects missing coordinates, identically singular substitutions or arithmetic failure.
    pub fn pullback(
        &self,
        t: &Symbol,
        coordinates: &[RationalFunction],
    ) -> Result<Matrix, PfaffianError> {
        check_cancelled()?;
        if coordinates.len() != self.parameters.len() {
            return Err(PfaffianError::PathDimension);
        }
        let substitutions = self
            .parameters
            .iter()
            .cloned()
            .zip(coordinates.iter().cloned())
            .collect::<HashMap<_, _>>();
        let n = self.matrices[0].rows();
        let mut result = Matrix::zeros(n, n)?;
        for (matrix, coordinate) in self.matrices.iter().zip(coordinates) {
            let velocity = derivative(coordinate, t)?;
            let term = map(matrix, |f| f.substitute(&substitutions)?.mul(&velocity))?;
            result = result.add(&term)?;
        }
        Ok(result)
    }
}

/// Compute `A T - ∂ₓ T` without inversion, for differential gauge certificates
/// `A T - ∂ₓ T = T B` and changes of frame with a known inverse.
pub fn gauge_numerator(
    matrix: &Matrix,
    gauge: &Matrix,
    variable: &Symbol,
) -> Result<Matrix, RationalFunctionMatrixError> {
    let dt = map(gauge, |f| derivative(f, variable))?;
    matrix.mul(gauge)?.sub(&dt)
}

fn map(
    matrix: &Matrix,
    mut operation: impl FnMut(&RationalFunction) -> Result<RationalFunction, RationalFunctionError>,
) -> Result<Matrix, RationalFunctionMatrixError> {
    let entries = matrix
        .entries()
        .iter()
        .map(|f| {
            check_cancelled()?;
            operation(f)
        })
        .collect::<Result<_, RationalFunctionError>>()?;
    Matrix::new(matrix.rows(), matrix.columns(), entries)
}

pub(super) fn derivative(
    value: &RationalFunction,
    variable: &Symbol,
) -> Result<RationalFunction, RationalFunctionError> {
    let (p, q) = (value.numerator(), value.denominator());
    if !p.variables().contains(variable) && !q.variables().contains(variable) {
        return Ok(RationalFunction::zero());
    }
    let dp = ScaledPolynomial::from_polynomial(p).derivative(variable, 1)?;
    if !q.variables().contains(variable) {
        return RationalFunction::new(dp.as_polynomial().clone(), q.clone());
    }
    let dq = ScaledPolynomial::from_polynomial(q).derivative(variable, 1)?;
    let numerator = dp.as_polynomial().mul(q)? - p.mul(dq.as_polynomial())?;
    RationalFunction::new(numerator, q.mul(q)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use RationalFunction as R;

    #[test]
    fn pure_gauge_satisfies_both_frame_identities_and_is_flat() -> Result<(), PfaffianError> {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let t = Matrix::new(
            2,
            2,
            vec![
                R::one(),
                R::variable(x.clone()),
                R::variable(y.clone()),
                R::one(),
            ],
        )?;
        let zero = Matrix::zeros(2, 2)?;
        let a = PfaffianConnection::new(vec![x, y], vec![zero.clone(), zero.clone()])?;
        let b = a.gauge_transform(&t)?;
        let dx = Matrix::new(2, 2, vec![R::zero(), R::one(), R::zero(), R::zero()])?;
        assert_eq!(t.mul(&b.matrices()[0])?.add(&dx)?, zero);
        assert_eq!(t.mul(&b.matrices()[1])?.add(&dx.transpose()?)?, zero);
        let [u, v] = b.matrices() else { unreachable!() };
        assert_ne!(u.mul(v)?, v.mul(u)?);
        assert_eq!(b.curvature(0, 1)?, zero);
        assert_eq!(b.gauge_transform(&t.inverse()?)?, a);
        Ok(())
    }

    #[test]
    fn nonflat_commutator_has_column_sign_and_transforms_by_conjugation()
    -> Result<(), PfaffianError> {
        let x = Symbol::new("x");
        let t = Matrix::new(
            2,
            2,
            vec![R::one(), R::variable(x.clone()), R::zero(), R::one()],
        )?;
        let upper = Matrix::new(2, 2, vec![R::zero(), R::one(), R::zero(), R::zero()])?;
        let a = PfaffianConnection::new(
            vec![x, Symbol::new("y")],
            vec![upper.clone(), upper.transpose()?],
        )?;
        let f = a.curvature(0, 1)?;
        assert_eq!(
            f,
            Matrix::new(2, 2, vec![R::one().neg(), R::zero(), R::zero(), R::one()])?
        );
        assert_eq!(f.add(&a.curvature(1, 0)?)?, Matrix::zeros(2, 2)?);
        assert_eq!(t.mul(&a.gauge_transform(&t)?.curvature(0, 1)?)?, f.mul(&t)?);
        Ok(())
    }

    #[test]
    fn simultaneous_rational_path_preserves_spectators_and_rejects_poles()
    -> Result<(), PfaffianError> {
        // d(xy) on x = t², y = a/t is a dt, even when t reuses the first coordinate name.
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let t = R::variable(x.clone());
        let a = R::variable(Symbol::new("a"));
        let scalar = |f| Matrix::new(1, 1, vec![f]);
        let form = PfaffianConnection::new(
            vec![x.clone(), y.clone()],
            vec![scalar(R::variable(y))?, scalar(t.clone())?],
        )?;
        assert_eq!(form.pullback(&x, &[t.pow(2)?, a.div(&t)?])?, scalar(a)?);
        assert_eq!(form.pullback(&x, &[]), Err(PfaffianError::PathDimension));
        let pole = PfaffianConnection::new(vec![x.clone()], vec![scalar(t.reciprocal()?)?])?;
        assert!(pole.pullback(&x, &[R::zero()]).is_err());
        Ok(())
    }

    #[test]
    fn rejects_bad_coordinates_shapes_and_singular_gauges() -> Result<(), PfaffianError> {
        let x = Symbol::new("x");
        let m = Matrix::identity(2)?;
        assert_eq!(
            PfaffianConnection::new(vec![x.clone(); 2], vec![m.clone(); 2]),
            Err(PfaffianError::Parameters)
        );
        assert_eq!(
            PfaffianConnection::new(vec![x.clone()], vec![Matrix::zeros(1, 2)?]),
            Err(PfaffianError::Shape)
        );
        let system = PfaffianConnection::new(vec![x], vec![m])?;
        assert_eq!(system.curvature(0, 1), Err(PfaffianError::Direction(1)));
        assert_eq!(
            system.gauge_transform(&Matrix::zeros(2, 2)?),
            Err(PfaffianError::Matrix(RationalFunctionMatrixError::Singular))
        );
        Ok(())
    }
}
