use num_rational::BigRational;
use num_traits::{One, Zero};

use super::coordinates::{Coordinates, Exponents};
use super::place::PlaceCenter;
use crate::Expr;
use crate::curves::CurveError;
use crate::extension::{AlgExtElem, AlgebraicExtension, ExtensionError};
use crate::rational::univariate::UniPolynomial;

pub(super) struct LocalChart<'a> {
    equation: &'a Coordinates,
    center: &'a PlaceCenter,
    residue: UniPolynomial,
    slope: &'a BigRational,
    y_weight: usize,
}

impl<'a> LocalChart<'a> {
    pub(super) fn new(
        equation: &'a Coordinates,
        center: &'a PlaceCenter,
        residue: UniPolynomial,
        slope: &'a BigRational,
        y_weight: usize,
    ) -> Self {
        Self {
            equation,
            center,
            residue,
            slope,
            y_weight,
        }
    }

    pub(super) fn columns(
        &self,
        monomials: &[Exponents],
        degree: usize,
        order: usize,
    ) -> Result<Vec<Vec<AlgExtElem>>, CurveError> {
        let field = AlgebraicExtension::new(
            self.residue.coefficients().iter().cloned(),
            Expr::symbol("curve_residue"),
        )
        .map_err(|error| match error {
            ExtensionError::Cancelled(e) => e.into(),
            ExtensionError::ResourceLimit => CurveError::LimitExceeded("curve residue field"),
            _ => CurveError::Arithmetic("curve residue field"),
        })?;
        let jets = Jets { field, order };
        let [u, v] = jets
            .coordinates(self.equation, self.center)
            .map_err(jet_error)?;
        let infinity = matches!(self.center, PlaceCenter::Infinity);
        let x = if infinity {
            jets.constant(BigRational::one())
        } else {
            u.clone()
        };
        let x = jets.sub_scaled(x, &v, self.slope).map_err(jet_error)?;
        let max_x = monomials.iter().map(|[i, _]| *i).max().unwrap_or(0);
        let max_y = monomials.iter().map(|[_, j]| *j).max().unwrap_or(0);
        let xp = jets.powers(&x, max_x, order).map_err(jet_error)?;
        let yp = jets.powers(&v, max_y, order).map_err(jet_error)?;
        let up = jets
            .powers(&u, if infinity { degree } else { 0 }, order)
            .map_err(jet_error)?;
        monomials
            .iter()
            .map(|&[i, j]| {
                let value = jets.mul(&xp[i], &yp[j], order)?;
                if infinity {
                    jets.mul(&value, &up[degree - i - j * self.y_weight], order)
                } else {
                    Ok(value)
                }
            })
            .collect::<Result<_, _>>()
            .map_err(jet_error)
    }
}

pub(super) fn jet_error(error: ExtensionError) -> CurveError {
    match error {
        ExtensionError::Cancelled(e) => e.into(),
        ExtensionError::ResourceLimit => CurveError::LimitExceeded("curve local jet arithmetic"),
        _ => CurveError::Arithmetic("curve local jet arithmetic"),
    }
}

#[derive(Debug)]
struct Jets {
    field: AlgebraicExtension,
    order: usize,
}

impl Jets {
    fn coordinates(
        &self,
        equation: &Coordinates,
        center: &PlaceCenter,
    ) -> Result<[Vec<AlgExtElem>; 2], ExtensionError> {
        match center {
            PlaceCenter::Infinity => self.lift(equation, BigRational::zero()),
            PlaceCenter::Affine(u) => self.lift(equation, u.clone()),
            PlaceCenter::Node { u, y } => {
                let blown = equation.blow_up(u, y);
                let [_, tangent] = self.lift(&blown, BigRational::zero())?;
                let mut u = self.constant(u.clone());
                let mut v = self.constant(y.clone());
                if self.order > 1 {
                    u[1] = self.field.one();
                    v[1..].clone_from_slice(&tangent[..self.order - 1]);
                }
                Ok([u, v])
            }
        }
    }

    fn lift(
        &self,
        equation: &Coordinates,
        u0: BigRational,
    ) -> Result<[Vec<AlgExtElem>; 2], ExtensionError> {
        let mut u = self.constant(u0);
        let mut v = vec![self.field.zero(); self.order];
        v[0] = self.field.generator();
        if self.order == 1 {
            return Ok([u, v]);
        }
        let dv = self.evaluate(&equation.derivative(1), &u, &v, 1)?.remove(0);
        let solve_axis = usize::from(!dv.is_zero());
        let derivative = if solve_axis == 1 {
            dv
        } else {
            self.evaluate(&equation.derivative(0), &u, &v, 1)?.remove(0)
        };
        let correction = derivative.inverse()?.neg();
        if solve_axis == 1 {
            u[1] = self.field.one();
        } else {
            v[1] = self.field.one();
        }
        for n in 1..self.order {
            symrs_core::check_cancelled()?;
            let coefficient = self.evaluate(equation, &u, &v, n + 1)?[n].mul(&correction)?;
            if solve_axis == 1 {
                v[n] = coefficient;
            } else {
                u[n] = coefficient;
            }
        }
        Ok([u, v])
    }

    fn evaluate(
        &self,
        expression: &Coordinates,
        u: &[AlgExtElem],
        v: &[AlgExtElem],
        order: usize,
    ) -> Result<Vec<AlgExtElem>, ExtensionError> {
        let max_x = expression.terms().map(|([i, _], _)| i).max().unwrap_or(0);
        let max_y = expression.terms().map(|([_, j], _)| j).max().unwrap_or(0);
        let xp = self.powers(u, max_x, order)?;
        let yp = self.powers(v, max_y, order)?;
        let mut result = vec![self.field.zero(); order];
        for ([i, j], coefficient) in expression.terms() {
            let coefficient = self.field.from_rational(coefficient.clone());
            for (slot, term) in result.iter_mut().zip(self.mul(&xp[i], &yp[j], order)?) {
                if !term.is_zero() {
                    *slot = slot.add(&term.mul(&coefficient)?)?;
                }
            }
        }
        Ok(result)
    }

    fn constant(&self, value: BigRational) -> Vec<AlgExtElem> {
        let mut result = vec![self.field.zero(); self.order];
        result[0] = self.field.from_rational(value);
        result
    }

    fn sub_scaled(
        &self,
        mut a: Vec<AlgExtElem>,
        b: &[AlgExtElem],
        scalar: &BigRational,
    ) -> Result<Vec<AlgExtElem>, ExtensionError> {
        if !scalar.is_zero() {
            let scalar = self.field.from_rational(scalar.clone());
            for (a, b) in a.iter_mut().zip(b) {
                *a = a.sub(&b.mul(&scalar)?)?;
            }
        }
        Ok(a)
    }

    fn powers(
        &self,
        base: &[AlgExtElem],
        max: usize,
        order: usize,
    ) -> Result<Vec<Vec<AlgExtElem>>, ExtensionError> {
        let mut out = vec![self.constant(BigRational::one())];
        for i in 0..max {
            symrs_core::check_cancelled()?;
            out.push(self.mul(&out[i], base, order)?);
        }
        Ok(out)
    }

    fn mul(
        &self,
        a: &[AlgExtElem],
        b: &[AlgExtElem],
        order: usize,
    ) -> Result<Vec<AlgExtElem>, ExtensionError> {
        let mut result = vec![self.field.zero(); order];
        for (i, a) in a
            .iter()
            .take(order)
            .enumerate()
            .filter(|(_, a)| !a.is_zero())
        {
            symrs_core::check_cancelled()?;
            for (j, b) in b
                .iter()
                .take(order - i)
                .enumerate()
                .filter(|(_, b)| !b.is_zero())
            {
                result[i + j] = result[i + j].add(&a.mul(b)?)?;
            }
        }
        Ok(result)
    }
}
