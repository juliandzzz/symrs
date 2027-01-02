//! Fixed-regulator master transport by exact cyclic rows and certified Ore continuation.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::holonomic::analytic::{self, Point};
use symrs::math::DifferentialOreOperator;
use symrs::math::diffeq::{CyclicVectorError, CyclicVectorOperator};
use symrs_algebra::ball::ComplexBall;
use symrs_algebra::complex_exact::evaluate_exact_polynomial;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::{GaussianRational, RationalFunction, UniPolynomial};
use symrs_core::{Symbol, check_cancelled};

use super::elliptic::{EllipticError, PicardFuchsOperator};
use super::{
    DifferentialEquationSystem, FlowError, MultiParameterDifferentialEquation, ParameterPath,
    ThresholdPrescription,
};

impl PicardFuchsOperator {
    /// Continue a homogeneous period from ordinary initial derivatives, in
    /// increasing order. Vertices are exact; radii include truncation and input error.
    pub fn continue_certified(
        &self,
        path: &[Point],
        initial: &[ComplexBall],
        precision: BinaryPrecision,
    ) -> Result<Vec<ComplexBall>, FlowError> {
        Ok(analytic::continue_solution(
            &self.primitive_ore()?,
            path,
            initial,
            precision,
        )?)
    }

    /// Continue a regular-singular germ. Supply its free coefficients ordered
    /// by resonance then divided logarithm power as in [`analytic::continue_frobenius`].
    pub fn continue_frobenius_certified(
        &self,
        path: &[Point],
        exponent: &BigRational,
        coefficients: &[ComplexBall],
        precision: BinaryPrecision,
    ) -> Result<Vec<ComplexBall>, FlowError> {
        Ok(analytic::continue_frobenius(
            &self.primitive_ore()?,
            path,
            exponent,
            coefficients,
            precision,
        )?)
    }

    fn primitive_ore(&self) -> Result<DifferentialOreOperator, FlowError> {
        let coefficients = self.primitive_coefficients()?;
        let terms = coefficients.iter().enumerate().flat_map(|(j, poly)| {
            poly.coefficients()
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(move |(i, c)| (i, j, c.clone()))
        });
        Ok(DifferentialOreOperator::from_terms(terms)?)
    }
}

impl MultiParameterDifferentialEquation {
    /// Exact Pfaffian pullbacks followed by certified transport at fixed ε.
    /// Give threshold detours as explicit complex segments; no implicit change
    /// of contour or floating-point endpoint approximation is performed.
    pub fn continue_certified(
        &self,
        path: &ParameterPath,
        epsilon: &BigRational,
        initial: &[ComplexBall],
        precision: BinaryPrecision,
    ) -> Result<Vec<ComplexBall>, FlowError> {
        let interval = [
            Point::from(BigRational::zero()),
            Point::from(BigRational::one()),
        ];
        path.try_fold_segments(initial.to_vec(), |boundary, segment| {
            if segment.prescription() != ThresholdPrescription::Straight {
                return Err(FlowError::InvalidInput(
                    "certified continuation requires explicit threshold detours".into(),
                ));
            }
            self.pullback_along_segment(segment)?
                .continue_certified(&interval, epsilon, &boundary, precision)
        })
    }
}

impl DifferentialEquationSystem {
    /// Continue the full master vector at a fixed rational ε, not a Laurent
    /// truncation. Scalarization may introduce apparent poles; include ordinary
    /// waypoints around them. A singular or uncertifiable path is an error.
    pub fn continue_certified(
        &self,
        path: &[Point],
        epsilon: &BigRational,
        initial: &[ComplexBall],
        precision: BinaryPrecision,
    ) -> Result<Vec<ComplexBall>, FlowError> {
        check_cancelled()?;
        if initial.len() != self.dimension() || path.is_empty() {
            return Err(FlowError::InvalidInput(
                "expected a nonempty path and one boundary value per master".into(),
            ));
        }
        self.require_specialized()?;
        let matrix = self.specialized_rows(epsilon)?;
        let variable = self.parameter();
        let start = GaussianRational::new(path[0].re.clone(), path[0].im.clone())?;
        let mut propagators = HashMap::new();
        let mut result = Vec::with_capacity(initial.len());
        for (index, row) in matrix.iter().take(self.dimension()).enumerate() {
            check_cancelled()?;
            if row.is_empty() {
                result.push(initial[index].rounded(precision));
                continue;
            }
            if row.len() == 1
                && let Some(rate) = row.get(&index)
            {
                // Equal diagonal rates share a single certified propagator.
                let propagator = match propagators.entry(rate.clone()) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let op = PicardFuchsOperator::new(
                            variable.clone(),
                            [rate.neg(), RationalFunction::one()],
                        )?;
                        let values =
                            op.continue_certified(path, &[ComplexBall::one(precision)], precision)?;
                        entry.insert(values[0].clone())
                    }
                };
                result.push(propagator.mul(&initial[index]));
                continue;
            }
            let (op, jet) = cyclic_jet(&matrix, index, &variable, &start, initial, precision)?;
            result.push(op.continue_certified(path, &jet, precision)?[0].clone());
        }
        Ok(result)
    }

    fn specialized_rows(&self, epsilon: &BigRational) -> Result<Vec<Row>, FlowError> {
        let replacements = HashMap::from([(
            self.epsilon(),
            RationalFunction::from_rational(epsilon.clone()),
        )]);
        // On (Y, iY), a Gaussian matrix acts by [[Re, Im], [-Im, Re]].
        // A dependence over the real rational field then gives a real scalar operator.
        let n = self.dimension();
        let complex = self.imaginary_matrix().is_some();
        let mut matrix = vec![Row::new(); if complex { 2 * n } else { n }];
        for (i, (real, imaginary)) in self.entries_with_imaginary().enumerate() {
            check_cancelled()?;
            let (row, column) = (i / n, i % n);
            if !real.is_zero() {
                let value = real.substitute(&replacements)?;
                if !value.is_zero() {
                    if complex {
                        matrix[row + n].insert(column + n, value.clone());
                    }
                    matrix[row].insert(column, value);
                }
            }
            if let Some(im) = imaginary
                && !im.is_zero()
            {
                let value = im.substitute(&replacements)?;
                if !value.is_zero() {
                    matrix[row + n].insert(column, value.neg());
                    matrix[row].insert(column + n, value);
                }
            }
        }
        Ok(matrix)
    }
}

type Row = BTreeMap<usize, RationalFunction>;

fn cyclic_jet(
    matrix: &[Row],
    index: usize,
    variable: &Symbol,
    start: &GaussianRational,
    initial: &[ComplexBall],
    precision: BinaryPrecision,
) -> Result<(PicardFuchsOperator, Vec<ComplexBall>), FlowError> {
    let seed = Row::from([(index, RationalFunction::one())]);
    let projection =
        CyclicVectorOperator::from_sparse(matrix, variable, seed).map_err(|error| match error {
            CyclicVectorError::Cancelled(e) => FlowError::Cancelled(e),
            CyclicVectorError::Rational(e) => FlowError::Rational(e),
            CyclicVectorError::Elimination(e) => FlowError::CyclicRelation(e),
            other => FlowError::InvalidInput(other.to_string()),
        })?;
    let jet = projection
        .jet_rows()
        .iter()
        .map(|row| initial_derivative(row, initial, variable, start, precision))
        .collect::<Result<_, _>>()?;
    Ok((
        PicardFuchsOperator::new(variable.clone(), projection.coefficients())?,
        jet,
    ))
}

fn initial_derivative(
    row: &Row,
    initial: &[ComplexBall],
    variable: &Symbol,
    start: &GaussianRational,
    precision: BinaryPrecision,
) -> Result<ComplexBall, FlowError> {
    let evaluate = |poly| -> Result<_, FlowError> {
        let p = UniPolynomial::from_polynomial(poly, variable, usize::MAX)
            .map_err(EllipticError::from)?;
        Ok(evaluate_exact_polynomial(p.coefficients(), start)?)
    };
    let mut sum = ComplexBall::zero(precision);
    for (&column, value) in row {
        check_cancelled()?;
        let mut factor = evaluate(value.numerator())?.try_div(&evaluate(value.denominator())?)?;
        if column >= initial.len() {
            factor = &factor * &GaussianRational::imaginary_unit();
        }
        let ball =
            ComplexBall::from_rationals(factor.real_part(), factor.imaginary_part(), precision);
        sum = sum.add(&ball.mul(&initial[column % initial.len()]));
    }
    Ok(sum)
}

#[cfg(test)]
mod tests;
