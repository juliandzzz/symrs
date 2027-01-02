use std::cmp::Ordering;
use symrs_algebra::linear::{
    DenseMatrix,
    numeric::{self, PivotArithmetic},
};
use symrs_algebra::series::{SeriesError, frobenius::log_recurrence};

use super::{BoundarySeed, Complex64, FlowError, LaurentSeries};

/// Sheet of the local logarithm at the first step away from a singularity.
/// The argument is in `(-π, π]` before adding `2π * winding`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogBranch {
    winding: i32,
}

impl LogBranch {
    pub const fn new(winding: i32) -> Self {
        Self { winding }
    }

    pub const fn winding(self) -> i32 {
        self.winding
    }

    pub(super) fn logarithm(self, step: Complex64) -> Complex64 {
        let mut value = step.ln();
        if step.im == 0.0 && step.re < 0.0 {
            value.im = std::f64::consts::PI;
        }
        value.im += std::f64::consts::TAU * f64::from(self.winding);
        value
    }
}

/// Normalization for one logarithmic Frobenius mode.
///
/// At the start, `boundary.values()` specifies the vector coefficient of
/// `(rho - start)^exponent * log(rho - start)^0`, not a value at the pole.
/// The exponent starts at regulator power zero. The residue and this vector
/// determine the higher logarithmic coefficients at spatial degree zero.
#[derive(Clone, Debug, PartialEq)]
pub struct LogFrobeniusSeed {
    boundary: BoundarySeed,
    exponent: LaurentSeries,
    branch: LogBranch,
}

impl LogFrobeniusSeed {
    pub fn new(boundary: BoundarySeed, exponent: LaurentSeries, branch: LogBranch) -> Self {
        Self {
            boundary,
            exponent,
            branch,
        }
    }

    pub fn boundary(&self) -> &BoundarySeed {
        &self.boundary
    }

    pub fn exponent(&self) -> &LaurentSeries {
        &self.exponent
    }

    pub fn branch(&self) -> LogBranch {
        self.branch
    }
}

pub(super) trait FrobeniusNumber {
    type Scalar: Clone;

    fn zero(&self) -> Self::Scalar;
    fn integer(&self, value: usize) -> Result<Self::Scalar, FlowError>;
    fn add(&self, left: &Self::Scalar, right: &Self::Scalar) -> Result<Self::Scalar, FlowError>;
    fn sub(&self, left: &Self::Scalar, right: &Self::Scalar) -> Result<Self::Scalar, FlowError>;
    fn mul(&self, left: &Self::Scalar, right: &Self::Scalar) -> Result<Self::Scalar, FlowError>;
    fn div(&self, left: &Self::Scalar, right: &Self::Scalar) -> Result<Self::Scalar, FlowError>;
    fn conj(&self, value: &Self::Scalar) -> Result<Self::Scalar, FlowError>;
    fn norm_cmp(&self, left: &Self::Scalar, right: &Self::Scalar) -> Result<Ordering, FlowError>;
    fn vector_norm(&self, values: &[Self::Scalar]) -> Result<Self::Scalar, FlowError>;
    fn negligible(&self, value: &Self::Scalar, scale: &Self::Scalar) -> Result<bool, FlowError>;
    fn is_zero(&self, value: &Self::Scalar) -> bool;
    fn is_finite(&self, value: &Self::Scalar) -> bool;
}

pub(super) struct F64Frobenius {
    relative_zero: f64,
}

impl F64Frobenius {
    pub(super) const LOGARITHMIC: Self = Self {
        relative_zero: 128.0 * f64::EPSILON,
    };
    pub(super) const NONRESONANT: Self = Self {
        relative_zero: 32.0 * f64::EPSILON,
    };
}

impl FrobeniusNumber for F64Frobenius {
    type Scalar = Complex64;

    fn zero(&self) -> Complex64 {
        Complex64::ZERO
    }
    fn integer(&self, value: usize) -> Result<Complex64, FlowError> {
        Ok((value as f64).into())
    }
    fn add(&self, left: &Complex64, right: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*left + *right)
    }
    fn sub(&self, left: &Complex64, right: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*left - *right)
    }
    fn mul(&self, left: &Complex64, right: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*left * *right)
    }
    fn div(&self, left: &Complex64, right: &Complex64) -> Result<Complex64, FlowError> {
        // Scale the divisor before squaring to avoid overflow/underflow in a pivot.
        let scale = right.re.abs().max(right.im.abs());
        Ok((*left / scale) / (*right / scale))
    }
    fn conj(&self, value: &Complex64) -> Result<Complex64, FlowError> {
        Ok(Complex64::new(value.re, -value.im))
    }
    fn norm_cmp(&self, left: &Complex64, right: &Complex64) -> Result<Ordering, FlowError> {
        Ok(finite_norm(*left)?.total_cmp(&finite_norm(*right)?))
    }
    fn vector_norm(&self, values: &[Complex64]) -> Result<Complex64, FlowError> {
        let norm = values
            .iter()
            .fold(0.0_f64, |norm, value| norm.hypot(value.norm()));
        if !norm.is_finite() {
            return Err(FlowError::Numerical(
                "non-finite Frobenius vector norm".into(),
            ));
        }
        Ok(norm.into())
    }
    fn negligible(&self, value: &Complex64, scale: &Complex64) -> Result<bool, FlowError> {
        Ok(finite_norm(*value)? <= self.relative_zero * finite_norm(*scale)?)
    }
    fn is_zero(&self, value: &Complex64) -> bool {
        *value == Complex64::ZERO
    }
    fn is_finite(&self, value: &Complex64) -> bool {
        value.is_finite()
    }
}

fn finite_norm(value: Complex64) -> Result<f64, FlowError> {
    let norm = value.norm();
    if !norm.is_finite() {
        return Err(FlowError::Numerical(
            "non-finite Frobenius scalar norm".into(),
        ));
    }
    Ok(norm)
}

type LogPolynomial<S> = Vec<Vec<S>>;
/// Indexed by spatial degree, regulator degree, log degree and matrix row.
pub(super) type LogCoefficients<S> = Vec<Vec<LogPolynomial<S>>>;

pub(super) fn log_coefficients<N: FrobeniusNumber>(
    numeric: &N,
    jet: &[Vec<Vec<N::Scalar>>],
    seed: &[Vec<N::Scalar>],
    exponent: &[N::Scalar],
) -> Result<LogCoefficients<N::Scalar>, FlowError> {
    symrs_core::check_cancelled()?;
    let dim = seed[0].len();
    let mut shifted = jet.to_vec();
    for (residue, lambda) in shifted[0].iter_mut().zip(exponent) {
        for i in 0..dim {
            residue[i * dim + i] = numeric.sub(&residue[i * dim + i], lambda)?;
        }
    }
    if !shifted
        .iter()
        .flatten()
        .flatten()
        .all(|value| numeric.is_finite(value))
    {
        return Err(FlowError::Numerical(
            "non-finite logarithmic Frobenius connection".into(),
        ));
    }
    let residue_scale = largest(numeric, &jet[0][0], exponent[0].clone())?;
    let factor = |j| {
        let degree = numeric.integer(j)?;
        let scale = largest(
            numeric,
            std::slice::from_ref(&degree),
            residue_scale.clone(),
        )?;
        let zero = numeric.zero();
        let mut matrix: Vec<_> = shifted[0][0]
            .iter()
            .map(|value| numeric.sub(&zero, value))
            .collect::<Result<_, _>>()?;
        for i in 0..dim {
            matrix[i * dim + i] = numeric.add(&matrix[i * dim + i], &degree)?;
        }
        LogSystem::new(numeric, matrix, dim, &scale, j)
    };
    log_recurrence(
        &shifted,
        seed.len(),
        &vec![numeric.zero(); dim],
        |matrix| matrix.iter().any(|entry| !numeric.is_zero(entry)),
        factor,
        |matrix, vector, output| accumulate_product(numeric, matrix, vector, output),
        |system, j, e, mut forcing| {
            trim_zeros(numeric, &mut forcing);
            system.solve(numeric, forcing, (j == 0).then_some(seed[e].as_slice()))
        },
    )
    .map_err(|error| match error {
        SeriesError::Scalar(error) => error,
        SeriesError::Cancelled(reason) => FlowError::Cancelled(reason),
        SeriesError::Overflow => {
            FlowError::InvalidInput("oversized logarithmic Frobenius series".into())
        }
        _ => FlowError::Numerical(error.to_string()),
    })
}

enum LogSystem<S> {
    Ordinary(Lu<S>),
    Resonant {
        matrix: Vec<S>,
        image: Vec<Vec<S>>,
        restriction: Lu<S>,
        nilpotence: usize,
        scale: S,
    },
}

impl<S: Clone> LogSystem<S> {
    fn new<N: FrobeniusNumber<Scalar = S>>(
        numeric: &N,
        matrix: Vec<S>,
        dim: usize,
        scale: &S,
        spatial_degree: usize,
    ) -> Result<Self, FlowError> {
        if spatial_degree != 0
            && let Some(lu) = Lu::factor(numeric, matrix.clone(), dim, scale)?
        {
            return Ok(Self::Ordinary(lu));
        }
        let columns = (0..dim)
            .map(|i| (0..dim).map(|j| matrix[j * dim + i].clone()).collect())
            .collect();
        let mut image = numeric::orthonormal_image(
            &FrobeniusOps(numeric, Pivoting::Partial),
            columns,
            scale,
            |v| numeric.vector_norm(v),
            |a, b| inner_product(numeric, a, b),
        )?;
        if image.len() == dim {
            return Err(if spatial_degree == 0 {
                FlowError::InvalidInput(
                    "logarithmic Frobenius exponent is not a residue eigenvalue".into(),
                )
            } else {
                FlowError::Numerical(format!(
                    "indeterminate Frobenius rank at spatial degree {spatial_degree}"
                ))
            });
        }
        // Advance the image filtration without forming powers of M. At the
        // stable image W the induced map on the quotient is nilpotent.
        for nilpotence in 1..=dim {
            symrs_core::check_cancelled()?;
            let products: Vec<_> = image
                .iter()
                .map(|column| matrix_vector(numeric, &matrix, column))
                .collect::<Result<_, _>>()?;
            let compressed: Vec<Vec<S>> = products
                .iter()
                .map(|column| coordinates(numeric, &image, column))
                .collect::<Result<_, _>>()?;
            let next = numeric::orthonormal_image(
                &FrobeniusOps(numeric, Pivoting::Partial),
                compressed.clone(),
                scale,
                |v| numeric.vector_norm(v),
                |a, b| inner_product(numeric, a, b),
            )?;
            if next.len() == image.len() {
                let rank = image.len();
                let restricted = (0..rank)
                    .flat_map(|i| compressed.iter().map(move |column| column[i].clone()))
                    .collect();
                let unstable = || {
                    FlowError::Numerical(format!(
                        "unstable Frobenius image at spatial degree {spatial_degree}"
                    ))
                };
                for (product, coordinates) in products.into_iter().zip(&compressed) {
                    let residual = subtract_image(numeric, product, &image, coordinates)?;
                    if !numeric.negligible(&numeric.vector_norm(&residual)?, scale)? {
                        return Err(unstable());
                    }
                }
                let restriction =
                    Lu::factor(numeric, restricted, rank, scale)?.ok_or_else(unstable)?;
                return Ok(Self::Resonant {
                    matrix,
                    image,
                    restriction,
                    nilpotence,
                    scale: scale.clone(),
                });
            }
            image = next
                .iter()
                .map(|coordinates| lift(numeric, &image, coordinates, dim))
                .collect::<Result<_, _>>()?;
        }
        unreachable!("image rank must stabilize by the matrix dimension")
    }

    fn solve<N: FrobeniusNumber<Scalar = S>>(
        &self,
        numeric: &N,
        forcing: LogPolynomial<S>,
        seed: Option<&[S]>,
    ) -> Result<LogPolynomial<S>, FlowError> {
        if forcing.is_empty()
            && seed.is_none_or(|seed| seed.iter().all(|value| numeric.is_zero(value)))
        {
            return Ok(Vec::new());
        }
        let mut result = match self {
            Self::Ordinary(lu) => {
                let mut result = forcing;
                for power in (0..result.len()).rev() {
                    symrs_core::check_cancelled()?;
                    let (current, higher) = result.split_at_mut(power + 1);
                    if let Some(next) = higher.first() {
                        subtract_multiple(
                            numeric,
                            &mut current[power],
                            next,
                            &numeric.integer(power + 1)?,
                        )?;
                    }
                    lu.solve(numeric, &mut current[power])?;
                }
                result
            }
            Self::Resonant {
                matrix,
                image,
                restriction,
                nilpotence,
                scale,
            } => {
                let dim = matrix.len().isqrt();
                let zero = vec![numeric.zero(); dim];
                let project = |vector: Vec<S>| {
                    let coords = coordinates(numeric, image, &vector)?;
                    subtract_image(numeric, vector, image, &coords)
                };
                let mut result = vec![match seed {
                    Some(value) => project(value.to_vec())?,
                    None => zero.clone(),
                }];
                // The quotient constant specifies exactly the free generalized
                // eigenspace constant under the Fitting decomposition.
                let len = forcing.len().checked_add(*nilpotence).ok_or_else(|| {
                    FlowError::InvalidInput("oversized Frobenius logarithm".into())
                })?;
                for power in 0..len {
                    symrs_core::check_cancelled()?;
                    let product = matrix_vector(numeric, matrix, &result[power])?;
                    let input = forcing.get(power).unwrap_or(&zero);
                    let diff = input
                        .iter()
                        .zip(product)
                        .map(|(f, m)| numeric.sub(f, &m))
                        .collect::<Result<_, _>>()?;
                    let projected = project(diff)?;
                    if power + 1 < len {
                        let denom = numeric.integer(power + 1)?;
                        result.push(
                            projected
                                .iter()
                                .map(|value| numeric.div(value, &denom))
                                .collect::<Result<_, _>>()?,
                        );
                    } else {
                        let mut reference = numeric.zero();
                        for coefficient in &result {
                            let product_scale =
                                numeric.mul(scale, &numeric.vector_norm(coefficient)?)?;
                            reference =
                                largest(numeric, std::slice::from_ref(&product_scale), reference)?;
                        }
                        for coefficient in &forcing {
                            reference = largest(
                                numeric,
                                std::slice::from_ref(&numeric.vector_norm(coefficient)?),
                                reference,
                            )?;
                        }
                        if !numeric.negligible(&numeric.vector_norm(&projected)?, &reference)? {
                            return Err(FlowError::Numerical(
                                "Frobenius quotient recurrence did not terminate".into(),
                            ));
                        }
                    }
                }
                // Invert M on its stable image, solving highest log powers first.
                let mut higher = vec![numeric.zero(); image.len()];
                for (power, vector) in result.iter_mut().enumerate().rev() {
                    symrs_core::check_cancelled()?;
                    let product = matrix_vector(numeric, matrix, vector)?;
                    let input = forcing.get(power).unwrap_or(&zero);
                    let diff: Vec<_> = input
                        .iter()
                        .zip(product)
                        .map(|(f, m)| numeric.sub(f, &m))
                        .collect::<Result<_, _>>()?;
                    let mut current = coordinates(numeric, image, &diff)?;
                    subtract_multiple(
                        numeric,
                        &mut current,
                        &higher,
                        &numeric.integer(power + 1)?,
                    )?;
                    restriction.solve(numeric, &mut current)?;
                    for (value, contribution) in
                        vector.iter_mut().zip(lift(numeric, image, &current, dim)?)
                    {
                        *value = numeric.add(value, &contribution)?;
                    }
                    higher = current;
                }
                if let Some(seed) = seed {
                    let mut scale = largest(numeric, seed, numeric.zero())?;
                    for coefficient in &result {
                        scale = largest(numeric, coefficient, scale)?;
                    }
                    for (solved, given) in result[0].iter().zip(seed) {
                        if !numeric.negligible(&numeric.sub(solved, given)?, &scale)? {
                            return Err(FlowError::InvalidInput("logarithmic Frobenius seed has an incompatible constant at spatial degree zero".into()));
                        }
                    }
                    result[0].clone_from_slice(seed);
                }
                result
            }
        };
        if !result
            .iter()
            .flatten()
            .all(|value| numeric.is_finite(value))
        {
            return Err(FlowError::Numerical(
                "non-finite logarithmic Frobenius coefficients".into(),
            ));
        }
        trim_zeros(numeric, &mut result);
        Ok(result)
    }
}

/// The resonance test and its solves use the same arithmetic as the logarithmic
/// recurrence, including outward-rounded grid division and interval pivot tests.
pub(super) struct Lu<S>(numeric::Lu<DenseMatrix<S>>);

#[derive(Clone, Copy)]
pub(super) enum Pivoting {
    Partial,
    Diagonal,
}

impl<S> Lu<S> {
    pub(super) fn factor<N: FrobeniusNumber<Scalar = S>>(
        numeric: &N,
        entries: Vec<S>,
        dim: usize,
        scale: &S,
    ) -> Result<Option<Self>, FlowError> {
        Self::factor_with(numeric, entries, dim, scale, Pivoting::Partial)
    }

    pub(super) fn factor_with<N: FrobeniusNumber<Scalar = S>>(
        numeric: &N,
        entries: Vec<S>,
        dim: usize,
        scale: &S,
        pivoting: Pivoting,
    ) -> Result<Option<Self>, FlowError> {
        let ops = FrobeniusOps(numeric, pivoting);
        let matrix = DenseMatrix::new(dim, dim, entries).map_err(|_| ops.dimension_error())?;
        Ok(numeric::Lu::factor_with(&ops, matrix, scale)?.map(Self))
    }
    pub(super) fn solve<N: FrobeniusNumber<Scalar = S>>(
        &self,
        numeric: &N,
        rhs: &mut [S],
    ) -> Result<(), FlowError> {
        self.0
            .solve_with(&FrobeniusOps(numeric, Pivoting::Partial), rhs)
    }
}

struct FrobeniusOps<'a, N>(&'a N, Pivoting);

impl<N: FrobeniusNumber> FrobeniusOps<'_, N> {
    fn finite(&self, value: N::Scalar) -> Result<N::Scalar, FlowError> {
        if self.0.is_finite(&value) {
            Ok(value)
        } else {
            Err(FlowError::Numerical(
                "non-finite Frobenius factorization".into(),
            ))
        }
    }
}

impl<N: FrobeniusNumber> PivotArithmetic<N::Scalar> for FrobeniusOps<'_, N> {
    type Error = FlowError;
    fn dimension_error(&self) -> FlowError {
        FlowError::InvalidInput("invalid Frobenius matrix shape".into())
    }
    fn norm_cmp(&self, a: &N::Scalar, b: &N::Scalar) -> Result<Ordering, FlowError> {
        match self.1 {
            Pivoting::Partial => self.0.norm_cmp(a, b),
            Pivoting::Diagonal => Ok(Ordering::Equal),
        }
    }
    fn negligible(&self, pivot: &N::Scalar, scale: &N::Scalar) -> Result<bool, FlowError> {
        self.0.negligible(pivot, scale)
    }
    fn is_zero(&self, x: &N::Scalar) -> bool {
        self.0.is_zero(x)
    }
    fn divide(&self, a: &N::Scalar, b: &N::Scalar) -> Result<N::Scalar, FlowError> {
        self.finite(self.0.div(a, b)?)
    }
    fn subtract_product(
        &self,
        x: &N::Scalar,
        a: &N::Scalar,
        b: &N::Scalar,
    ) -> Result<N::Scalar, FlowError> {
        self.finite(self.0.sub(x, &self.0.mul(a, b)?)?)
    }
}

fn inner_product<N: FrobeniusNumber>(
    numeric: &N,
    left: &[N::Scalar],
    right: &[N::Scalar],
) -> Result<N::Scalar, FlowError> {
    left.iter()
        .zip(right)
        .try_fold(numeric.zero(), |sum, (a, b)| {
            numeric.add(&sum, &numeric.mul(&numeric.conj(a)?, b)?)
        })
}

fn coordinates<N: FrobeniusNumber>(
    numeric: &N,
    basis: &[Vec<N::Scalar>],
    vector: &[N::Scalar],
) -> Result<Vec<N::Scalar>, FlowError> {
    basis
        .iter()
        .map(|column| inner_product(numeric, column, vector))
        .collect()
}

fn lift<N: FrobeniusNumber>(
    numeric: &N,
    basis: &[Vec<N::Scalar>],
    coordinates: &[N::Scalar],
    dim: usize,
) -> Result<Vec<N::Scalar>, FlowError> {
    let mut result = vec![numeric.zero(); dim];
    for (column, factor) in basis.iter().zip(coordinates) {
        for (entry, value) in result.iter_mut().zip(column) {
            *entry = numeric.add(entry, &numeric.mul(value, factor)?)?;
        }
    }
    Ok(result)
}

fn subtract_image<N: FrobeniusNumber>(
    numeric: &N,
    mut vector: Vec<N::Scalar>,
    basis: &[Vec<N::Scalar>],
    coordinates: &[N::Scalar],
) -> Result<Vec<N::Scalar>, FlowError> {
    for (column, coord) in basis.iter().zip(coordinates) {
        subtract_multiple(numeric, &mut vector, column, coord)?;
    }
    Ok(vector)
}

fn subtract_multiple<N: FrobeniusNumber>(
    numeric: &N,
    vector: &mut [N::Scalar],
    source: &[N::Scalar],
    factor: &N::Scalar,
) -> Result<(), FlowError> {
    for (entry, value) in vector.iter_mut().zip(source) {
        *entry = numeric.sub(entry, &numeric.mul(value, factor)?)?;
    }
    Ok(())
}

fn accumulate_product<N: FrobeniusNumber>(
    numeric: &N,
    matrix: &[N::Scalar],
    vector: &[N::Scalar],
    output: &mut [N::Scalar],
) -> Result<(), FlowError> {
    for (entry, row) in output.iter_mut().zip(matrix.chunks_exact(vector.len())) {
        for (a, b) in row.iter().zip(vector) {
            if !numeric.is_zero(a) && !numeric.is_zero(b) {
                *entry = numeric.add(entry, &numeric.mul(a, b)?)?;
            }
        }
    }
    Ok(())
}

fn matrix_vector<N: FrobeniusNumber>(
    numeric: &N,
    matrix: &[N::Scalar],
    vector: &[N::Scalar],
) -> Result<Vec<N::Scalar>, FlowError> {
    let mut result = vec![numeric.zero(); vector.len()];
    accumulate_product(numeric, matrix, vector, &mut result)?;
    Ok(result)
}

fn trim_zeros<N: FrobeniusNumber>(numeric: &N, polynomial: &mut LogPolynomial<N::Scalar>) {
    while polynomial
        .last()
        .is_some_and(|vector| vector.iter().all(|value| numeric.is_zero(value)))
    {
        polynomial.pop();
    }
}

fn largest<N: FrobeniusNumber>(
    numeric: &N,
    values: &[N::Scalar],
    mut largest: N::Scalar,
) -> Result<N::Scalar, FlowError> {
    for value in values {
        if numeric.norm_cmp(value, &largest)?.is_gt() {
            largest = value.clone();
        }
    }
    Ok(largest)
}

#[cfg(test)]
mod tests {
    use super::{F64Frobenius, LogBranch, log_coefficients};
    use crate::flow::{Complex64, FlowError};

    fn numbers(values: &[f64]) -> Vec<Complex64> {
        values.iter().copied().map(Complex64::from).collect()
    }

    fn check_polynomial(actual: &[Vec<Complex64>], expected: &[&[f64]]) {
        assert_eq!(actual.len(), expected.len());
        for (coefficient, &expected) in actual.iter().zip(expected) {
            assert_eq!(coefficient.len(), expected.len());
            for (&value, &reference) in coefficient.iter().zip(expected) {
                assert!(
                    (value - reference.into()).norm() < 1e-13,
                    "{value:?} vs {reference}"
                );
            }
        }
    }

    #[test]
    fn repeated_exponent_generates_a_jordan_log_polynomial() {
        let jet = vec![vec![numbers(&[
            0.5, 2.0, 0.0, 0.0, 0.5, 3.0, 0.0, 0.0, 0.5,
        ])]];
        let seed = vec![numbers(&[0.0, 0.0, 1.0])];
        let coefficients =
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &numbers(&[0.5])).unwrap();
        check_polynomial(
            &coefficients[0][0],
            &[&[0.0, 0.0, 1.0], &[0.0, 3.0, 0.0], &[3.0, 0.0, 0.0]],
        );
    }

    #[test]
    fn complex_nonorthogonal_jordan_block_preserves_the_seed() {
        let i = Complex64::new(0.0, 1.0);
        let jet = vec![vec![vec![1.0.into(), i, i, (-1.0).into()]]];
        let seed = vec![numbers(&[0.0, 1.0])];
        let coefficients =
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &numbers(&[0.0])).unwrap();
        assert_eq!(coefficients[0][0][0], seed[0]);
        assert!((coefficients[0][0][1][0] - i).norm() < 1e-13);
        assert!((coefficients[0][0][1][1] + Complex64::ONE).norm() < 1e-13);
    }

    #[test]
    fn positive_resonance_uses_the_stable_image_for_the_constant() {
        let jet = vec![
            vec![numbers(&[0.0, 2.0, 0.0, 1.0])],
            vec![numbers(&[3.0, 0.0, 1.0, 0.0])],
        ];
        let coefficients = log_coefficients(
            &F64Frobenius::LOGARITHMIC,
            &jet,
            &[numbers(&[1.0, 0.0])],
            &numbers(&[0.0]),
        )
        .unwrap();
        check_polynomial(&coefficients[1][0], &[&[1.0, 0.0], &[2.0, 1.0]]);
    }

    #[test]
    fn two_positive_resonances_integrate_log_forcing_successively() {
        let jet = vec![
            vec![numbers(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0])],
            vec![numbers(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])],
            vec![numbers(&[0.0; 9])],
        ];
        let coefficients = log_coefficients(
            &F64Frobenius::LOGARITHMIC,
            &jet,
            &[numbers(&[1.0, 0.0, 0.0])],
            &numbers(&[0.0]),
        )
        .unwrap();
        check_polynomial(&coefficients[1][0], &[&[0.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
        check_polynomial(
            &coefficients[2][0],
            &[&[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], &[0.0, 0.0, 0.5]],
        );
    }

    #[test]
    fn regulator_forcing_constrains_the_leading_constant_in_the_stable_image() {
        let jet = vec![vec![
            numbers(&[0.0, 0.0, 0.0, 2.0]),
            numbers(&[1.0, 0.0, 3.0, 0.0]),
            numbers(&[0.0; 4]),
        ]];
        let mut seed = vec![
            numbers(&[1.0, 0.0]),
            numbers(&[0.0, -1.5]),
            numbers(&[0.0, -0.75]),
        ];
        let exponent = numbers(&[0.0; 3]);
        let coefficients =
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &exponent).unwrap();
        check_polynomial(&coefficients[0][1], &[&[0.0, -1.5], &[1.0, 0.0]]);
        check_polynomial(
            &coefficients[0][2],
            &[&[0.0, -0.75], &[0.0, -1.5], &[0.5, 0.0]],
        );
        seed[2][1] = Complex64::ZERO;
        assert!(matches!(
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &exponent),
            Err(FlowError::InvalidInput(_))
        ));
    }

    #[test]
    fn branch_cut_uses_positive_pi_for_both_real_signed_zeros() {
        for signed_zero in [0.0, -0.0] {
            let log = LogBranch::new(-1).logarithm(Complex64::new(-2.0, signed_zero));
            assert_eq!(log.re, 2.0_f64.ln());
            assert_eq!(log.im, -std::f64::consts::PI);
        }
    }

    #[test]
    fn rounded_repeated_residue_uses_the_logarithmic_branch() {
        let jet = vec![vec![numbers(&[0.1, 0.2, 0.0, 0.1 + f64::EPSILON])]];
        let seed = vec![numbers(&[0.0, 1.0])];
        let coefficients =
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &numbers(&[0.1])).unwrap();
        check_polynomial(&coefficients[0][0], &[&[0.0, 1.0], &[0.2, 0.0]]);
    }

    #[test]
    fn ordinary_shift_solves_nonconstant_log_forcing() {
        let jet = vec![
            vec![numbers(&[0.0, 1.0, 0.0, 0.0])],
            vec![numbers(&[1.0, 0.0, 0.0, 1.0])],
        ];
        let seed = vec![numbers(&[0.0, 1.0])];
        let coefficients =
            log_coefficients(&F64Frobenius::LOGARITHMIC, &jet, &seed, &numbers(&[0.0])).unwrap();
        check_polynomial(&coefficients[1][0], &[&[0.0, 1.0], &[1.0, 0.0]]);
    }

    #[test]
    fn lu_retains_lower_factors_across_row_swaps() {
        let numeric = F64Frobenius::NONRESONANT;
        let matrix = numbers(&[4.0, 2.0, 0.0, 1.0, 0.5, 1.0, 2.0, 2.0, 1.0]);
        let lu = super::Lu::factor(&numeric, matrix, 3, &4.0.into())
            .unwrap()
            .unwrap();
        let mut rhs = numbers(&[8.0, 5.0, 9.0]);
        lu.solve(&numeric, &mut rhs).unwrap();
        assert_eq!(rhs, numbers(&[1.0, 2.0, 3.0]));
    }
}
