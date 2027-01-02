//! Exact regular-singular differential equations in the Euler operator θ = t ∂t.
//! The triangular solve uses divided powers of log(t) so that differentiation
//! just shifts a row, even at multiple and integer-separated indicial roots.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::BTreeMap;
use symrs_core::{Cancelled, Symbol, check_cancelled};
use thiserror::Error;

use super::{SeriesError, TruncatedPowerSeries};
use crate::{
    AlgExtElem, AlgebraicExtension, ExtensionError, FactorizationError, FactorizationLimits,
    FactorizationOutcome, PolynomialConversionError, RationalFunction, UniPolynomial,
    factor_univariate_polynomial_with_limits,
};
use sealed::Row;

#[derive(Debug, Error)]
pub enum FrobeniusError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
    #[error(transparent)]
    RationalFunction(#[from] crate::RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialConversionError),
    #[error("a nonzero leading derivative of positive order is required")]
    InvalidOrder,
    #[error("the point is irregular or the transformed source has a pole")]
    IrregularPoint,
    #[error("failed to factor the indicial polynomial")]
    IndicialFactorization,
    #[error("the indicial polynomial does not split over the rationals")]
    IrrationalExponent,
    #[error("not an indicial root")]
    InvalidRoot,
    #[error("incompatible analytic data at degree {0}")]
    Resonance(usize),
    #[error("Frobenius precision or storage exceeded for {0}")]
    LimitExceeded(&'static str),
}

impl From<std::convert::Infallible> for FrobeniusError {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

type Result<T> = std::result::Result<T, FrobeniusError>;

/// Exact coefficients in Q, a number field or a rational function field over Q.
pub trait Coefficient: sealed::Sealed + crate::extension::RationalEmbedding {}

impl Coefficient for BigRational {}
impl Coefficient for AlgExtElem {}
impl Coefficient for RationalFunction {}

impl crate::extension::RationalEmbedding for RationalFunction {
    fn lift_rational(&self, value: BigRational) -> Self {
        Self::from_rational(value)
    }
}

/// The regular and logarithmic rows multiplying a fixed power of t.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrobeniusSeries<C = BigRational, E = BigRational> {
    exponent: E,
    regular: TruncatedPowerSeries<C>,
    logs: Vec<Vec<C>>,
}
impl<C, E> FrobeniusSeries<C, E> {
    pub fn exponent(&self) -> &E {
        &self.exponent
    }
    /// Log-independent coefficients in ascending degree.
    pub fn coefficients(&self) -> &[C] {
        self.regular.coefficients()
    }
    /// Row j is the coefficient of log(t)^(j+1), *without* a divided-power factor.
    pub fn log_coefficients(&self) -> &[Vec<C>] {
        &self.logs
    }
}

/// `P₀(θ) + ∑_{j>0} tʲ Pⱼ(θ)` after clearing denominators and dividing by the
/// leading derivative’s lowest t-power. Polynomials are in ascending degree.
pub struct EulerEquation<C> {
    indicial: Vec<C>,
    tail: Vec<(usize, Vec<C>)>,
    source: Vec<C>,
    order: usize,
}

impl EulerEquation<BigRational> {
    /// Return (c, d) for the quadratic indicial roots c ± √d.
    pub fn quadratic_roots(&self) -> Result<(BigRational, BigRational)> {
        let [a, b, c] = self.indicial.as_slice() else {
            return Err(FrobeniusError::InvalidOrder);
        };
        let center = -b / (c + c);
        let gap_squared = &center * &center - a / c;
        Ok((center, gap_squared))
    }

    /// Embed the coefficient grid in the field containing the indicial roots.
    pub fn in_extension(&self, field: &AlgebraicExtension) -> Result<EulerEquation<AlgExtElem>> {
        let lift = |row: &[BigRational]| -> Result<Vec<AlgExtElem>> {
            check_cancelled()?;
            Ok(row.iter().map(|x| field.from_rational(x.clone())).collect())
        };
        Ok(EulerEquation {
            indicial: lift(&self.indicial)?,
            tail: self
                .tail
                .iter()
                .map(|(n, row)| Ok((*n, lift(row)?)))
                .collect::<Result<_>>()?,
            source: lift(&self.source)?,
            order: self.order,
        })
    }
}

impl<C: Coefficient> EulerEquation<C> {
    /// Rows are ascending ordinary derivative coefficients, each in ascending
    /// polynomial degree. Retain shifts through inclusive `order`. At infinity
    /// use t = 1/s, a zero center and no inhomogeneous source.
    pub fn from_polynomials(
        polynomials: &[impl AsRef<[C]>],
        center: &C,
        infinity: bool,
        source: Option<&[C]>,
        order: usize,
    ) -> Result<Self> {
        check_cancelled()?;
        let rank = polynomials
            .len()
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or(FrobeniusError::InvalidOrder)?;
        if infinity && (!center.vanishes() || source.is_some()) {
            return Err(FrobeniusError::IrregularPoint);
        }
        let leading = polynomials[rank].as_ref();
        let degree = leading
            .iter()
            .rposition(|c| !c.vanishes())
            .ok_or(FrobeniusError::InvalidOrder)?;
        let lowest = if infinity {
            rank as i128 - degree as i128
        } else {
            valuation(leading, center)? as i128 - rank as i128
        };
        let sign = if infinity { -1 } else { 1 };
        let zero = center.lift_rational(BigRational::zero());
        let mut terms = BTreeMap::<usize, Vec<C>>::new();
        let mut falling = UniPolynomial::one();
        for (k, polynomial) in polynomials.iter().enumerate() {
            check_cancelled()?;
            let polynomial = polynomial.as_ref();
            // s^j ∂s^k becomes t^(k-j) (-θ) falling k at infinity.
            let last = if infinity {
                polynomial.len() as i128
            } else {
                lowest + k as i128 + order as i128
            };
            for (j, a) in translated_support(polynomial, center, last)? {
                check_cancelled()?;
                let power = i128::from(sign) * (j as i128 - k as i128);
                let shift =
                    usize::try_from(power - lowest).map_err(|_| FrobeniusError::IrregularPoint)?;
                if shift > order {
                    continue;
                }
                let row = terms.entry(shift).or_default();
                row.resize(k + 1, zero.clone());
                for (value, factor) in row.iter_mut().zip(falling.coefficients()) {
                    *value = value.plus(&a.times(&center.lift_rational(factor.clone()))?)?;
                }
            }
            falling *= UniPolynomial::from_coefficients([
                -index(k),
                BigRational::from_integer(sign.into()),
            ]);
        }
        let indicial = terms.remove(&0).ok_or(FrobeniusError::InvalidOrder)?;
        let source = match source {
            Some(poly) if !poly.is_empty() => shift_source(poly, center, lowest, order)?,
            _ => Vec::new(),
        };
        Ok(Self {
            indicial,
            tail: terms.into_iter().collect(),
            source,
            order,
        })
    }

    /// Unscaled indicial coefficients, in ascending degree.
    pub fn indicial(&self) -> &[C] {
        &self.indicial
    }

    /// Monic indicial coefficients, in ascending degree.
    pub fn monic_indicial(&self) -> Result<Vec<C>> {
        let leading = self.indicial.last().expect("positive degree");
        self.indicial.iter().map(|a| a.over(leading)).collect()
    }

    /// All homogeneous branches, sorted by rational exponent and then log degree.
    pub fn basis(&self, variable: &Symbol) -> Result<Vec<FrobeniusSeries<C>>> {
        let precision = self
            .order
            .checked_add(1)
            .ok_or(FrobeniusError::LimitExceeded("series order"))?;
        let mut solutions = buffer(self.indicial.len() - 1)?;
        for (root, multiplicity) in self.roots(variable)? {
            let exponent = self.indicial[0].lift_rational(root.clone());
            solutions.extend(self.solve_root(&exponent, &root, multiplicity, precision)?);
        }
        Ok(solutions)
    }

    /// Homogeneous branches at one specified root, with `precision` terms per row.
    pub fn branches(&self, exponent: &C, precision: usize) -> Result<Vec<FrobeniusSeries<C, C>>> {
        if precision == 0 || precision - 1 > self.order {
            return Err(FrobeniusError::LimitExceeded("series order"));
        }
        let pivot = jet(exponent, self.indicial.len(), self.indicial.iter().cloned())?;
        let multiplicity = pivot
            .iter()
            .position(|a| !a.vanishes())
            .filter(|&m| m > 0)
            .ok_or(FrobeniusError::InvalidRoot)?;
        self.solve_root(exponent, exponent, multiplicity, precision)
    }

    /// Solve the inhomogeneous equation without logarithms, setting free coefficients to zero.
    pub fn analytic(&self, constant: C) -> Result<FrobeniusSeries<C>> {
        let order = self.order;
        let zero = self.indicial[0].lift_rational(BigRational::zero());
        let source = |n| self.source.get(n).unwrap_or(&zero);
        if self.indicial[0].times(&constant)? != *source(0) {
            return Err(FrobeniusError::Resonance(0));
        }
        let mut coefficients = buffer(
            order
                .checked_add(1)
                .ok_or(FrobeniusError::LimitExceeded("series order"))?,
        )?;
        coefficients.push(constant);
        for n in 1..=order {
            check_cancelled()?;
            let mut rhs = source(n).clone();
            for (shift, p) in self.tail.iter().take_while(|(shift, _)| *shift <= n) {
                let value = evaluate(p, &zero.lift_rational(index(n - shift)))?;
                rhs = rhs.minus(&value.times(&coefficients[n - shift])?)?;
            }
            let pivot = evaluate(&self.indicial, &zero.lift_rational(index(n)))?;
            if !pivot.vanishes() {
                coefficients.push(rhs.over(&pivot)?);
            } else if rhs.vanishes() {
                coefficients.push(zero.clone());
            } else {
                return Err(FrobeniusError::Resonance(n));
            }
        }
        Ok(FrobeniusSeries {
            exponent: BigRational::zero(),
            regular: TruncatedPowerSeries::new(coefficients),
            logs: Vec::new(),
        })
    }

    /// Rational roots and multiplicities of the indicial equation.
    pub fn roots(&self, variable: &Symbol) -> Result<Vec<(BigRational, usize)>> {
        // All exponents can be rational only if the *monic* polynomial is in Q[ρ].
        let coefficients = self
            .monic_indicial()?
            .iter()
            .map(|c| c.rational())
            .collect::<Option<Vec<_>>>()
            .ok_or(FrobeniusError::IrrationalExponent)?;
        let polynomial = UniPolynomial::from_coefficients(coefficients);
        let degree = self.indicial.len() - 1;
        if polynomial.coefficients()[..degree]
            .iter()
            .all(Zero::is_zero)
        {
            return Ok(vec![(BigRational::zero(), degree)]);
        }
        let result = factor_univariate_polynomial_with_limits(
            &polynomial.to_polynomial(variable),
            FactorizationLimits::unbounded(),
        )
        .map_err(|error| match error {
            FactorizationError::Cancelled(reason) => FrobeniusError::Cancelled(reason),
            _ => FrobeniusError::IndicialFactorization,
        })?;
        let FactorizationOutcome::Complete(factors) = result else {
            return Err(FrobeniusError::LimitExceeded("indicial factorization"));
        };
        let mut roots = Vec::new();
        for factor in factors.factors() {
            check_cancelled()?;
            let p = UniPolynomial::from_polynomial(factor.polynomial(), variable, degree)?;
            if p.degree() != Some(1) {
                return Err(FrobeniusError::IrrationalExponent);
            }
            roots.push((
                -p.coefficient(0),
                usize::try_from(factor.multiplicity())
                    .map_err(|_| FrobeniusError::LimitExceeded("root multiplicity"))?,
            ));
        }
        roots.sort_unstable();
        Ok(roots)
    }

    /// Use the divided powers log(t)^j/j!, so D=∂/∂log(t) shifts rows down.
    /// For an m-fold root it suffices to solve with initial log power m−1:
    /// successive applications of D recover the other independent solutions.
    fn solve_root<E: Clone>(
        &self,
        exponent: &C,
        base: &E,
        multiplicity: usize,
        precision: usize,
    ) -> Result<Vec<FrobeniusSeries<C, E>>> {
        let zero = self.indicial[0].lift_rational(BigRational::zero());
        let mut rows = buffer(multiplicity)?;
        extend_rows(&mut rows, multiplicity, precision, &zero)?;
        rows[multiplicity - 1][0] = zero.lift_rational(BigRational::one());
        for n in 1..precision {
            check_cancelled()?;
            let point = exponent.plus(&zero.lift_rational(index(n)))?;
            let mut rhs = vec![C::Row::from(zero.clone()); rows.len()];
            for (shift, p) in self.tail.iter().take_while(|(shift, _)| *shift <= n) {
                let point = exponent.plus(&zero.lift_rational(index(n - shift)))?;
                let values = jet(&point, rows.len(), p.iter().cloned())?;
                for (j, row) in rows.iter().enumerate() {
                    let coefficient = &row[n - shift];
                    if !coefficient.vanishes() {
                        for (k, value) in values.iter().take(j + 1).enumerate() {
                            rhs[j - k].subtract_product(value, coefficient)?;
                        }
                    }
                }
            }
            let mut pivot = jet(&point, rows.len(), self.indicial.iter().cloned())?;
            if pivot[0].vanishes() {
                // At a positive resonance P₀(ρ+n+D)=D^h Q(D). Invert Q and
                // integrate h times with zero free constants.
                pivot = jet(&point, self.indicial.len(), self.indicial.iter().cloned())?;
            }
            let offset = pivot
                .iter()
                .position(|a| !a.vanishes())
                .expect("nonzero indicial polynomial");
            let divisor = &pivot[offset..];
            for j in (0..rhs.len()).rev() {
                if rhs[j].has_zero_residual() {
                    continue;
                }
                let value = rhs[j].solve(&divisor[0])?;
                for (k, weight) in divisor.iter().enumerate().take(j + 1).skip(1) {
                    rhs[j - k].subtract_product(weight, &value)?;
                }
                let count = j
                    .checked_add(offset)
                    .and_then(|n| n.checked_add(1))
                    .ok_or(FrobeniusError::LimitExceeded("log degree"))?;
                extend_rows(&mut rows, count, precision, &zero)?;
                rows[j + offset][n] = value;
            }
        }
        // Extract the highest-log solution first, moving each constant row out
        // once no lower index can still need that row as a logarithmic term.
        let mut solutions = buffer(multiplicity)?;
        for start in 0..multiplicity {
            check_cancelled()?;
            let mut factorial = BigRational::one();
            let mut logs = buffer(rows.len() - start - 1)?;
            for (i, row) in rows[start + 1..].iter().enumerate() {
                factorial *= index(i + 1);
                let mut log = buffer(row.len())?;
                if factorial.is_one() {
                    log.extend_from_slice(row);
                } else {
                    let scale = zero.lift_rational(factorial.recip());
                    for a in row {
                        log.push(a.times(&scale)?);
                    }
                }
                logs.push(log);
            }
            solutions.push(FrobeniusSeries {
                exponent: base.clone(),
                regular: TruncatedPowerSeries::new(std::mem::take(&mut rows[start])),
                logs,
            });
        }
        solutions.reverse();
        Ok(solutions)
    }
}

fn evaluate<C: Coefficient>(polynomial: &[C], point: &C) -> Result<C> {
    polynomial.iter().rev().try_fold(
        point.lift_rational(BigRational::zero()),
        |value, coefficient| value.times(point)?.plus(coefficient),
    )
}

fn extend_rows<C: Coefficient>(
    rows: &mut Vec<Vec<C>>,
    count: usize,
    width: usize,
    zero: &C,
) -> Result<()> {
    if count <= rows.len() {
        return Ok(());
    }
    rows.try_reserve(count - rows.len())
        .map_err(|_| FrobeniusError::LimitExceeded("Frobenius coefficient rows"))?;
    while rows.len() < count {
        check_cancelled()?;
        let mut row = buffer(width)?;
        row.resize(width, zero.clone());
        rows.push(row);
    }
    Ok(())
}

/// The first nonzero translated coefficient fixes the shift. Grow the jet only
/// when exceptional multiplicity requires it, not to the polynomial’s degree.
fn valuation<C: Coefficient>(polynomial: &[C], center: &C) -> Result<usize> {
    if center.vanishes() {
        return Ok(polynomial
            .iter()
            .position(|a| !a.vanishes())
            .expect("nonzero leading derivative"));
    }
    let mut count = 1;
    loop {
        let values = jet(center, count, polynomial.iter().cloned())?;
        if let Some(v) = values.iter().position(|a| !a.vanishes()) {
            return Ok(v);
        }
        // A nonzero degree-d polynomial has valuation at most d.
        count = count
            .checked_mul(2)
            .ok_or(FrobeniusError::LimitExceeded("translation degree"))?;
    }
}

fn shift_source<C: Coefficient>(
    poly: &[C],
    center: &C,
    lowest: i128,
    order: usize,
) -> Result<Vec<C>> {
    let mut source = Vec::new();
    for (j, coefficient) in translated_support(poly, center, lowest + order as i128)? {
        let n = usize::try_from(j as i128 - lowest).map_err(|_| FrobeniusError::IrregularPoint)?;
        source
            .try_reserve(
                n.checked_add(1)
                    .ok_or(FrobeniusError::LimitExceeded("series storage"))?
                    - source.len(),
            )
            .map_err(|_| FrobeniusError::LimitExceeded("series storage"))?;
        source.resize(n, center.lift_rational(BigRational::zero()));
        source.push(coefficient);
    }
    Ok(source)
}

fn translated_support<C: Coefficient>(
    poly: &[C],
    center: &C,
    last: i128,
) -> Result<Vec<(usize, C)>> {
    if last < 0 || poly.is_empty() {
        return Ok(Vec::new());
    }
    let count = (last + 1).min(poly.len() as i128) as usize;
    // Neither zero nor infinity requires a Taylor shift. Clone only the sparse support.
    if center.vanishes() {
        return Ok(poly[..count]
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.vanishes())
            .map(|(j, a)| (j, a.clone()))
            .collect());
    }
    let values = jet(center, count, poly.iter().cloned())?;
    Ok(values
        .into_iter()
        .enumerate()
        .filter(|(_, value)| !value.vanishes())
        .collect())
}

/// First count coefficients of P(center + D), by truncated Horner evaluation.
fn jet<C: Coefficient>(
    center: &C,
    count: usize,
    coefficients: impl DoubleEndedIterator<Item = C> + ExactSizeIterator,
) -> Result<Vec<C>> {
    let mut jet = buffer(count.min(coefficients.len()))?;
    for coefficient in coefficients.rev() {
        check_cancelled()?;
        if jet.len() < count {
            jet.push(center.lift_rational(BigRational::zero()));
        }
        for j in (1..jet.len()).rev() {
            jet[j] = jet[j].times(center)?.plus(&jet[j - 1])?;
        }
        jet[0] = jet[0].times(center)?.plus(&coefficient)?;
    }
    Ok(jet)
}

fn buffer<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| FrobeniusError::LimitExceeded("series storage"))?;
    Ok(values)
}

fn index(n: usize) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}

mod sealed {
    use super::{AlgExtElem, BigInt, BigRational, RationalFunction, Result, Zero};
    /// The center determines the embedding of Q. Keep the rational row accumulator
    /// separate so a long rational recurrence never pays for extension arithmetic.
    pub trait Sealed:
        Clone + Eq + crate::linear::FieldContext<Self, Error: Into<super::FrobeniusError>>
    {
        type Row: Row<Self> + From<Self>;
        fn rational(&self) -> Option<BigRational>;
        fn vanishes(&self) -> bool {
            self.is_zero(self)
        }
        fn plus(&self, other: &Self) -> Result<Self> {
            self.add(self, other).map_err(Into::into)
        }
        fn minus(&self, other: &Self) -> Result<Self> {
            self.sub(self, other).map_err(Into::into)
        }
        fn times(&self, other: &Self) -> Result<Self> {
            self.mul(self, other).map_err(Into::into)
        }
        fn over(&self, divisor: &Self) -> Result<Self>;
    }

    pub trait Row<C>: Clone {
        fn has_zero_residual(&self) -> bool;
        fn subtract_product(&mut self, a: &C, b: &C) -> Result<()>;
        fn solve(&self, pivot: &C) -> Result<C>;
    }

    impl Sealed for BigRational {
        type Row = EquationRow;
        fn rational(&self) -> Option<Self> {
            Some(self.clone())
        }
        fn over(&self, divisor: &Self) -> Result<Self> {
            Ok(self / divisor)
        }
    }

    impl From<BigRational> for EquationRow {
        fn from(value: BigRational) -> Self {
            let (numerator, denominator) = value.into_raw();
            Self {
                numerator,
                denominator,
            }
        }
    }

    impl Sealed for AlgExtElem {
        type Row = Self;
        fn rational(&self) -> Option<BigRational> {
            self.as_rational()
        }
        fn over(&self, divisor: &Self) -> Result<Self> {
            Ok(self.div(divisor)?)
        }
    }

    impl Sealed for RationalFunction {
        type Row = Self;
        fn rational(&self) -> Option<BigRational> {
            self.as_rational()
        }
        fn over(&self, divisor: &Self) -> Result<Self> {
            Ok(self.div(divisor)?)
        }
    }

    impl<C: Sealed<Row = C>> Row<C> for C {
        fn has_zero_residual(&self) -> bool {
            self.vanishes()
        }

        fn subtract_product(&mut self, a: &Self, b: &Self) -> Result<()> {
            *self = self.minus(&a.times(b)?)?;
            Ok(())
        }

        fn solve(&self, pivot: &Self) -> Result<Self> {
            self.over(pivot)
        }
    }

    /// Accumulate one row at a common denominator. Normalizing every product and
    /// partial sum repeatedly computes a large numerator/denominator GCD, even
    /// though only the final quotient is needed at the next degree.
    #[derive(Clone)]
    pub struct EquationRow {
        numerator: BigInt,
        denominator: BigInt,
    }

    impl Row<BigRational> for EquationRow {
        fn has_zero_residual(&self) -> bool {
            self.numerator.is_zero()
        }

        fn subtract_product(&mut self, a: &BigRational, b: &BigRational) -> Result<()> {
            if a.is_zero() || b.is_zero() {
                return Ok(());
            }
            let number = a.numer() * b.numer();
            let denominator = a.denom() * b.denom();
            if self.numerator.is_zero() {
                self.numerator = -number;
                self.denominator = denominator;
            } else if self.denominator == denominator {
                self.numerator -= number;
            } else if (&self.denominator % &denominator).is_zero() {
                self.numerator -= number * (&self.denominator / denominator);
            } else if (&denominator % &self.denominator).is_zero() {
                self.numerator *= &denominator / &self.denominator;
                self.numerator -= number;
                self.denominator = denominator;
            } else {
                // Reduce the denominator ratio to get the two LCM multipliers.
                let (right, left) =
                    BigRational::new(self.denominator.clone(), denominator).into_raw();
                self.numerator *= &left;
                self.numerator -= number * right;
                self.denominator *= left;
            }
            Ok(())
        }

        fn solve(&self, pivot: &BigRational) -> Result<BigRational> {
            Ok(BigRational::new(
                &self.numerator * pivot.denom(),
                &self.denominator * pivot.numer(),
            ))
        }
    }
}

/// Solve a bivariate logarithmic recurrence in increasing (spatial, parameter)
/// degree. The caller factors the shifted residue once per spatial degree,
/// applies each nonzero connection term to a known vector and solves the
/// resulting log polynomial. The (0,0) term belongs only to the factorization.
pub fn log_recurrence<M, V, S, E>(
    jet: &[Vec<M>],
    parameter_count: usize,
    zero: &V,
    nonzero: impl Fn(&M) -> bool,
    factor: impl Fn(usize) -> std::result::Result<S, E>,
    accumulate: impl Fn(&M, &V, &mut V) -> std::result::Result<(), E>,
    solve: impl Fn(&S, usize, usize, Vec<V>) -> std::result::Result<Vec<V>, E>,
) -> std::result::Result<Vec<Vec<Vec<V>>>, SeriesError<E>>
where
    V: Clone,
{
    check_cancelled().map_err(SeriesError::Cancelled)?;
    let mut terms = Vec::new();
    for (j, matrices) in jet.iter().enumerate() {
        check_cancelled().map_err(SeriesError::Cancelled)?;
        for (k, matrix) in matrices.iter().take(parameter_count).enumerate() {
            if (j != 0 || k != 0) && nonzero(matrix) {
                terms.try_reserve(1).map_err(|_| SeriesError::Overflow)?;
                terms.push((j, k, matrix));
            }
        }
    }
    let mut coefficients: Vec<Vec<Vec<V>>> = Vec::new();
    coefficients
        .try_reserve_exact(jet.len())
        .map_err(|_| SeriesError::Overflow)?;
    for j in 0..jet.len() {
        check_cancelled().map_err(SeriesError::Cancelled)?;
        let system = factor(j).map_err(SeriesError::Scalar)?;
        let mut row = Vec::new();
        row.try_reserve_exact(parameter_count)
            .map_err(|_| SeriesError::Overflow)?;
        coefficients.push(row);
        for e in 0..parameter_count {
            check_cancelled().map_err(SeriesError::Cancelled)?;
            let mut forcing = Vec::new();
            for &(a, b, matrix) in terms.iter().take_while(|(a, _, _)| *a <= j) {
                if b > e {
                    continue;
                }
                for (p, vector) in coefficients[j - a][e - b].iter().enumerate() {
                    if p == forcing.len() {
                        forcing.push(zero.clone());
                    }
                    accumulate(matrix, vector, &mut forcing[p]).map_err(SeriesError::Scalar)?;
                }
            }
            coefficients[j].push(solve(&system, j, e, forcing).map_err(SeriesError::Scalar)?);
        }
    }
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    #[test]
    fn resonant_log_and_analytic_obstruction_agree() -> Result<()> {
        // t y″ + y = 0, roots 0 and 1. The lower solution starts 1 − t log t.
        let equation = EulerEquation::from_polynomials(
            &[vec![q(1)], vec![], vec![q(0), q(1)]],
            &q(0),
            false,
            None,
            3,
        )?;
        let solutions = equation.basis(&Symbol::new("t"))?;
        assert_eq!(solutions.len(), 2);
        let low = &solutions[0];
        let high = &solutions[1];
        assert_eq!(low.coefficients()[..2], [q(1), q(0)]);
        assert_eq!(
            low.log_coefficients()[0][1..],
            high.coefficients()[..3]
                .iter()
                .map(|x| -x)
                .collect::<Vec<_>>()
        );
        assert!(matches!(
            equation.analytic(q(1)),
            Err(FrobeniusError::Resonance(1))
        ));
        assert!(matches!(
            equation.branches(&q(2), 2),
            Err(FrobeniusError::InvalidRoot)
        ));
        assert!(matches!(
            equation.branches(&q(0), 5),
            Err(FrobeniusError::LimitExceeded(_))
        ));
        Ok(())
    }

    #[test]
    fn rational_function_coefficients_preserve_parameters_in_pivots_and_exponents() -> Result<()> {
        let m = RationalFunction::variable(Symbol::new("m"));
        let zero = RationalFunction::zero();
        let one = RationalFunction::one();
        // (m θ − t)y = 0 has solution exp(t/m).
        let equation = EulerEquation::from_polynomials(
            &[vec![zero.clone(), one.neg()], vec![zero.clone(), m.clone()]],
            &zero,
            false,
            None,
            6,
        )?;
        let basis = equation.basis(&Symbol::new("t"))?;
        assert_eq!(basis.len(), 1);
        assert_eq!(basis[0], equation.analytic(one.clone())?);
        let mut scale = one.clone();
        for (n, coefficient) in basis[0].coefficients().iter().enumerate() {
            assert_eq!(coefficient.mul(&scale)?, one);
            scale = scale
                .mul(&m)?
                .mul(&RationalFunction::from_rational(index(n + 1)))?;
        }
        // (θ − m − t)y = 0 instead needs the specified exponent m.
        let shifted = EulerEquation::from_polynomials(
            &[vec![m.neg(), one.neg()], vec![zero.clone(), one]],
            &zero,
            false,
            None,
            3,
        )?;
        assert!(matches!(
            shifted.roots(&Symbol::new("t")),
            Err(FrobeniusError::IrrationalExponent)
        ));
        let branches = shifted.branches(&m, 4)?;
        assert_eq!(branches[0].exponent(), &m);
        assert_eq!(
            branches[0].coefficients()[3].as_rational(),
            Some(q(1) / q(6))
        );
        Ok(())
    }

    #[test]
    fn algebraic_indicial_roots_solve_a_nonconstant_equation() -> Result<()> {
        // (θ² − 2 − t)y = 0 gives a₁ = 1/(2√2 + 1).
        let equation = EulerEquation::from_polynomials(
            &[vec![q(-2), q(-1)], vec![q(0), q(1)], vec![q(0), q(0), q(1)]],
            &q(0),
            false,
            None,
            2,
        )?;
        assert_eq!(equation.quadratic_roots()?, (q(0), q(2)));
        let field = AlgebraicExtension::new([q(-2), q(0), q(1)], symrs_core::Expr::symbol("a"))?;
        let root = field.generator();
        let branches = equation.in_extension(&field)?.branches(&root, 3)?;
        let factor = root.add(&root)?.add(&field.one())?;
        assert_eq!(branches[0].coefficients()[1].mul(&factor)?, field.one());
        Ok(())
    }
}
