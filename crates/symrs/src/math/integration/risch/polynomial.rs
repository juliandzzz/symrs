use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::SparseRationalFunctionMatrix;
use symrs_algebra::{
    FactorizationOutcome, ParametricPolynomial as Poly, UniPolynomial,
    factor_univariate_polynomial, resultant,
};

use crate::{RationalFunction as Function, Symbol};

use super::{Result, RischError, RischUnsupported};

pub(super) fn split(value: &Function, variable: &Symbol) -> Result<(Poly, Poly)> {
    Ok((
        Poly::from_expr(&value.numerator().to_expr(), variable)?,
        Poly::from_expr(&value.denominator().to_expr(), variable)?,
    ))
}

pub(super) fn as_function(polynomial: &Poly) -> Result<Function> {
    Ok(Function::from_expr_algebraic(&polynomial.to_expr()?)?)
}

pub(super) fn fraction(numerator: &Poly, denominator: &Poly) -> Result<Function> {
    Ok(as_function(numerator)?.div(&as_function(denominator)?)?)
}

pub(super) fn scalar(value: impl Into<num_bigint::BigInt>) -> Function {
    Function::from_rational(BigRational::from_integer(value.into()))
}

pub(super) fn monomial(variable: &Symbol, degree: i64, coefficient: &Function) -> Result<Function> {
    let power = u32::try_from(degree.unsigned_abs())
        .map_err(|_| RischUnsupported::Limit("monomial exponent"))?;
    let factor = Function::variable(variable.clone()).pow(power)?;
    Ok(if degree < 0 {
        coefficient.div(&factor)?
    } else {
        coefficient.mul(&factor)?
    })
}

pub(super) fn power(polynomial: &Poly, mut exponent: u32) -> Result<Poly> {
    let mut result = Poly::one(polynomial.variable().clone());
    let mut factor = polynomial.clone();
    while exponent != 0 {
        if exponent % 2 == 1 {
            result = result.mul(&factor)?;
        }
        exponent /= 2;
        if exponent != 0 {
            factor = factor.mul(&factor)?;
        }
    }
    Ok(result)
}

// The caller establishes coprimality via square-free factorization or normality.
pub(super) fn inverse_mod(value: &Poly, modulus: &Poly) -> Result<Poly> {
    let mut r = modulus.clone();
    let mut next_r = value.div_rem(modulus)?.1;
    let mut s = Poly::zero(modulus.variable().clone());
    let mut next_s = Poly::one(modulus.variable().clone());
    while !next_r.is_zero() {
        let (quotient, remainder) = r.div_rem(&next_r)?;
        let update = s.sub(&quotient.mul(&next_s)?)?;
        (r, next_r) = (next_r, remainder);
        (s, next_s) = (next_s, update);
    }
    if r.degree() != Some(0) {
        return Err(RischError::Invariant(
            "inverse modulo a noncoprime polynomial",
        ));
    }
    Ok(s.scale_by(&r.coefficient(0).reciprocal()?)?)
}

/// The monic polynomial of differential residues, after clearing coefficient denominators.
pub(super) fn residue_polynomial(
    denominator: &Poly,
    numerator: &Poly,
    derivative: &Poly,
    residue_variable: &Symbol,
) -> Result<Poly> {
    let variable = denominator.variable();
    let numerator = as_function(numerator)?;
    let derivative = as_function(derivative)?;
    let with_parameter =
        numerator.sub(&Function::variable(residue_variable.clone()).mul(&derivative)?)?;
    let denominator = as_function(denominator)?;
    let polynomial = resultant(
        denominator.numerator(),
        with_parameter.numerator(),
        variable,
    )?;
    let residues = Poly::from_expr(&polynomial.to_expr(), residue_variable)?.monic()?;
    if residues.is_zero() {
        return Err(RischError::Invariant("normal residue resultant vanished"));
    }
    Ok(residues)
}

pub(super) fn rational_factors(
    polynomial: &UniPolynomial,
    variable: &Symbol,
) -> Result<Vec<(UniPolynomial, u32)>> {
    if polynomial.degree().is_none_or(|degree| degree == 0) {
        return Ok(Vec::new());
    }
    match factor_univariate_polynomial(&polynomial.to_polynomial(variable))? {
        FactorizationOutcome::Complete(result) => result
            .factors()
            .iter()
            .map(|factor| {
                let polynomial =
                    UniPolynomial::from_polynomial(factor.polynomial(), variable, usize::MAX)
                        .map_err(|_| RischError::Invariant("univariate factor conversion"))?;
                let leading = polynomial
                    .leading_coefficient()
                    .expect("factors are nonzero");
                Ok((polynomial.scale(&leading.recip()), factor.multiplicity()))
            })
            .collect(),
        FactorizationOutcome::Zero => {
            Err(RischError::Invariant("nonzero polynomial factored as zero"))
        }
        FactorizationOutcome::Unsupported(_) | FactorizationOutcome::ResourceExhausted(_) => {
            Err(RischUnsupported::Limit("rational factorization").into())
        }
    }
}

pub(super) fn in_base_span(
    functions: &[&Function],
    target: &Function,
    variable: &Symbol,
) -> Result<bool> {
    let pairs = functions
        .iter()
        .copied()
        .chain([target])
        .map(|value| base_pair(value, variable))
        .collect::<Result<Vec<_>>>()?;
    let denominator = pairs
        .iter()
        .map(|(_, d)| d)
        .fold(UniPolynomial::one(), |common, d| {
            let remaining = d
                .exact_quotient(&common.gcd(d))
                .expect("the GCD divides each denominator");
            common.mul(&remaining)
        });
    let mut columns: Vec<_> = pairs
        .into_iter()
        .map(|(n, d)| {
            n.mul(
                &denominator
                    .exact_quotient(&d)
                    .expect("common denominator is a multiple"),
            )
        })
        .collect();
    let rhs = columns.pop().expect("target is included");
    Ok(coefficient_solution(&columns, &rhs, false)?.is_some())
}

pub(super) fn base_pair(
    value: &Function,
    variable: &Symbol,
) -> Result<(UniPolynomial, UniPolynomial)> {
    let convert = |polynomial| {
        UniPolynomial::from_polynomial(polynomial, variable, usize::MAX)
            .map_err(|_| RischError::Invariant("base coefficient is not univariate"))
    };
    Ok((convert(value.numerator())?, convert(value.denominator())?))
}

pub(super) fn coefficient_solution(
    columns: &[UniPolynomial],
    rhs: &UniPolynomial,
    homogeneous: bool,
) -> Result<Option<UniPolynomial>> {
    let height = columns
        .iter()
        .chain([rhs])
        .filter_map(UniPolynomial::degree)
        .max()
        .map_or(0, |degree| degree + 1);
    let width = columns.len();
    let entries = columns
        .iter()
        .chain([rhs])
        .enumerate()
        .flat_map(|(column, polynomial)| {
            polynomial
                .coefficients()
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
                .map(move |(row, value)| (row, column, Function::from_rational(value.clone())))
        });
    let matrix = SparseRationalFunctionMatrix::from_triplets(height, width + 1, entries)?;
    let (echelon, pivots, _) = matrix.echelon_form()?;
    if pivots.last() == Some(&width) {
        return Ok(None);
    }
    let mut solution = vec![BigRational::zero(); width];
    if homogeneous {
        let Some(free) = (0..width).find(|index| pivots.binary_search(index).is_err()) else {
            return Ok(None);
        };
        solution[free] = BigRational::from_integer(1.into());
    }
    let entry = |row, col| {
        echelon
            .get(row, col)
            .map_or_else(BigRational::zero, |value| {
                value.as_rational().expect("rational echelon matrix")
            })
    };
    for (row, column) in pivots.into_iter().enumerate().rev() {
        let remaining: BigRational = solution
            .iter()
            .enumerate()
            .skip(column + 1)
            .map(|(index, value)| value * entry(row, index))
            .sum();
        solution[column] = (entry(row, width) - remaining) / entry(row, column);
    }
    Ok(Some(UniPolynomial::from_coefficients(solution)))
}
