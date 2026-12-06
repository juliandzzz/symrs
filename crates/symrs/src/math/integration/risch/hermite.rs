use symrs_algebra::ParametricPolynomial as Poly;

use crate::RationalFunction as Function;

use super::polynomial::{as_function, fraction, inverse_mod, power, scalar, split};
use super::tower::{DifferentialTower, ExtensionKind, valuation_at_zero};
use super::{Result, RischError};

pub(super) struct Reduced {
    pub rational: Function,
    pub modes: Vec<(i64, Function)>,
    pub normal_numerator: Poly,
    pub normal_denominator: Poly,
}

pub(super) fn reduce(
    tower: &DifferentialTower,
    level: usize,
    value: &Function,
    multiplier: &Function,
) -> Result<Reduced> {
    let (variable, has_special_zero) = if level == 0 {
        (tower.base_variable(), false)
    } else {
        let extension = &tower.extensions()[level - 1];
        (
            extension.generator(),
            extension.kind() == ExtensionKind::Exponential,
        )
    };
    let (numerator, denominator) = split(value, variable)?;
    let (polynomial, remainder) = numerator.div_rem(&denominator)?;
    let unit_inverse = denominator
        .coefficient(denominator.degree().expect("nonzero denominator"))
        .reciprocal()?;
    let denominator = denominator.scale_by(&unit_inverse)?;
    let remainder = remainder.scale_by(&unit_inverse)?;

    // The only special prime of a regular hyperexponential monomial is t;
    // a regular primitive monomial has no positive-degree special primes.
    let special_order = if has_special_zero {
        valuation_at_zero(&denominator)
    } else {
        0
    };
    let special = power(&Poly::indeterminate(variable.clone()), special_order as u32)?;
    let normal = denominator.exact_quotient(&special)?;
    let mut modes = Vec::new();
    if special_order != 0 {
        let numerator = local_numerator(&remainder, &normal, &special)?;
        modes.extend((0..special_order).map(|degree| {
            (
                degree as i64 - special_order as i64,
                numerator.coefficient(degree),
            )
        }));
    }
    if let Some(degree) = polynomial.degree() {
        modes.extend((0..=degree).map(|degree| (degree as i64, polynomial.coefficient(degree))));
    }
    let mut reduced = Reduced {
        rational: Function::zero(),
        modes,
        normal_numerator: Poly::zero(variable.clone()),
        normal_denominator: Poly::one(variable.clone()),
    };
    for component in normal.square_free_factorization()?.factors {
        let factor = component.factor;
        let factor_power = power(&factor, component.multiplicity)?;
        let complement = denominator.exact_quotient(&factor_power)?;
        let numerator = local_numerator(&remainder, &complement, &factor_power)?;
        let (part, remainder) = lower_pole(
            tower,
            &factor,
            component.multiplicity,
            numerator,
            multiplier,
        )?;
        reduced.rational = reduced.rational.add(&part)?;
        if !remainder.is_zero() {
            reduced.normal_numerator = reduced
                .normal_numerator
                .mul(&factor)?
                .add(&remainder.mul(&reduced.normal_denominator)?)?;
            reduced.normal_denominator = reduced.normal_denominator.mul(&factor)?;
        }
    }
    Ok(reduced)
}

fn local_numerator(remainder: &Poly, complement: &Poly, modulus: &Poly) -> Result<Poly> {
    Ok(remainder
        .mul(&inverse_mod(complement, modulus)?)?
        .div_rem(modulus)?
        .1)
}

fn lower_pole(
    tower: &DifferentialTower,
    factor: &Poly,
    multiplicity: u32,
    mut numerator: Poly,
    multiplier: &Function,
) -> Result<(Function, Poly)> {
    let mut rational = Function::zero();
    if multiplicity == 1 {
        return Ok((rational, numerator));
    }
    let derivative = polynomial_derivative(tower, factor)?;
    let inverse = inverse_mod(&derivative, factor)?;
    let mut denominator = power(factor, multiplicity - 1)?;
    for order in (1..multiplicity).rev() {
        let scale = scalar(order);
        // Subtract (D + multiplier)(v/q^order), choosing v modulo q.
        let correction = numerator
            .mul(&inverse)?
            .div_rem(factor)?
            .1
            .scale_by(&scale.reciprocal()?.neg())?;
        let differentiate =
            polynomial_derivative(tower, &correction)?.add(&correction.scale_by(multiplier)?)?;
        numerator = numerator
            .add(&correction.mul(&derivative)?.scale_by(&scale)?)?
            .sub(&differentiate.mul(factor)?)?
            .exact_quotient(factor)?;
        rational = rational.add(&fraction(&correction, &denominator)?)?;
        denominator = denominator.exact_quotient(factor)?;
    }
    Ok((rational, numerator))
}

pub(super) fn polynomial_derivative(tower: &DifferentialTower, polynomial: &Poly) -> Result<Poly> {
    let derivative = tower.derive(&as_function(polynomial)?)?;
    let (numerator, denominator) = split(&derivative, polynomial.variable())?;
    if denominator.degree() != Some(0) {
        return Err(RischError::Invariant(
            "derivation of a tower polynomial is not polynomial",
        ));
    }
    Ok(numerator.scale_by(&denominator.coefficient(0).reciprocal()?)?)
}
