//! Exact symmetric-power solutions and Riccati certificates over a number field.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};

use super::{KovacicError, potential, rational::Rat};

pub(super) fn polynomial_solution(
    field: &AlgebraicExtension,
    r: &Rat,
    theta: &Rat,
    order: usize,
    degree: usize,
) -> Result<Option<ExtPoly>, KovacicError> {
    let length = degree.checked_add(1).ok_or(KovacicError::DegreeOverflow)?;
    let operator = scaled_symmetric_operator(field, r, theta, order)?;
    let mut target = Column::new(&operator, field, degree)?;
    if !target.image.is_empty() {
        let mut pivots = BTreeMap::new();
        for power in 0..degree {
            let mut column = Column::new(&operator, field, power)?;
            if let Some(leading) = column.reduce(&pivots)? {
                pivots.insert(leading, column);
            }
        }
        if target.reduce(&pivots)?.is_some() {
            return Ok(None);
        }
    }

    let mut polynomial = vec![field.zero(); length];
    for (power, coefficient) in target.source {
        polynomial[power] = coefficient;
    }
    Ok(Some(ExtPoly::new(field, polynomial)?))
}

pub(super) fn riccati_polynomial(
    field: &AlgebraicExtension,
    r: &Rat,
    lambda: &Rat,
    order: usize,
) -> Result<Vec<Rat>, KovacicError> {
    let length = order.checked_add(1).ok_or(KovacicError::DegreeOverflow)?;
    let mut coefficients = Vec::with_capacity(length);
    coefficients.push(Rat::one(field));
    // The j-th entry is (-1)^j binom(n,j) v_j/v_0, so its derivative
    // is conjugated by lambda = v_0'/v_0, not by theta.
    for j in 1..=order {
        let mut next = shifted_derivative(&coefficients[j - 1], lambda)?;
        if j > 1 {
            let coupling = r
                .mul(&coefficients[j - 2])?
                .scale(&integer(field, order - j + 2))?;
            next = next.add(&coupling)?;
        }
        let multiplier = field.from_rational(BigRational::new((-1).into(), j.into()));
        coefficients.push(next.scale(&multiplier)?);
    }
    coefficients.reverse();
    Ok(squarefree_monic(field, coefficients)?)
}

pub(super) fn certifies(
    field: &AlgebraicExtension,
    coefficients: &[Rat],
    a: &Rat,
    b: &Rat,
) -> Result<bool, KovacicError> {
    let r = potential(field, a, b)?;
    let mut derivative = vec![Rat::zero(field); coefficients.len() + 1];
    for (power, coefficient) in coefficients.iter().enumerate() {
        derivative[power] = derivative[power].add(&coefficient.derivative()?)?;
        if power != 0 {
            let dw = coefficient.scale(&integer(field, power))?;
            derivative[power - 1] = derivative[power - 1].add(&r.mul(&dw)?)?;
            derivative[power + 1] = dw.neg(field);
        }
    }
    let (_, remainder) = divide_monic(derivative, coefficients)?;
    Ok(remainder.is_empty())
}

fn scaled_symmetric_operator(
    field: &AlgebraicExtension,
    r: &Rat,
    theta: &Rat,
    order: usize,
) -> Result<Vec<Terms>, KovacicError> {
    order.checked_add(2).ok_or(KovacicError::DegreeOverflow)?;
    let scale = common_pole_multiplier(field, r, theta)?;
    let scale_prime = scale.derivative();
    let scaled_theta = theta
        .numerator()
        .mul(&scale.exact_div(theta.denominator())?)?;
    let scaled_r = r
        .numerator()
        .mul(&scale.mul(&scale)?.exact_div(r.denominator())?)?;

    let mut previous = Vec::new();
    let mut current = vec![ExtPoly::one(field)];
    // For B_j = (n)_j v_j after conjugation, E_j = S^j B_j clears poles at each
    // step. Differentiating S^{-j} supplies the term -j S' in the recurrence.
    for j in 0..=order {
        let shift = scaled_theta.sub(&scale_prime.scale(&integer(field, j))?)?;
        let mut next = Vec::with_capacity(current.len() + 1);
        for (k, coefficient) in current.iter().enumerate() {
            let mut derived = scale
                .mul(&coefficient.derivative())?
                .add(&shift.mul(coefficient)?)?;
            if k != 0 {
                derived = derived.add(&scale.mul(&current[k - 1])?)?;
            }
            next.push(derived);
        }
        next.push(scale.mul(current.last().expect("nonzero differential operator"))?);
        if j != 0 && !scaled_r.is_zero() {
            let factor = BigInt::from(j) * BigInt::from(order - j + 1);
            let coupling = scaled_r.scale(&integer(field, factor))?;
            for (coefficient, previous) in next.iter_mut().zip(&previous) {
                *coefficient = coefficient.sub(&coupling.mul(previous)?)?;
            }
        }
        (previous, current) = (current, next);
    }

    Ok(current
        .into_iter()
        .map(|polynomial| {
            polynomial
                .degree()
                .into_iter()
                .flat_map(|degree| 0..=degree)
                .filter_map(|power| {
                    let term = polynomial.coefficient(power);
                    (!term.is_zero()).then_some((power, term))
                })
                .collect()
        })
        .collect())
}

fn common_pole_multiplier(
    field: &AlgebraicExtension,
    r: &Rat,
    theta: &Rat,
) -> Result<ExtPoly, ExtensionError> {
    let mut root_denominator = ExtPoly::one(field);
    for (factor, multiplicity) in r.denominator().square_free()? {
        root_denominator = root_denominator.mul(&factor.pow(multiplicity.div_ceil(2))?)?;
    }
    let denominator = theta.denominator();
    root_denominator.mul(&denominator.exact_div(&root_denominator.gcd(denominator)?)?)
}

// Images of monomials have bounded-width support before elimination. Sparse
// columns also avoid storing the long zero prefixes in their source monomials.
type Terms = BTreeMap<usize, AlgExtElem>;

struct Column {
    image: Terms,
    source: Terms,
}

impl Column {
    fn new(
        operator: &[Terms],
        field: &AlgebraicExtension,
        power: usize,
    ) -> Result<Self, KovacicError> {
        let mut image = Terms::new();
        let mut falling = BigInt::from(1);
        for (differentiate, coefficients) in operator.iter().enumerate().take(power + 1) {
            let scale = integer(field, falling.clone());
            let shift = power - differentiate;
            for (&degree, coefficient) in coefficients {
                let degree = shift
                    .checked_add(degree)
                    .ok_or(KovacicError::DegreeOverflow)?;
                add_term(&mut image, degree, coefficient.mul(&scale)?)?;
            }
            falling *= shift;
        }
        Ok(Self {
            image,
            source: Terms::from([(power, field.one())]),
        })
    }

    fn reduce(&mut self, pivots: &BTreeMap<usize, Self>) -> Result<Option<usize>, ExtensionError> {
        while let Some((&leading, coefficient)) = self.image.last_key_value() {
            let Some(pivot) = pivots.get(&leading) else {
                return Ok(Some(leading));
            };
            let scale = coefficient.div(&pivot.image[&leading])?.neg();
            self.image.remove(&leading);
            for (&power, term) in pivot.image.range(..leading) {
                add_term(&mut self.image, power, term.mul(&scale)?)?;
            }
            for (&power, term) in &pivot.source {
                add_term(&mut self.source, power, term.mul(&scale)?)?;
            }
        }
        Ok(None)
    }
}

fn add_term(polynomial: &mut Terms, power: usize, term: AlgExtElem) -> Result<(), ExtensionError> {
    match polynomial.entry(power) {
        Entry::Vacant(entry) => {
            entry.insert(term);
        }
        Entry::Occupied(mut entry) => {
            let sum = entry.get().add(&term)?;
            if sum.is_zero() {
                entry.remove();
            } else {
                entry.insert(sum);
            }
        }
    }
    Ok(())
}

fn squarefree_monic(
    field: &AlgebraicExtension,
    polynomial: Vec<Rat>,
) -> Result<Vec<Rat>, ExtensionError> {
    if polynomial.len() <= 2 || has_squarefree_specialization(field, &polynomial)? {
        return Ok(polynomial);
    }
    let mut divisor = polynomial
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, coefficient)| coefficient.scale(&integer(field, power)))
        .collect::<Result<Vec<_>, _>>()?;
    make_monic(field, &mut divisor)?;
    let (_, mut remainder) = divide_monic(polynomial.clone(), &divisor)?;
    while !remainder.is_empty() {
        make_monic(field, &mut remainder)?;
        let (_, next) = divide_monic(divisor, &remainder)?;
        (divisor, remainder) = (remainder, next);
    }
    if divisor.len() == 1 {
        return Ok(polynomial);
    }
    let (radical, _) = divide_monic(polynomial, &divisor)?;
    Ok(radical)
}

fn has_squarefree_specialization(
    field: &AlgebraicExtension,
    polynomial: &[Rat],
) -> Result<bool, ExtensionError> {
    // A regular specialization preserves monicity and specializes the
    // discriminant, so a squarefree fiber certifies the generic polynomial.
    for sample in [0, 1, -1, 2, -2] {
        let mut values = Vec::with_capacity(polynomial.len());
        let point = integer(field, sample);
        for coefficient in polynomial {
            let denominator = coefficient.denominator().evaluate(&point)?;
            if denominator.is_zero() {
                break;
            }
            values.push(
                coefficient
                    .numerator()
                    .evaluate(&point)?
                    .div(&denominator)?,
            );
        }
        if values.len() == polynomial.len() {
            let fiber = ExtPoly::new(field, values)?;
            if fiber.gcd(&fiber.derivative())?.is_one() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn make_monic(field: &AlgebraicExtension, polynomial: &mut [Rat]) -> Result<(), ExtensionError> {
    let (leading, coefficients) = polynomial.split_last_mut().expect("nonzero polynomial");
    let one = Rat::one(field);
    let inverse = one.div(leading)?;
    for coefficient in coefficients {
        *coefficient = coefficient.mul(&inverse)?;
    }
    *leading = one;
    Ok(())
}

fn divide_monic(
    mut dividend: Vec<Rat>,
    divisor: &[Rat],
) -> Result<(Vec<Rat>, Vec<Rat>), ExtensionError> {
    let (_, lower) = divisor.split_last().expect("monic divisor");
    let length = dividend.len().saturating_sub(lower.len());
    let mut quotient = Vec::with_capacity(length);
    for shift in (0..length).rev() {
        let leading = dividend.pop().expect("descending long division");
        if !leading.is_zero() {
            for (coefficient, term) in dividend[shift..].iter_mut().zip(lower) {
                *coefficient = coefficient.sub(&leading.mul(term)?)?;
            }
        }
        quotient.push(leading);
    }
    quotient.reverse();
    while dividend.last().is_some_and(Rat::is_zero) {
        dividend.pop();
    }
    Ok((quotient, dividend))
}

fn shifted_derivative(value: &Rat, shift: &Rat) -> Result<Rat, ExtensionError> {
    value.derivative()?.add(&shift.mul(value)?)
}

fn integer(field: &AlgebraicExtension, value: impl Into<BigInt>) -> AlgExtElem {
    field.from_rational(BigRational::from_integer(value.into()))
}

#[cfg(test)]
mod tests {
    use symrs_core::Expr;

    use super::*;

    #[test]
    fn conjugated_operator_recovers_monic_solution_across_a_pole() {
        let field = rational_field();
        let r = Rat::zero(&field);
        let theta = Rat::new(
            ExtPoly::constant(integer(&field, -1)),
            poly(&field, &[1, 1]),
        )
        .unwrap();
        let found = polynomial_solution(&field, &r, &theta, 1, 1).unwrap();
        assert_eq!(found, Some(poly(&field, &[1, 1])));
        assert_eq!(polynomial_solution(&field, &r, &theta, 1, 0).unwrap(), None);
    }

    #[test]
    fn scaled_operator_preserves_a_double_pole_without_a_gauge() {
        let field = rational_field();
        let expected = poly(&field, &[1, 2, 1]);
        let r = Rat::new(poly(&field, &[2]), expected.clone()).unwrap();
        let theta = Rat::zero(&field);
        assert_eq!(
            polynomial_solution(&field, &r, &theta, 1, 2).unwrap(),
            Some(expected),
        );
    }

    #[test]
    fn symmetric_power_handles_kernel_and_inconsistent_high_degree() {
        let field = rational_field();
        let zero = Rat::zero(&field);
        let found = polynomial_solution(&field, &zero, &zero, 2, 2).unwrap();
        assert_eq!(found, Some(poly(&field, &[0, 0, 1])));
        assert_eq!(
            polynomial_solution(&field, &zero, &zero, 2, 3).unwrap(),
            None
        );
    }

    #[test]
    fn sparse_elimination_recovers_all_hermite_coefficients() {
        let field = rational_field();
        let r = Rat::from_poly(&field, poly(&field, &[-9, 0, 1]));
        let theta = Rat::from_poly(&field, poly(&field, &[0, -1]));
        let expected = ExtPoly::new(
            &field,
            vec![
                field.from_rational(BigRational::new(3.into(), 4.into())),
                field.zero(),
                integer(&field, -3),
                field.zero(),
                field.one(),
            ],
        )
        .unwrap();
        assert_eq!(
            polynomial_solution(&field, &r, &theta, 1, 4).unwrap(),
            Some(expected)
        );
    }

    #[test]
    fn squarefree_reconstruction_collapses_repeated_algebraic_branch() {
        let field = AlgebraicExtension::new(
            [-2, 0, 1].map(|n| BigRational::from_integer(n.into())),
            Expr::symbol("alpha"),
        )
        .unwrap();
        let root = field.generator();
        let zero = Rat::zero(&field);
        let r = Rat::from_poly(&field, poly(&field, &[2]));
        let lambda = Rat::from_poly(
            &field,
            ExtPoly::constant(root.mul(&integer(&field, 4)).unwrap()),
        );
        let coefficients = riccati_polynomial(&field, &r, &lambda, 4).unwrap();
        assert_eq!(
            coefficients,
            vec![
                Rat::from_poly(&field, ExtPoly::constant(root.neg())),
                Rat::one(&field)
            ]
        );
        assert!(certifies(&field, &coefficients, &zero, &r.neg(&field)).unwrap());
    }

    #[test]
    fn certificate_checks_both_quadratic_branches_of_unreduced_ode() {
        let field = rational_field();
        let x = poly(&field, &[0, 1]);
        let inverse_x = Rat::new(ExtPoly::one(&field), x.clone()).unwrap();
        let half = field.from_rational(BigRational::new(1.into(), 2.into()));
        let a = inverse_x.scale(&half).unwrap();
        let b = inverse_x.neg(&field);
        let r = Rat::new(poly(&field, &[-3, 16]), poly(&field, &[0, 0, 16])).unwrap();
        let expected = vec![
            Rat::new(poly(&field, &[1, -16]), poly(&field, &[0, 0, 16])).unwrap(),
            a.neg(&field),
            Rat::one(&field),
        ];
        let coefficients = riccati_polynomial(&field, &r, &a, 2).unwrap();
        assert_eq!(coefficients, expected);
        assert!(certifies(&field, &coefficients, &a, &b).unwrap());
        assert!(!certifies(&field, &coefficients, &a, &Rat::zero(&field)).unwrap());
    }

    #[test]
    fn singular_sample_fibers_do_not_imply_generic_repetition() {
        let field = rational_field();
        // w² - x(x² - 1)(x² - 4) has a repeated root at every sampled x.
        let polynomial = vec![
            Rat::from_poly(&field, poly(&field, &[0, -4, 0, 5, 0, -1])),
            Rat::zero(&field),
            Rat::one(&field),
        ];
        assert_eq!(
            squarefree_monic(&field, polynomial.clone()).unwrap(),
            polynomial
        );
    }

    fn rational_field() -> AlgebraicExtension {
        AlgebraicExtension::new(
            [0, 1].map(|n| BigRational::from_integer(n.into())),
            Expr::integer(0),
        )
        .unwrap()
    }

    fn poly(field: &AlgebraicExtension, coefficients: &[i32]) -> ExtPoly {
        ExtPoly::from_rationals(
            field,
            coefficients
                .iter()
                .map(|&n| BigRational::from_integer(n.into())),
        )
    }
}
