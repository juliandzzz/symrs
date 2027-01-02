use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigUint;
use num_traits::{ToPrimitive, Zero};

use super::{CompactPoly, PackedMonomial, PolynomialError, SmallInt, Term};

impl CompactPoly {
    pub(super) fn gcd_exact_primitive(&self, other: &Self) -> Result<Self, PolynomialError> {
        symrs_core::check_cancelled()?;
        let exact = |poly: &Self| {
            ExactPoly(
                poly.terms
                    .iter()
                    .map(|term| {
                        let monomial = term.monomial.exponents().map(BigUint::from).collect();
                        (monomial, term.coefficient.clone())
                    })
                    .collect(),
            )
        };
        let gcd = gcd_nonzero(&exact(self), &exact(other))?;
        let terms = gcd
            .0
            .into_iter()
            .rev()
            .map(|(monomial, coefficient)| {
                let exponents: Vec<_> = monomial
                    .iter()
                    .map(|e| {
                        e.to_u32()
                            .expect("GCD degrees are bounded by the input degrees")
                    })
                    .collect();
                Term {
                    monomial: PackedMonomial::new(&exponents),
                    coefficient,
                }
            })
            .collect();
        Ok(Self {
            variables: self.variables.clone(),
            terms,
        })
    }
}

type Coefficients = BTreeMap<BigUint, ExactPoly>;

fn gcd_nonzero(left: &ExactPoly, right: &ExactPoly) -> Result<ExactPoly, symrs_core::Cancelled> {
    symrs_core::check_cancelled()?;
    if left == right {
        return Ok(left.clone().positive_leading());
    }
    let variable = match (left.first_active_variable(), right.first_active_variable()) {
        (None, _) => return Ok(left.scalar_gcd(right)),
        (_, None) => return Ok(right.scalar_gcd(left)),
        (Some(a), Some(b)) if a != b => a.min(b),
        (Some(first), Some(_)) => {
            // A variable absent from one input can only contribute through content.
            // Eliminate it first to avoid expanding e.g. (y + 1)^N modulo x - y - 1.
            (first + 1..left.leading().0.len())
                .find(|&axis| left.depends_on(axis) != right.depends_on(axis))
                .unwrap_or(first)
        }
    };
    let a = split_coefficients(left, variable);
    let b = split_coefficients(right, variable);
    let a_content = coefficient_content(&a)?;
    let b_content = coefficient_content(&b)?;
    let common_content = gcd_nonzero(&a_content, &b_content)?;

    let primitive = if main_degree(&a).is_zero() || main_degree(&b).is_zero() {
        None
    } else {
        // Gauss's lemma separates the coefficient content from the primitive
        // GCD over the fraction field of the coefficient ring.
        primitive_prs(
            divide_coefficients(a, &a_content)?,
            divide_coefficients(b, &b_content)?,
        )?
    };
    let coefficients = match primitive {
        Some(mut coefficients) => {
            if !common_content.is_one() {
                for coefficient in coefficients.values_mut() {
                    *coefficient = coefficient.mul(&common_content)?;
                }
            }
            coefficients
        }
        None => Coefficients::from([(BigUint::zero(), common_content)]),
    };
    Ok(join_coefficients(coefficients, variable).positive_leading())
}

fn primitive_prs(
    mut a: Coefficients,
    mut b: Coefficients,
) -> Result<Option<Coefficients>, symrs_core::Cancelled> {
    if main_degree(&a) < main_degree(&b) {
        std::mem::swap(&mut a, &mut b);
    }
    loop {
        let remainder = pseudo_remainder(a, &b)?;
        match remainder.last_key_value() {
            None => return Ok(Some(b)),
            Some((degree, _)) if degree.is_zero() => return Ok(None),
            Some(_) => {
                let content = coefficient_content(&remainder)?;
                a = b;
                b = divide_coefficients(remainder, &content)?;
            }
        }
    }
}

fn main_degree(coefficients: &Coefficients) -> &BigUint {
    coefficients
        .last_key_value()
        .expect("a nonzero polynomial has a leading coefficient")
        .0
}

fn split_coefficients(poly: &ExactPoly, variable: usize) -> Coefficients {
    let mut coefficients = Coefficients::new();
    for (monomial, coefficient) in &poly.0 {
        let mut exponents = monomial.to_vec();
        let degree = exponents.remove(variable);
        coefficients
            .entry(degree)
            .or_default()
            .0
            .insert(exponents.into_boxed_slice(), coefficient.clone());
    }
    coefficients
}

fn join_coefficients(coefficients: Coefficients, variable: usize) -> ExactPoly {
    let mut result = ExactPoly::default();
    for (degree, polynomial) in coefficients {
        for (monomial, coefficient) in polynomial.0 {
            let mut merged = monomial.into_vec();
            merged.insert(variable, degree.clone());
            result.0.insert(merged.into_boxed_slice(), coefficient);
        }
    }
    result
}

fn coefficient_content(coefficients: &Coefficients) -> Result<ExactPoly, symrs_core::Cancelled> {
    // A scalar seed bounds content by an integer before any recursive GCD.
    let (seed_degree, seed) = coefficients
        .iter()
        .rev()
        .find(|(_, coefficient)| coefficient.first_active_variable().is_none())
        .or_else(|| coefficients.last_key_value())
        .expect("content is taken only for nonzero series");
    let mut content = seed.clone().positive_leading();
    for (degree, coefficient) in coefficients.iter().rev() {
        if content.is_one() {
            break;
        }
        if degree != seed_degree {
            content = gcd_nonzero(&content, coefficient)?;
        }
    }
    Ok(content)
}

fn divide_coefficients(
    coefficients: Coefficients,
    content: &ExactPoly,
) -> Result<Coefficients, symrs_core::Cancelled> {
    if content.is_one() {
        return Ok(coefficients);
    }
    coefficients
        .into_iter()
        .map(|(degree, coefficient)| Ok((degree, coefficient.divide_known_exact(content)?)))
        .collect()
}

fn pseudo_remainder(
    mut remainder: Coefficients,
    divisor: &Coefficients,
) -> Result<Coefficients, symrs_core::Cancelled> {
    let (divisor_degree, divisor_lead) = divisor
        .last_key_value()
        .expect("pseudo-division requires a nonzero divisor");
    let scale_remainder = !divisor_lead.is_one();
    while remainder
        .last_key_value()
        .is_some_and(|(degree, _)| degree >= divisor_degree)
    {
        symrs_core::check_cancelled()?;
        let (degree, lead) = remainder
            .pop_last()
            .expect("remainder has a leading coefficient");
        let shift = degree - divisor_degree;

        // lc(B) * R - lc(R) * x^shift * B; the leading terms cancel exactly.
        if scale_remainder {
            for coefficient in remainder.values_mut() {
                *coefficient = coefficient.mul(divisor_lead)?;
            }
        }
        for (exponent, coefficient) in divisor.iter().rev().skip(1) {
            let product = coefficient.mul(&lead)?;
            match remainder.entry(exponent + &shift) {
                Entry::Occupied(mut entry) => {
                    entry.get_mut().subtract(product);
                    if entry.get().0.is_empty() {
                        entry.remove();
                    }
                }
                Entry::Vacant(entry) => {
                    entry.insert(product.neg());
                }
            }
        }
    }
    Ok(remainder)
}

// Pseudo-division can grow coefficient degrees past compact input widths.
// Only the fallback uses these arbitrary-precision, sparse exponent vectors.
// Sparse storage is not a bound on remainder support or coefficient growth.
#[derive(Clone, Default, PartialEq, Eq)]
struct ExactPoly(BTreeMap<Box<[BigUint]>, SmallInt>);

impl ExactPoly {
    fn first_active_variable(&self) -> Option<usize> {
        // The lex lead has a nonzero exponent in the first variable appearing in the support.
        self.leading().0.iter().position(|e| !e.is_zero())
    }

    fn depends_on(&self, axis: usize) -> bool {
        self.0.keys().any(|monomial| !monomial[axis].is_zero())
    }

    fn leading(&self) -> (&[BigUint], &SmallInt) {
        let (monomial, coefficient) = self
            .0
            .last_key_value()
            .expect("nonzero polynomial has a leading term");
        (monomial, coefficient)
    }

    fn scalar_gcd(&self, other: &Self) -> Self {
        let (monomial, coefficient) = self.leading();
        let mut gcd = coefficient.gcd(coefficient);
        for coefficient in other.0.values() {
            if gcd.is_one() {
                break;
            }
            gcd = gcd.gcd(coefficient);
        }
        Self(BTreeMap::from([(monomial.into(), gcd)]))
    }

    fn is_one(&self) -> bool {
        self.leading().1.is_one() && self.first_active_variable().is_none()
    }

    fn positive_leading(self) -> Self {
        if self.leading().1.is_negative() {
            self.neg()
        } else {
            self
        }
    }

    fn neg(mut self) -> Self {
        for coefficient in self.0.values_mut() {
            *coefficient = coefficient.neg();
        }
        self
    }

    fn subtract(&mut self, other: Self) {
        for (exponents, coefficient) in other.0 {
            self.add_term(exponents, coefficient.neg());
        }
    }

    fn add_term(&mut self, exponents: Box<[BigUint]>, coefficient: SmallInt) {
        match self.0.entry(exponents) {
            Entry::Occupied(mut entry) => {
                let sum = entry.get().add(&coefficient);
                if sum.is_zero() {
                    entry.remove();
                } else {
                    *entry.get_mut() = sum;
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
        }
    }

    fn mul(&self, other: &Self) -> Result<Self, symrs_core::Cancelled> {
        if self.is_one() {
            return Ok(other.clone());
        }
        if other.is_one() {
            return Ok(self.clone());
        }
        let mut product = Self::default();
        for (left, a) in &self.0 {
            symrs_core::check_cancelled()?;
            for (right, b) in &other.0 {
                product.add_term(add_exponents(left, right), a.mul(b));
            }
        }
        Ok(product)
    }

    fn divide_known_exact(mut self, divisor: &Self) -> Result<Self, symrs_core::Cancelled> {
        let (divisor_exponents, divisor_lc) = divisor.leading();
        let mut quotient = Self::default();
        while let Some((exponents, coefficient)) = self.0.pop_last() {
            symrs_core::check_cancelled()?;
            let shift: Box<[_]> = exponents
                .iter()
                .zip(divisor_exponents)
                .map(|(a, b)| a - b)
                .collect();
            let factor = coefficient
                .div_exact(divisor_lc)
                .expect("computed coefficient content must divide each coefficient");
            for (monomial, coefficient) in divisor.0.iter().rev().skip(1) {
                self.add_term(
                    add_exponents(monomial, &shift),
                    coefficient.mul(&factor).neg(),
                );
            }
            quotient.0.insert(shift, factor);
        }
        Ok(quotient)
    }
}

fn add_exponents(left: &[BigUint], right: &[BigUint]) -> Box<[BigUint]> {
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

#[cfg(test)]
mod tests {
    use super::super::Symbol;
    use super::*;

    fn poly<const N: usize>(variables: &[&str; N], terms: &[([u32; N], i64)]) -> CompactPoly {
        CompactPoly {
            variables: variables.iter().map(|name| Symbol::new(*name)).collect(),
            terms: terms
                .iter()
                .map(|(monomial, coefficient)| Term {
                    monomial: PackedMonomial::new(monomial),
                    coefficient: SmallInt::from(*coefficient),
                })
                .collect(),
        }
    }

    #[test]
    fn restores_recursive_content_and_makes_the_lex_lead_positive() {
        let variables = ["x", "y", "z"];
        let coefficient_content = poly(&variables, &[([0, 1, 0], 1), ([0, 0, 1], 1)]);
        let main_factor = poly(&variables, &[([1, 1, 0], 1), ([0, 0, 0], 1)]);
        let expected = coefficient_content.mul(&main_factor).unwrap();
        let left_cofactor = poly(&variables, &[([1, 0, 1], 1), ([0, 0, 0], 2)]);
        let right_cofactor = poly(&variables, &[([1, 0, 1], 1), ([0, 0, 0], 3)]);
        let left = expected.mul(&left_cofactor).unwrap().neg();
        let right = expected.mul(&right_cofactor).unwrap();

        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), expected);
        assert_eq!(right.gcd_exact_primitive(&left).unwrap(), expected);
    }

    #[test]
    fn degree_zero_in_main_variable_preserves_the_original_ring() {
        let variables = ["a", "x", "y", "z"];
        let content = poly(&variables, &[([0, 0, 1, 0], 1), ([0, 0, 0, 1], 1)]);
        let x = poly(&variables, &[([0, 1, 0, 0], 1)]);
        let right = x.mul(&content).unwrap();

        assert_eq!(content.gcd_exact_primitive(&right).unwrap(), content);
    }

    #[test]
    fn handles_exponents_near_u32_max_without_degree_sized_storage() {
        let d = u32::MAX / 2;
        let left = poly(&["x"], &[([2 * d], 1), ([0], -1)]);
        let right = poly(&["x"], &[([2 * d], 1), ([d], 3), ([0], 2)]);
        let expected = poly(&["x"], &[([d], 1), ([0], 1)]);

        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), expected);
    }

    #[test]
    fn exclusive_variable_reduces_sparse_high_degree_gcd_to_content() {
        let variables = ["x", "y"];
        let left = poly(&variables, &[([65_537, 0], 1), ([0, 0], 1)]);
        let right = poly(&variables, &[([1, 0], 1), ([0, 1], -1), ([0, 0], -1)]);
        let one = poly(&variables, &[([0, 0], 1)]);
        assert_eq!(left.gcd_zp64(&right).unwrap(), one);
        assert_eq!(right.gcd_zp64(&left).unwrap(), one);
        assert_eq!(
            crate::rational_function::polynomial_gcd(&left.to_polynomial(), &right.to_polynomial())
                .unwrap(),
            crate::Polynomial::one(),
        );

        let common = poly(&variables, &[([1, 0], 1), ([0, 0], 2)]);
        let a = left.mul(&common).unwrap();
        let b = right.mul(&common).unwrap();
        assert_eq!(a.gcd_zp64(&b).unwrap(), common);
        assert_eq!(b.gcd_zp64(&a).unwrap(), common);
    }

    #[test]
    fn fraction_field_constant_remainder_certifies_coprimality() {
        let variables = ["x", "y"];
        let left = poly(&variables, &[([1, 1], 1), ([0, 0], 1)]);
        let right = poly(&variables, &[([1, 1], 1), ([0, 0], -1)]);
        let one = poly(&variables, &[([0, 0], 1)]);

        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), one);
    }

    #[test]
    fn pseudo_divides_without_narrowing_large_integer_coefficients() {
        let variables = ["x", "y"];
        let expected = poly(&variables, &[([1, 0], i64::MAX), ([0, 0], 1)]);
        let a = poly(&variables, &[([1, 0], 2), ([0, 1], 1)]);
        let b = poly(&variables, &[([1, 0], 3), ([0, 1], 1)]);
        let left = expected.mul(&a).unwrap();
        let right = expected.mul(&b).unwrap();

        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), expected);
    }

    #[test]
    fn scalar_coefficient_avoids_recursive_content_products() {
        let variables = ["x", "y", "z"];
        let left = poly(
            &variables,
            &[
                ([2, 1, 0], 1),
                ([2, 0, u32::MAX], 1),
                ([1, 1, u32::MAX], 1),
                ([1, 0, 0], 1),
                ([0, 0, 0], 1),
            ],
        );
        let right = poly(&variables, &[([1, 0, 0], 1), ([0, 0, 0], 1)]);
        let one = poly(&variables, &[([0, 0, 0], 1)]);

        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), one);
    }

    #[test]
    fn primitive_remainder_survives_coefficient_degrees_above_u32_max() {
        let variables = ["x", "y"];
        let expected = poly(&variables, &[([1, 0], 1), ([0, 0], 1)]);
        let a = poly(&variables, &[([1, 0], 1), ([0, u32::MAX], 1)]);
        let b = poly(&variables, &[([1, u32::MAX], 1), ([0, 0], 1)]);
        let left = expected.mul(&a).unwrap();
        let right = expected.mul(&b).unwrap();

        // The first remainder is (x+1)(y^(2*u32::MAX)-1).
        assert_eq!(left.gcd_exact_primitive(&right).unwrap(), expected);
    }
}
