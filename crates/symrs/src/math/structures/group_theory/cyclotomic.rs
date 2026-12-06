use std::sync::Arc;

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::UniPolynomial;

/// An exact element of `Q(zeta_m)`, with `zeta_m = exp(2 pi i / m)`.
/// Values are canonical within their conductor; [`Self::embed_into`] changes the
/// conductor without changing the represented complex number.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Cyclotomic {
    field: CyclotomicField,
    polynomial: UniPolynomial,
}

impl Cyclotomic {
    /// The order of the primitive root used for the power basis.
    pub fn conductor(&self) -> usize {
        self.field.conductor()
    }

    /// Reduced coefficients in ascending powers of the primitive root.
    pub fn coefficients(&self) -> &[BigRational] {
        self.polynomial.coefficients()
    }

    /// Returns the rational value if all nonconstant coefficients vanish.
    pub fn as_rational(&self) -> Option<BigRational> {
        (self.coefficients().len() <= 1).then(|| self.polynomial.coefficient(0))
    }

    /// Evaluates the element at the complex-conjugate primitive root.
    pub fn conjugate(&self) -> Self {
        if self.coefficients().len() <= 1 {
            return self.clone();
        }
        let mut coefficients = vec![BigRational::default(); self.conductor()];
        for (power, coefficient) in self.coefficients().iter().enumerate() {
            coefficients[(self.conductor() - power) % self.conductor()] = coefficient.clone();
        }
        self.field.value(coefficients.into_iter().collect())
    }

    /// Embeds this value in the field of a target value whose conductor is a multiple of ours.
    pub fn embed_into(&self, target: &Self) -> Option<Self> {
        target
            .conductor()
            .is_multiple_of(self.conductor())
            .then(|| target.field.embed(self))
    }

    /// Adds two values when one conductor divides the other.
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        self.checked_binary(other, Self::add)
    }

    /// Multiplies two values when one conductor divides the other.
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        self.checked_binary(other, Self::mul)
    }

    fn checked_binary(
        &self,
        other: &Self,
        operation: impl FnOnce(&Self, &Self) -> Self,
    ) -> Option<Self> {
        if self.conductor() <= other.conductor() {
            self.embed_into(other)
                .map(|lifted| operation(&lifted, other))
        } else {
            other
                .embed_into(self)
                .map(|lifted| operation(self, &lifted))
        }
    }

    pub(super) fn field(&self) -> &CyclotomicField {
        &self.field
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        debug_assert_eq!(self.conductor(), other.conductor());
        Self {
            field: self.field.clone(),
            polynomial: &self.polynomial + &other.polynomial,
        }
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        debug_assert_eq!(self.conductor(), other.conductor());
        self.field.value(&self.polynomial * &other.polynomial)
    }

    /// Scales the value by an exact rational number.
    pub fn scale(&self, scalar: &BigRational) -> Self {
        Self {
            field: self.field.clone(),
            polynomial: self.polynomial.scale(scalar),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CyclotomicField(Arc<CyclotomicModulus>);

#[derive(Debug, Eq, PartialEq)]
struct CyclotomicModulus {
    conductor: usize,
    polynomial: UniPolynomial,
}

impl CyclotomicField {
    pub(super) fn new(conductor: usize) -> Self {
        // X^m - 1 is the product of Phi_d over divisors d of m.
        let mut divisors = Vec::<(usize, UniPolynomial)>::new();
        for d in (1..=conductor).filter(|d| conductor.is_multiple_of(*d)) {
            let mut polynomial =
                UniPolynomial::monomial(d, BigRational::one()) - UniPolynomial::one();
            for (proper, factor) in &divisors {
                if d.is_multiple_of(*proper) {
                    polynomial = polynomial
                        .exact_quotient(factor)
                        .expect("cyclotomic divisor");
                }
            }
            divisors.push((d, polynomial));
        }
        let (_, polynomial) = divisors.pop().expect("positive conductor");
        Self(Arc::new(CyclotomicModulus {
            conductor,
            polynomial,
        }))
    }

    pub(super) fn conductor(&self) -> usize {
        self.0.conductor
    }

    pub(super) fn integer(&self, value: usize) -> Cyclotomic {
        self.value(UniPolynomial::constant(BigRational::from_integer(
            value.into(),
        )))
    }

    pub(super) fn root_sum(&self, multiplicities: &[u64]) -> Cyclotomic {
        let stride = self.conductor() / multiplicities.len();
        let coefficients = spaced_coefficients(
            stride,
            multiplicities
                .iter()
                .map(|&m| BigRational::from_integer(m.into())),
        );
        self.value(coefficients)
    }

    pub(super) fn embed(&self, value: &Cyclotomic) -> Cyclotomic {
        debug_assert!(self.conductor().is_multiple_of(value.conductor()));
        if self.conductor() == value.conductor() {
            return value.clone();
        }
        let stride = self.conductor() / value.conductor();
        self.value(spaced_coefficients(
            stride,
            value.coefficients().iter().cloned(),
        ))
    }

    fn value(&self, mut polynomial: UniPolynomial) -> Cyclotomic {
        if polynomial.degree() >= self.0.polynomial.degree() {
            polynomial = polynomial
                .div_rem(&self.0.polynomial)
                .expect("nonzero cyclotomic modulus")
                .1;
        }
        Cyclotomic {
            field: self.clone(),
            polynomial,
        }
    }
}

fn spaced_coefficients(
    stride: usize,
    coefficients: impl ExactSizeIterator<Item = BigRational>,
) -> UniPolynomial {
    let mut result = vec![BigRational::default(); stride * coefficients.len()];
    for (index, coefficient) in coefficients.enumerate() {
        result[index * stride] = coefficient;
    }
    result.into_iter().collect()
}
