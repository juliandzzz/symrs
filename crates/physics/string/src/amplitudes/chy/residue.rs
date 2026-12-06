//! Exact arithmetic for the degree-two residue trace.

use num_rational::BigRational;

pub(super) type Affine = [BigRational; 2];

/// `Q[x]/(x² + linear*x + constant)`, including the split case.
pub(super) struct QuadraticQuotient<'a> {
    constant: &'a BigRational,
    linear: &'a BigRational,
}

impl<'a> QuadraticQuotient<'a> {
    pub(super) fn new(constant: &'a BigRational, linear: &'a BigRational) -> Self {
        Self { constant, linear }
    }

    pub(super) fn multiply(&self, [a, b]: &Affine, [c, d]: &Affine) -> Affine {
        let quadratic = b * d;
        [
            a * c - self.constant * &quadratic,
            a * d + b * c - self.linear * quadratic,
        ]
    }

    pub(super) fn norm(&self, [a, b]: &Affine) -> BigRational {
        a * (a - b * self.linear) + b.pow(2) * self.constant
    }

    // The conjugate of c+d*x is c-d*linear-d*x. The caller has established
    // that every denominator factor is a unit, i.e. has nonzero norm.
    pub(super) fn ratio_linear_coefficient(
        &self,
        [a, b]: &Affine,
        divisor: &Affine,
    ) -> BigRational {
        let [c, d] = divisor;
        (b * c - a * d) / self.norm(divisor)
    }
}
