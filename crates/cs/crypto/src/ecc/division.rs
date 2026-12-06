//! Division polynomials in the coordinate ring of a short Weierstrass curve.

use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE};

use super::{EccError, PrimeField};

/// Largest index with every polynomial in the recurrence within the dense degree bound.
pub const MAX_DIVISION_POLYNOMIAL_INDEX: usize = 22;

const _: () = assert!(MAX_DIVISION_POLYNOMIAL_INDEX.pow(2) / 2 <= MAX_FINITE_FIELD_DEGREE);

/// A polynomial `F(x)` or `2y F(x)` representing a division polynomial.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DivisionPolynomial {
    x_polynomial: FiniteFieldPolynomial,
    two_y_factor: bool,
}

impl DivisionPolynomial {
    /// Returns the univariate factor in the representation.
    pub fn x_polynomial(&self) -> &FiniteFieldPolynomial {
        &self.x_polynomial
    }

    /// Tests whether the univariate factor is multiplied by `2y`.
    pub fn has_two_y_factor(&self) -> bool {
        self.two_y_factor
    }
}

pub(super) fn division_polynomial(
    field: PrimeField,
    a: u64,
    b: u64,
    index: usize,
) -> Result<DivisionPolynomial, EccError> {
    if index > MAX_DIVISION_POLYNOMIAL_INDEX {
        return Err(EccError::DivisionIndexLimit {
            index,
            max: MAX_DIVISION_POLYNOMIAL_INDEX,
        });
    }
    Ok(DivisionPolynomial {
        x_polynomial: normalized_polynomial(field, a, b, index),
        two_y_factor: index != 0 && index.is_multiple_of(2),
    })
}

fn normalized_polynomial(field: PrimeField, a: u64, b: u64, index: usize) -> FiniteFieldPolynomial {
    let a2 = field.multiply(a, a);
    let initial = [
        FiniteFieldPolynomial::zero(field),
        FiniteFieldPolynomial::one(field),
        FiniteFieldPolynomial::one(field),
        polynomial(
            field,
            &[
                field.negate(a2),
                field.multiply(b, 12),
                field.multiply(a, 6),
                0,
                3,
            ],
        ),
        polynomial(
            field,
            &[
                field.negate(field.add(
                    field.multiply(a2, a),
                    field.multiply(field.multiply(b, b), 8),
                )),
                field.negate(field.multiply(field.multiply(a, b), 4)),
                field.negate(field.multiply(a2, 5)),
                field.multiply(b, 20),
                field.multiply(a, 5),
                0,
                1,
            ],
        ),
    ];
    let [p0, p1, p2, p3, p4_half] = initial;
    let p4 = multiply(&p4_half, &polynomial(field, &[2]));
    let mut polys = Vec::with_capacity(index.max(4) + 1);
    polys.extend([p0, p1, p2, p3, p4]);
    let g = polynomial(field, &[b, a, 0, 1]);
    let two_y_fourth = multiply(&polynomial(field, &[16]), &multiply(&g, &g));
    for n in 5..=index {
        polys.push(recurrence(&polys, &two_y_fourth, n));
    }
    polys.swap_remove(index)
}

fn recurrence(
    polys: &[FiniteFieldPolynomial],
    two_y_fourth: &FiniteFieldPolynomial,
    n: usize,
) -> FiniteFieldPolynomial {
    let m = n / 2;
    let sq = |n: usize| multiply(&polys[n], &polys[n]);
    if n.is_multiple_of(2) {
        // Cancelling the explicit 2y factors makes the even recurrence parity-independent.
        let left = multiply(&polys[m + 2], &sq(m - 1));
        let right = multiply(&polys[m - 2], &sq(m + 1));
        multiply(&polys[m], &subtract(&left, &right))
    } else {
        let left = multiply(&multiply(&polys[m + 2], &polys[m]), &sq(m));
        let right = multiply(&multiply(&polys[m - 1], &polys[m + 1]), &sq(m + 1));
        if m.is_multiple_of(2) {
            subtract(&multiply(two_y_fourth, &left), &right)
        } else {
            subtract(&left, &multiply(two_y_fourth, &right))
        }
    }
}

fn polynomial(field: PrimeField, coefficients: &[u64]) -> FiniteFieldPolynomial {
    FiniteFieldPolynomial::from_coefficients(field, coefficients)
        .expect("fixed-degree seed fits the polynomial bound")
}

fn multiply(a: &FiniteFieldPolynomial, b: &FiniteFieldPolynomial) -> FiniteFieldPolynomial {
    a.multiply(b)
        .expect("division-polynomial recurrence stays in one field and within the degree bound")
}

fn subtract(a: &FiniteFieldPolynomial, b: &FiniteFieldPolynomial) -> FiniteFieldPolynomial {
    a.subtract(b)
        .expect("division-polynomial recurrence stays in one field")
}
