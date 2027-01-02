//! Normalized division polynomials over the prime field.

use symrs_algebra::modular::finite_field::{FiniteFieldError, FiniteFieldPolynomial as Poly};

/// Computes ψ_ℓ for an odd auxiliary prime. The even table entries store ψ_n/(2y).
pub(super) fn odd_division_polynomial(
    a: u64,
    b: u64,
    rhs: &Poly,
    ell: u8,
) -> Result<Poly, FiniteFieldError> {
    let field = rhs.field();
    let a2 = field.multiply(a, a);
    let a3 = field.multiply(a2, a);
    let b2 = field.multiply(b, b);
    let psi3 = Poly::from_coefficients(
        field,
        &[
            field.negate(a2),
            field.multiply(12, b),
            field.multiply(6, a),
            0,
            3,
        ],
    )?;
    if ell == 3 {
        return Ok(psi3);
    }
    let u4 = Poly::from_coefficients(
        field,
        &[
            field.negate(field.add(field.multiply(16, b2), field.multiply(2, a3))),
            field.negate(field.multiply(8, field.multiply(a, b))),
            field.negate(field.multiply(10, a2)),
            field.multiply(40, b),
            field.multiply(10, a),
            0,
            2,
        ],
    )?;
    let two_y_to_fourth = rhs
        .multiply(rhs)?
        .multiply(&Poly::from_coefficients(field, &[16])?)?;
    let mut u = vec![
        Poly::zero(field),
        Poly::one(field),
        Poly::one(field),
        psi3,
        u4,
    ];
    for n in 5..=usize::from(ell) {
        let m = n / 2;
        let next = if n.is_multiple_of(2) {
            let left = u[m + 2].multiply(&u[m - 1].multiply(&u[m - 1])?)?;
            let right = u[m - 2].multiply(&u[m + 1].multiply(&u[m + 1])?)?;
            u[m].multiply(&left.subtract(&right)?)?
        } else {
            // Exactly one term contains four even ψ factors, restoring (2y)^4 = 16F².
            let left = u[m + 2].multiply(&u[m].multiply(&u[m])?.multiply(&u[m])?)?;
            let right = u[m - 1].multiply(&u[m + 1].multiply(&u[m + 1])?.multiply(&u[m + 1])?)?;
            if m.is_multiple_of(2) {
                two_y_to_fourth.multiply(&left)?.subtract(&right)?
            } else {
                left.subtract(&two_y_to_fourth.multiply(&right)?)?
            }
        };
        u.push(next);
    }
    Ok(u.swap_remove(usize::from(ell)))
}
