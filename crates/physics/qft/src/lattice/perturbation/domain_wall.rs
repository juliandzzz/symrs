//! Free Shamir domain-wall operator and fifth-coordinate block inverse.

use symrs_core::Expr;

use super::spin;
use super::{Matrix4, Momentum, PerturbationError, inverse_denominator, matrix4, square};

pub(super) struct DomainWall<'a> {
    extent: usize,
    mass: &'a Expr,
    b: Expr,
    sine: &'a Momentum,
}

impl<'a> DomainWall<'a> {
    pub(super) fn new(extent: usize, mass: &'a Expr, b: Expr, sine: &'a Momentum) -> Self {
        Self {
            extent,
            mass,
            b,
            sine,
        }
    }

    // D = i gamma.s + A P_- + A^T P_+, A = b I - upper shift + m E_(last,0).
    pub(super) fn kernel(&self, row: usize, column: usize) -> Matrix4 {
        let minus = self.line_entry(row, column);
        let plus = self.line_entry(column, row);
        let diagonal = row == column;
        let kinetic = diagonal.then(|| spin::dirac(&Expr::integer(0), self.sine));
        matrix4(|i, j| {
            if i == j {
                if i < 2 { plus.clone() } else { minus.clone() }
            } else if let Some(kinetic) = &kinetic {
                kinetic[i][j].clone()
            } else {
                Expr::integer(0)
            }
        })
    }

    pub(super) fn propagator(
        &self,
        row: usize,
        column: usize,
    ) -> Result<Matrix4, PerturbationError> {
        let sine_squared: Expr = self.sine.iter().map(square).sum();
        let last = self.extent - 1;
        if last == 0 {
            let scalar = &self.b + self.mass;
            let inverse = inverse_denominator(&(square(&scalar) + sine_squared))?;
            let conjugate = spin::dirac(&scalar, &self.sine.each_ref().map(|value| -value));
            return Ok(conjugate.map(|row| row.map(|entry| entry * &inverse)));
        }
        // D^-1 = D^dagger (D D^dagger)^-1. The latter inverse is diagonal in
        // chirality: AA^T + s^2 for P_-, and its fifth-axis reversal for P_+.
        let line = InverseLine::new(last, &self.b, self.mass, sine_squared)?;
        let (minus_scalar, minus_kinetic) = self.inverse_components(&line, row, column);
        let (plus_scalar, plus_kinetic) = self.inverse_components(&line, last - row, last - column);
        let negative_sine = self.sine.each_ref().map(|value| -value);
        let slash = spin::dirac(&Expr::integer(0), &negative_sine);
        Ok(matrix4(|i, j| {
            if i == j {
                if i < 2 {
                    plus_scalar.clone()
                } else {
                    minus_scalar.clone()
                }
            } else {
                let coefficient = if j < 2 { &plus_kinetic } else { &minus_kinetic };
                &slash[i][j] * coefficient
            }
        }))
    }

    fn line_entry(&self, row: usize, column: usize) -> Expr {
        let diagonal = if row == column {
            self.b.clone()
        } else {
            Expr::integer(0)
        };
        let boundary = if row == self.extent - 1 && column == 0 {
            self.mass.clone()
        } else {
            Expr::integer(0)
        };
        diagonal + boundary - i64::from(column == row + 1)
    }

    fn inverse_components(&self, line: &InverseLine, row: usize, column: usize) -> (Expr, Expr) {
        let kinetic = line.entry(row, column);
        let neighbor = if row == 0 {
            self.mass * line.entry(line.last, column)
        } else {
            -line.entry(row - 1, column)
        };
        (&self.b * &kinetic + neighbor, kinetic)
    }
}

// The first last-by-last principal block T is tridiagonal with diagonal
// b^2 + 1 + sin(p)^2 and off-diagonal -b. It is positive definite for real p, b.
// Its endpoint-coupling vector v has entries bm at 0 and -b at last-1; they
// are added when last=1. Use continuants for adj(T) and one Schur complement.
struct InverseLine {
    last: usize,
    powers: Vec<Expr>,
    continuants: Vec<Expr>,
    weighted: Vec<Expr>,
    inverse_open_determinant: Expr,
    inverse_determinant: Expr,
}

impl InverseLine {
    fn new(
        last: usize,
        b: &Expr,
        mass: &Expr,
        sine_squared: Expr,
    ) -> Result<Self, PerturbationError> {
        let b_squared = square(b);
        let common = sine_squared + &b_squared;
        let open_diagonal = &common + 1;
        let last_diagonal = common + square(mass);
        let mut continuants = vec![Expr::integer(1), open_diagonal.clone()];
        for length in 2..=last {
            continuants.push(
                &open_diagonal * &continuants[length - 1] - &b_squared * &continuants[length - 2],
            );
        }
        let mut powers = Vec::with_capacity(last);
        powers.push(Expr::integer(1));
        powers.extend(
            (1..last).map(|degree| Expr::pow(b.clone(), degree).expect("the exponent is positive")),
        );
        let corner = b * mass;
        let weighted: Vec<_> = (0..last)
            .map(|row| {
                &corner * adjugate_entry(&powers, &continuants, last, row, 0)
                    - b * adjugate_entry(&powers, &continuants, last, row, last - 1)
            })
            .collect();
        let determinant =
            last_diagonal * &continuants[last] - &corner * &weighted[0] + b * &weighted[last - 1];
        let inverse_determinant = inverse_denominator(&determinant)?;
        let inverse_open_determinant = inverse_denominator(&continuants[last])?;
        Ok(Self {
            last,
            powers,
            continuants,
            weighted,
            inverse_open_determinant,
            inverse_determinant,
        })
    }

    fn entry(&self, row: usize, column: usize) -> Expr {
        if row == self.last && column == self.last {
            return &self.continuants[self.last] * &self.inverse_determinant;
        }
        if row == self.last || column == self.last {
            return -&self.weighted[row.min(column)] * &self.inverse_determinant;
        }
        let adjugate = adjugate_entry(&self.powers, &self.continuants, self.last, row, column);
        let correction = &self.weighted[row] * &self.weighted[column] * &self.inverse_determinant;
        (adjugate + correction) * &self.inverse_open_determinant
    }
}

fn adjugate_entry(
    powers: &[Expr],
    continuants: &[Expr],
    last: usize,
    row: usize,
    column: usize,
) -> Expr {
    &powers[row.abs_diff(column)]
        * &continuants[row.min(column)]
        * &continuants[last - 1 - row.max(column)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{ExactConstant, ExprView};

    #[test]
    fn shamir_boundary_mixing_and_chiral_propagation() {
        let zero = std::array::from_fn(|_| Expr::integer(0));
        let mass = Expr::rational(1, 3).unwrap();
        let dw = DomainWall::new(2, &mass, Expr::rational(-1, 2).unwrap(), &zero);
        let kernel = dw.kernel(0, 1);
        assert_eq!(kernel[0][0], mass);
        assert_eq!(kernel[2][2], Expr::integer(-1));
        let inverse = dw.propagator(0, 1).unwrap();
        assert_eq!(inverse[0][0], Expr::rational(-4, 7).unwrap());
        assert_eq!(inverse[2][2], Expr::rational(12, 7).unwrap());
    }

    #[test]
    fn full_block_inverse_satisfies_both_spin_and_fifth_hopping() {
        let mass = Expr::rational(1, 3).unwrap();
        let b = Expr::rational(3, 5).unwrap();
        let sine = [
            Expr::integer(1),
            Expr::integer(0),
            Expr::integer(0),
            Expr::integer(1),
        ];
        for extent in [1, 2, 4] {
            let dw = DomainWall::new(extent, &mass, b.clone(), &sine);
            let inverse: Vec<_> = (0..extent).map(|s| dw.propagator(s, 0).unwrap()).collect();
            for s in 0..extent {
                let mut product = matrix4(|_, _| Expr::integer(0));
                for (u, inverse_block) in inverse.iter().enumerate() {
                    let kernel = dw.kernel(s, u);
                    for a in 0..4 {
                        for c in 0..4 {
                            product[a][c] += (0..4)
                                .map(|j| multiply_exact(&kernel[a][j], &inverse_block[j][c]))
                                .sum::<Expr>();
                        }
                    }
                }
                assert_eq!(
                    product,
                    matrix4(|a, c| Expr::integer(u8::from(a == c && s == 0)))
                );
            }
        }
    }

    fn multiply_exact(left: &Expr, right: &Expr) -> Expr {
        let imaginary_squared = square(&Expr::exact_constant(ExactConstant::ImaginaryUnit));
        // The core Expr engine treats exact constants as function nodes; give it I^2 = -1.
        let product = left * right;
        let replace = |value: &Expr| {
            if *value == imaginary_squared {
                Expr::integer(-1)
            } else {
                value.clone()
            }
        };
        if let ExprView::Mul(factors) = product.view() {
            Expr::mul(factors.iter().map(replace))
        } else {
            replace(&product)
        }
    }
}
