//! Wilson hopping and Clover field-strength vertices with explicit color order.

use symrs_core::Expr;

use super::spin;
use super::{
    FermionAction, Matrix4, Momentum, PerturbationError, check_direction, cosine, half, i, matrix4,
    sine, square,
};

impl FermionAction {
    /// Coefficient of T_a A^a_mu(k) in D(p+k,p), for U_mu = exp(i g A_mu).
    /// Gluon momentum enters the quark line. No overall Feynman-rule minus sign is included.
    pub fn quark_gluon_vertex(
        &self,
        momentum: &Momentum,
        gluon_momentum: &Momentum,
        direction: usize,
        coupling: &Expr,
    ) -> Result<Matrix4, PerturbationError> {
        check_direction(direction)?;
        let (r, clover) = self.wilson_parameters()?;
        let average = &momentum[direction] + half() * &gluon_momentum[direction];
        let scalar = coupling * r * sine(&average);
        let vector = coupling * cosine(&average);
        let hopping = matrix4(|row, col| {
            if row == col {
                scalar.clone()
            } else {
                spin::i_gamma_entry(direction, row, col) * &vector
            }
        });
        let Some(c_sw) = clover.filter(|value| !value.is_zero()) else {
            return Ok(hopping);
        };
        let field_strength = |loop_: &CloverLoop| {
            loop_
                .iter()
                .filter(|link| link.direction == direction)
                .map(|link| i64::from(link.sign) * phase(&link.angle(gluon_momentum), false))
                .sum::<Expr>()
        };
        let factor = -Expr::rational(1, 8)? * c_sw * coupling;
        Ok(add_clover(hopping, &factor, field_strength))
    }

    /// Ordered coefficient of T_a T_b A^a_mu(k) A^b_nu(l) in D(p+k+l,p).
    /// Both gluon momenta enter the quark line. Exchange the two gluons for the
    /// opposite color ordering. Includes the 1/2! on the same Wilson link, but no
    /// overall Feynman-rule minus sign. Clover trace subtraction vanishes at this order.
    pub fn quark_two_gluon_vertex(
        &self,
        momentum: &Momentum,
        first_gluon_momentum: &Momentum,
        second_gluon_momentum: &Momentum,
        directions: (usize, usize),
        coupling: &Expr,
    ) -> Result<Matrix4, PerturbationError> {
        let (first, second) = directions;
        check_direction(first)?;
        check_direction(second)?;
        let (r, clover) = self.wilson_parameters()?;
        let coupling_squared = square(coupling);
        let hopping = if first == second {
            let average = &momentum[first]
                + half() * (&first_gluon_momentum[first] + &second_gluon_momentum[first]);
            let scalar = half() * &coupling_squared * r * cosine(&average);
            let vector = -half() * &coupling_squared * sine(&average);
            matrix4(|row, col| {
                if row == col {
                    scalar.clone()
                } else {
                    spin::i_gamma_entry(first, row, col) * &vector
                }
            })
        } else {
            matrix4(|_, _| Expr::integer(0))
        };
        let Some(c_sw) = clover.filter(|value| !value.is_zero()) else {
            return Ok(hopping);
        };
        let field_strength = |loop_: &CloverLoop| {
            let mut coefficient = Expr::integer(0);
            for (index, left) in loop_.iter().enumerate() {
                for right in &loop_[index + 1..] {
                    let sign = i64::from(left.sign * right.sign);
                    if left.direction == first && right.direction == second {
                        let angle =
                            left.angle(first_gluon_momentum) + right.angle(second_gluon_momentum);
                        coefficient += sign * phase(&angle, true);
                    }
                    if right.direction == first && left.direction == second {
                        let angle =
                            right.angle(first_gluon_momentum) + left.angle(second_gluon_momentum);
                        coefficient -= sign * phase(&angle, true);
                    }
                }
            }
            coefficient
        };
        let factor = -Expr::rational(1, 16)? * c_sw * coupling_squared;
        Ok(add_clover(hopping, &factor, field_strength))
    }
}

// The four clover loops point with the same orientation in each mu<nu plane.
// F = (Q-Q^dagger)/(8i), with trace subtraction understood. Its second-order
// coefficient is a sum of commutators from pairs of distinct links in each loop.
fn add_clover(
    mut matrix: Matrix4,
    factor: &Expr,
    field_strength: impl Fn(&CloverLoop) -> Expr,
) -> Matrix4 {
    for mu in 0..4 {
        for nu in mu + 1..4 {
            let coefficient = factor
                * clover_loops(mu, nu)
                    .iter()
                    .map(&field_strength)
                    .sum::<Expr>();
            for (row, entries) in matrix.iter_mut().enumerate() {
                for (col, entry) in entries.iter_mut().enumerate() {
                    *entry += spin::sigma_entry(mu, nu, row, col) * &coefficient;
                }
            }
        }
    }
    matrix
}

type CloverLoop = [Link; 4];

struct Link {
    direction: usize,
    sign: i8,
    midpoint_twice: [i8; 4],
}

impl Link {
    fn angle(&self, momentum: &Momentum) -> Expr {
        half()
            * self
                .midpoint_twice
                .iter()
                .zip(momentum)
                .filter(|(distance, _)| **distance != 0)
                .map(|(&distance, k)| i64::from(distance) * k)
                .sum::<Expr>()
    }
}

fn clover_loops(mu: usize, nu: usize) -> [CloverLoop; 4] {
    [
        (mu, 1, nu, 1),
        (nu, 1, mu, -1),
        (mu, -1, nu, -1),
        (nu, -1, mu, 1),
    ]
    .map(|(first, s, second, t)| {
        let mut coordinate = [0; 4];
        [(first, s), (second, t), (first, -s), (second, -t)].map(|(direction, sign)| {
            let mut midpoint_twice = coordinate;
            midpoint_twice[direction] += sign;
            coordinate[direction] += 2 * sign;
            Link {
                direction,
                sign,
                midpoint_twice,
            }
        })
    })
}

fn phase(angle: &Expr, multiply_i: bool) -> Expr {
    if multiply_i {
        i() * cosine(angle) - sine(angle)
    } else {
        cosine(angle) + i() * sine(angle)
    }
}

#[cfg(test)]
mod tests {
    use super::super::hat_momentum;
    use super::*;
    use symrs::pi;

    #[test]
    fn wilson_ward_identity_with_midpoint_momentum() {
        let wilson = FermionAction::wilson(Expr::integer(0), Expr::integer(1));
        let p = std::array::from_fn(|_| Expr::integer(0));
        let k = [pi(), Expr::integer(0), Expr::integer(0), Expr::integer(0)];
        let d0 = wilson.kernel(&p, None).unwrap();
        let d1 = wilson.kernel(&k, None).unwrap();
        let contracted = wilson
            .quark_gluon_vertex(&p, &k, 0, &Expr::integer(1))
            .unwrap();
        assert_eq!(
            contracted.map(|row| row.map(|entry| &hat_momentum(&k)[0] * entry)),
            matrix4(|i, j| &d1[i][j] - &d0[i][j])
        );
    }

    #[test]
    fn ordered_two_gluon_wilson_and_clover_contact_terms() {
        let wilson = FermionAction::wilson(Expr::integer(0), Expr::integer(1));
        let clover = FermionAction::clover(Expr::integer(0), Expr::integer(1), Expr::integer(1));
        let zero = std::array::from_fn(|_| Expr::integer(0));
        let vertex = |action: &FermionAction, dirs| {
            action
                .quark_two_gluon_vertex(&zero, &zero, &zero, dirs, &Expr::integer(1))
                .unwrap()
        };
        assert_eq!(
            vertex(&wilson, (1, 1)),
            matrix4(|row, col| if row == col { half() } else { Expr::integer(0) })
        );
        assert!(vertex(&wilson, (0, 1)).iter().flatten().all(Expr::is_zero));
        let forward = vertex(&clover, (0, 1));
        let reversed = vertex(&clover, (1, 0));
        assert_eq!(forward[0][0], half() * i());
        assert_eq!(reversed, forward.map(|row| row.map(|entry| -entry)));
    }
}
