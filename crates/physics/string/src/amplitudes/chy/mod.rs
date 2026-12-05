//! Exact genus-zero Cachazo–He–Yuan equations at four and five points.
//!
//! Legs are zero-indexed. We fix `z[0] = ∞`, `z[1] = 0`, and `z[n-1] = 1`,
//! and pass the remaining punctures in leg order. The validated Mandelstam
//! invariants obey `s[i,j] = s[j,i]`, `s[i,i] = 0`, and `sum_j s[i,j] = 0`.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use super::klt::Mandelstam;

mod residue;

use residue::QuadraticQuotient;

/// Four- or five-point massless kinematics in the fixed CHY gauge.
#[derive(Debug)]
pub struct ChyKinematics<'a> {
    mandelstam: &'a Mandelstam,
}

/// Monic univariate polynomial obtained by clearing scattering-equation poles.
/// Its roots are candidates: coincident punctures lie outside the CHY domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChyEliminant {
    coefficients: Vec<BigRational>,
    parameter: usize,
    recovery: Option<[BigRational; 2]>,
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ChyError {
    #[error("CHY expects four or five legs, got {0}")]
    UnsupportedMultiplicity(usize),
    #[error("expected {expected} free punctures, got {actual}")]
    WrongPunctureCount { expected: usize, actual: usize },
    #[error("punctures {first} and {second} coincide")]
    CoincidentPunctures { first: usize, second: usize },
    #[error("the cleared equations do not yield a nonzero univariate eliminant")]
    DegenerateElimination,
    #[error("expected an eliminant of degree {expected} for the total residue, got {actual}")]
    EliminantDegreeDrop { expected: usize, actual: usize },
    #[error("the punctures do not satisfy the scattering equations")]
    NotASolution,
    #[error("the reduced Jacobian vanishes at this solution")]
    SingularJacobian,
    #[error("a Parke–Taylor order must be a permutation of all legs")]
    InvalidCyclicOrder,
}

impl<'a> ChyKinematics<'a> {
    /// Borrow validated Mandelstam kinematics of the supported multiplicity.
    pub fn new(mandelstam: &'a Mandelstam) -> Result<Self, ChyError> {
        match mandelstam.leg_count() {
            4 | 5 => Ok(Self { mandelstam }),
            n => Err(ChyError::UnsupportedMultiplicity(n)),
        }
    }

    /// Evaluate `E[i] = sum_{j≠i, j≠0} s[i,j] / (z[i] - z[j])` for the free legs.
    /// This rejects coincident punctures even when their channel invariant is zero.
    pub fn scattering_equations(&self, free: &[BigRational]) -> Result<Vec<BigRational>, ChyError> {
        let finite = self.finite_punctures(free)?;
        Ok((2..finite.len())
            .map(|i| self.equation(&finite, i))
            .collect())
    }

    /// Eliminate to `z[2]` unless only `z[2]` can be solved from the linear
    /// equation, in which case the five-point parameter is `z[3]`.
    /// Degree drops are retained (`1` denotes no roots); an identically zero
    /// eliminant or loss of the linear equation returns `DegenerateElimination`.
    pub fn eliminant(&self) -> Result<ChyEliminant, ChyError> {
        if self.mandelstam.leg_count() == 4 {
            let c = self.s(0, 3).clone();
            let a = self.s(0, 2).clone();
            ChyEliminant::monic(vec![c, a], 2, None)
        } else {
            self.five_point_eliminant()
        }
    }

    /// Enumerate distinct rational solutions in ascending parameter order.
    /// Non-rational roots are represented by [`Self::eliminant`] but not returned
    /// here. Candidates are checked against the original rational equations.
    pub fn rational_solutions(&self) -> Result<Vec<Vec<BigRational>>, ChyError> {
        let eliminant = self.eliminant()?;
        let mut solutions = Vec::new();
        for root in eliminant.rational_roots() {
            let free = eliminant.coordinates(root);
            match self.scattering_equations(&free) {
                Ok(equations) if equations.iter().all(Zero::is_zero) => solutions.push(free),
                Ok(_) | Err(ChyError::CoincidentPunctures { .. }) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(solutions)
    }

    /// Determinant of `∂E[i]/∂z[j]` over the free legs, including off shell.
    pub fn jacobian_determinant(&self, free: &[BigRational]) -> Result<BigRational, ChyError> {
        Ok(self.jacobian_at(&self.finite_punctures(free)?))
    }

    /// Local double-partial residue for the product of two Parke–Taylor factors.
    /// Both orders must be permutations of all legs. The convention is
    /// `PT(order) = 1/∏(z[i] - z[next])` and the denominator is `det(∂E/∂z)`
    /// with the positive squared gauge factor `(z[0,1] z[1,n-1] z[n-1,0])²`
    /// in the numerator before taking `z[0] → ∞`. No extra sign is applied.
    /// A collision, a nonzero equation, or a zero Jacobian is not a simple residue.
    pub fn double_partial_residue(
        &self,
        free: &[BigRational],
        left: &[usize],
        right: &[usize],
    ) -> Result<BigRational, ChyError> {
        let finite = self.finite_punctures(free)?;
        if (2..finite.len()).any(|i| !self.equation(&finite, i).is_zero()) {
            return Err(ChyError::NotASolution);
        }
        let jacobian = self.jacobian_at(&finite);
        if jacobian.is_zero() {
            return Err(ChyError::SingularJacobian);
        }
        Ok((jacobian
            * parke_taylor_product(&finite, left)?
            * parke_taylor_product(&finite, right)?)
        .recip())
    }

    /// Sum the simple residues for the chosen orders, including non-rational roots.
    /// The five-point sum is a rational trace in the quadratic quotient algebra.
    /// Rejects kinematics with a degree drop, collisions, or a repeated root.
    pub fn total_double_partial_residue(
        &self,
        left: &[usize],
        right: &[usize],
    ) -> Result<BigRational, ChyError> {
        let eliminant = self.eliminant()?;
        if self.mandelstam.leg_count() == 4 {
            self.double_partial_residue(&[eliminant.linear_root()?], left, right)
        } else {
            // A swapped projection fixes z[2], so only the un-swapped
            // projection can yield the quadratic required for the trace.
            let scale = self.s(0, 2) * self.pair_with_infinity(2, 3);
            eliminant.five_point_residue_trace(scale, left, right)
        }
    }

    fn five_point_eliminant(&self) -> Result<ChyEliminant, ChyError> {
        // Taking the z(z-1) moment of E yields -F, with
        // F = sum_i s[0,i] z[i]. Adding (sum_i z[i] - 1) F to the
        // z²(z-1) moment gives G = sum_{i<j} (s[0,i]+s[0,j]+s[i,j]) z[i] z[j].
        // On distinct punctures the two moment rows are independent.
        let c = self.s(0, 4);
        let (x, y) = if !self.s(0, 3).is_zero() {
            (2, 3)
        } else if !self.s(0, 2).is_zero() {
            (3, 2)
        } else {
            return ChyEliminant::monic(vec![c.clone()], 2, None);
        };
        let intercept = -c / self.s(0, y);
        let slope = -self.s(0, x) / self.s(0, y);
        let xy = self.pair_with_infinity(x, y);
        let x_only = self.pair_with_infinity(x, 4);
        let y_only = self.pair_with_infinity(y, 4);
        ChyEliminant::monic(
            vec![
                &y_only * &intercept,
                x_only + &xy * &intercept + y_only * &slope,
                xy * &slope,
            ],
            x,
            Some([intercept, slope]),
        )
    }

    fn finite_punctures(&self, free: &[BigRational]) -> Result<Vec<BigRational>, ChyError> {
        let expected = self.mandelstam.leg_count() - 3;
        if free.len() != expected {
            return Err(ChyError::WrongPunctureCount {
                expected,
                actual: free.len(),
            });
        }
        let finite: Vec<_> = std::iter::once(BigRational::zero())
            .chain(free.iter().cloned())
            .chain(std::iter::once(BigRational::one()))
            .collect();
        for (i, z) in finite.iter().enumerate() {
            if let Some(j) = finite[..i].iter().position(|other| other == z) {
                return Err(ChyError::CoincidentPunctures {
                    first: j + 1,
                    second: i + 1,
                });
            }
        }
        Ok(finite)
    }

    fn equation(&self, finite: &[BigRational], i: usize) -> BigRational {
        (1..=finite.len())
            .filter(|&j| i != j)
            .map(|j| self.s(i, j) / (&finite[i - 1] - &finite[j - 1]))
            .sum()
    }

    fn jacobian_at(&self, finite: &[BigRational]) -> BigRational {
        let entry = |i: usize, j: usize| self.s(i, j) / (&finite[i - 1] - &finite[j - 1]).pow(2);
        let diagonal = |i| -> BigRational {
            -(1..=finite.len())
                .filter(|&j| i != j)
                .map(|j| entry(i, j))
                .sum::<BigRational>()
        };
        if finite.len() == 3 {
            diagonal(2)
        } else {
            diagonal(2) * diagonal(3) - entry(2, 3).pow(2)
        }
    }

    fn pair_with_infinity(&self, i: usize, j: usize) -> BigRational {
        self.s(0, i) + self.s(0, j) + self.s(i, j)
    }

    fn s(&self, i: usize, j: usize) -> &BigRational {
        self.mandelstam.invariant_at(i, j)
    }
}

impl ChyEliminant {
    /// Coefficients in increasing powers of the parameter.
    #[must_use]
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Zero-based index of the free puncture used as the parameter.
    #[must_use]
    pub fn parameter_puncture(&self) -> usize {
        self.parameter
    }

    /// `[intercept, slope]` for the other free puncture at five points,
    /// or `None` if there is no second puncture or no root to recover.
    #[must_use]
    pub fn affine_recovery(&self) -> Option<&[BigRational; 2]> {
        self.recovery.as_ref()
    }

    fn monic(
        mut coefficients: Vec<BigRational>,
        parameter: usize,
        recovery: Option<[BigRational; 2]>,
    ) -> Result<Self, ChyError> {
        while coefficients.last().is_some_and(Zero::is_zero) {
            coefficients.pop();
        }
        let leading = coefficients
            .last()
            .ok_or(ChyError::DegenerateElimination)?
            .clone();
        for coefficient in &mut coefficients {
            *coefficient /= &leading;
        }
        let recovery = if coefficients.len() == 1 {
            None
        } else {
            recovery
        };
        Ok(Self {
            coefficients,
            parameter,
            recovery,
        })
    }

    fn rational_roots(&self) -> Vec<BigRational> {
        match self.coefficients.as_slice() {
            [c, _] => vec![-c],
            [c, b, _] => {
                let discriminant = quadratic_discriminant(c, b);
                let Some(root) = rational_sqrt(discriminant) else {
                    return Vec::new();
                };
                let two = BigRational::from_integer(2.into());
                if root.is_zero() {
                    vec![-b / two]
                } else {
                    vec![(-b - &root) / &two, (-b + root) / two]
                }
            }
            _ => Vec::new(),
        }
    }

    fn linear_root(&self) -> Result<BigRational, ChyError> {
        match self.coefficients.as_slice() {
            [constant, _] => Ok(-constant),
            _ => Err(self.degree_drop(1)),
        }
    }

    fn five_point_residue_trace(
        &self,
        scale: BigRational,
        left: &[usize],
        right: &[usize],
    ) -> Result<BigRational, ChyError> {
        let ([constant, linear, _], Some(recovery)) =
            (self.coefficients.as_slice(), &self.recovery)
        else {
            return Err(self.degree_drop(2));
        };
        let quotient = QuadraticQuotient::new(constant, linear);
        let (zero, one) = (BigRational::zero(), BigRational::one());
        let z = [
            [zero.clone(), zero.clone()],
            [zero.clone(), one.clone()],
            recovery.clone(),
            [one.clone(), zero.clone()],
        ];
        let difference =
            |i: usize, j: usize| [&z[i - 1][0] - &z[j - 1][0], &z[i - 1][1] - &z[j - 1][1]];
        let mut numerator = [-&one, zero.clone()];
        for i in 1..4 {
            for j in i + 1..=4 {
                let delta = difference(i, j);
                if quotient.norm(&delta).is_zero() {
                    return Err(ChyError::CoincidentPunctures {
                        first: i,
                        second: j,
                    });
                }
                numerator = quotient.multiply(&numerator, &delta);
            }
        }
        // At a root, det d(F,G) = (x-y)x(x-1)y(y-1) det d(E₂,E₃).
        // Also det d(F,G) = -F_y d[G(x,y(x))]/dx = scale P'(x).
        // The signed Vandermonde above is (x-y)x(x-1)y(y-1). The sum of
        // f(r)/P'(r) over the roots r is the linear coefficient of f mod P.
        if quadratic_discriminant(constant, linear).is_zero() {
            return Err(ChyError::SingularJacobian);
        }
        let denominator = parke_taylor_edges(5, left)?
            .chain(parke_taylor_edges(5, right)?)
            .fold([scale, zero], |product, (i, j)| {
                quotient.multiply(&product, &difference(i, j))
            });
        Ok(quotient.ratio_linear_coefficient(&numerator, &denominator))
    }

    fn degree_drop(&self, expected: usize) -> ChyError {
        ChyError::EliminantDegreeDrop {
            expected,
            actual: self.coefficients.len() - 1,
        }
    }

    fn coordinates(&self, root: BigRational) -> Vec<BigRational> {
        match &self.recovery {
            Some([intercept, slope]) => {
                let other = intercept + slope * &root;
                if self.parameter == 2 {
                    vec![root, other]
                } else {
                    vec![other, root]
                }
            }
            None => vec![root],
        }
    }
}

fn parke_taylor_product(finite: &[BigRational], order: &[usize]) -> Result<BigRational, ChyError> {
    Ok(parke_taylor_edges(finite.len() + 1, order)?
        .map(|(i, j)| &finite[i - 1] - &finite[j - 1])
        .product())
}

fn parke_taylor_edges(
    n: usize,
    order: &[usize],
) -> Result<impl Iterator<Item = (usize, usize)> + '_, ChyError> {
    if order.len() != n {
        return Err(ChyError::InvalidCyclicOrder);
    }
    let mut seen = [false; 5];
    for &leg in order {
        if leg >= n || std::mem::replace(&mut seen[leg], true) {
            return Err(ChyError::InvalidCyclicOrder);
        }
    }
    // The two edges at infinity contribute -z[0]² per cyclic order; both
    // factors cancel against the squared gauge factor in the residue.
    Ok(order
        .iter()
        .copied()
        .zip(order.iter().copied().cycle().skip(1))
        .filter(|&(i, j)| i != 0 && j != 0))
}

fn quadratic_discriminant(constant: &BigRational, linear: &BigRational) -> BigRational {
    linear.pow(2) - constant * BigRational::from_integer(4.into())
}

fn rational_sqrt(value: BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let (numerator, denominator) = value.into_raw();
    let num_root = numerator.sqrt();
    let den_root = denominator.sqrt();
    (&num_root * &num_root == numerator && &den_root * &den_root == denominator)
        .then(|| BigRational::new(num_root, den_root))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_points_give_the_linear_root_and_diagonal_residue() {
        let mandelstam = four_point(3, 2);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        let eliminant = chy.eliminant().unwrap();
        assert_eq!(eliminant.parameter_puncture(), 2);
        assert_eq!(eliminant.coefficients(), &[q(-2, 5), integer(1)]);
        assert_eq!(eliminant.affine_recovery(), None);
        assert_eq!(chy.scattering_equations(&[q(1, 2)]).unwrap(), [integer(-2)]);

        let root = [q(2, 5)];
        assert_eq!(chy.rational_solutions().unwrap(), [root.to_vec()]);
        assert_eq!(chy.scattering_equations(&root).unwrap(), [integer(0)]);
        assert_eq!(chy.jacobian_determinant(&root).unwrap(), q(-125, 6));
        let order = [0, 1, 2, 3];
        // For E_i = +sum s_ij/z_ij, the four-point diagonal has a minus sign.
        assert_eq!(
            chy.double_partial_residue(&root, &order, &order).unwrap(),
            -q(1, 2) - q(1, 3),
        );
        assert_eq!(
            chy.double_partial_residue(&root, &order, &[0, 1, 3, 2])
                .unwrap(),
            q(1, 3),
        );
    }

    #[test]
    fn five_point_roots_satisfy_both_equations_and_sum_to_planar_diagrams() {
        let mandelstam = five_point([9, 2, 3, 4, -10]);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        let eliminant = chy.eliminant().unwrap();
        assert_eq!(eliminant.parameter_puncture(), 2);
        assert_eq!(eliminant.coefficients(), &[q(5, 7), q(-33, 14), integer(1)]);
        assert_eq!(eliminant.affine_recovery(), Some(&[q(5, 4), q(7, 8)]));
        assert_eq!(
            chy.scattering_equations(&[integer(2), integer(4)]).unwrap(),
            [q(3, 2), q(-11, 12)],
        );
        let solutions = chy.rational_solutions().unwrap();
        assert_eq!(
            solutions,
            [vec![q(5, 14), q(25, 16)], vec![integer(2), integer(3)]]
        );
        let order = [0, 1, 2, 3, 4];
        let mut total = integer(0);
        for solution in solutions {
            assert_eq!(
                chy.scattering_equations(&solution).unwrap(),
                [integer(0), integer(0)]
            );
            let residue = chy
                .double_partial_residue(&solution, &order, &order)
                .unwrap();
            let rotated = [2, 3, 4, 0, 1];
            let reversed = [4, 3, 2, 1, 0];
            assert_eq!(
                chy.double_partial_residue(&solution, &rotated, &order)
                    .unwrap(),
                residue
            );
            assert_eq!(
                chy.double_partial_residue(&solution, &order, &reversed)
                    .unwrap(),
                -&residue
            );
            total += residue;
        }
        // Five independent planar cubic diagrams: 1/(s_i,i+1 s_i+2,i+3).
        assert_eq!(total, q(1, 27) + q(1, 8) - q(1, 30) + q(1, 36) - q(1, 20));
        assert_eq!(
            chy.total_double_partial_residue(&order, &order).unwrap(),
            total
        );
    }

    #[test]
    fn denominator_clearing_does_not_admit_a_colliding_root() {
        let mandelstam = five_point([3, 0, 2, 4, 5]);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        let eliminant = chy.eliminant().unwrap();
        assert_eq!(eliminant.coefficients(), &[integer(0), q(1, 2), integer(1)]);
        assert_eq!(chy.rational_solutions().unwrap(), [vec![q(-1, 2), q(1, 2)]]);
        assert_eq!(
            chy.scattering_equations(&[integer(0), q(5, 9)]),
            Err(ChyError::CoincidentPunctures {
                first: 1,
                second: 2
            }),
        );
        assert_eq!(
            chy.scattering_equations(&[q(1, 2), q(1, 2)]),
            Err(ChyError::CoincidentPunctures {
                first: 2,
                second: 3
            }),
        );
    }

    #[test]
    fn a_vanishing_projection_coefficient_switches_the_parameter() {
        let mandelstam = five_point([2, 5, 3, 4, 1]);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        let eliminant = chy.eliminant().unwrap();
        assert_eq!(eliminant.parameter_puncture(), 3);
        assert_eq!(eliminant.coefficients(), &[q(-7, 15), integer(1)]);
        assert_eq!(eliminant.affine_recovery(), Some(&[q(1, 3), integer(0)]));
        assert_eq!(chy.rational_solutions().unwrap(), [vec![q(1, 3), q(7, 15)]]);
    }

    #[test]
    fn constant_and_identically_zero_eliminants_are_not_confused() {
        for mandelstam in [four_point(-1, 1), five_point([1, 2, 3, 3, -1])] {
            let chy = ChyKinematics::new(&mandelstam).unwrap();
            assert_eq!(chy.eliminant().unwrap().coefficients(), &[integer(1)]);
            assert!(chy.rational_solutions().unwrap().is_empty());
        }
        for mandelstam in [four_point(0, 0), five_point([0, 1, 2, 1, 0])] {
            let chy = ChyKinematics::new(&mandelstam).unwrap();
            assert_eq!(chy.eliminant(), Err(ChyError::DegenerateElimination));
        }
    }

    #[test]
    fn repeated_root_is_a_solution_but_not_a_simple_residue() {
        let mandelstam = five_point([4, 4, 1, 4, -4]);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        let root = [integer(2), integer(3)];
        let order = [0, 1, 2, 3, 4];
        assert_eq!(
            chy.eliminant().unwrap().coefficients(),
            &[integer(4), integer(-4), integer(1)]
        );
        assert_eq!(chy.rational_solutions().unwrap(), [root.to_vec()]);
        assert_eq!(chy.jacobian_determinant(&root).unwrap(), integer(0));
        assert_eq!(
            chy.double_partial_residue(&root, &order, &order),
            Err(ChyError::SingularJacobian)
        );
    }

    #[test]
    fn nonsplit_quadratic_has_an_exact_global_residue_without_rational_roots() {
        let mandelstam = five_point([2, 3, 5, 7, 12]);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        // The primitive quadratic 9x² + 19x - 18 has nonsquare discriminant 1009.
        assert_eq!(
            chy.eliminant().unwrap().coefficients(),
            &[integer(-2), q(19, 9), integer(1)]
        );
        assert!(chy.rational_solutions().unwrap().is_empty());
        let order = [0, 1, 2, 3, 4];
        let other = [0, 1, 2, 4, 3];
        assert_eq!(
            chy.total_double_partial_residue(&order, &order).unwrap(),
            q(1, 10) + q(1, 21) + q(1, 60) + q(1, 14) + q(1, 36),
        );
        assert_eq!(
            chy.total_double_partial_residue(&order, &other).unwrap(),
            -q(1, 14) - q(1, 21),
        );
    }

    #[test]
    fn public_boundaries_reject_invalid_kinematics_coordinates_and_orders() {
        let six_legs = Mandelstam::new(vec![vec![integer(0); 6]; 6]).unwrap();
        assert!(matches!(
            ChyKinematics::new(&six_legs),
            Err(ChyError::UnsupportedMultiplicity(6))
        ));

        let mandelstam = four_point(3, 2);
        let chy = ChyKinematics::new(&mandelstam).unwrap();
        assert_eq!(
            chy.scattering_equations(&[]),
            Err(ChyError::WrongPunctureCount {
                expected: 1,
                actual: 0
            })
        );
        let order = [0, 1, 2, 3];
        assert_eq!(
            chy.double_partial_residue(&[q(1, 2)], &order, &order),
            Err(ChyError::NotASolution)
        );
        for invalid in [&[0, 1, 2][..], &[0, 1, 2, 2], &[0, 1, 2, 4]] {
            assert_eq!(
                chy.double_partial_residue(&[q(2, 5)], &order, invalid),
                Err(ChyError::InvalidCyclicOrder)
            );
        }
    }

    #[test]
    fn total_residue_rejects_degree_drops_boundary_roots_and_multiple_roots() {
        let order = [0, 1, 2, 3, 4];
        for (channels, error) in [
            (
                [2, 5, 3, 4, 1],
                ChyError::EliminantDegreeDrop {
                    expected: 2,
                    actual: 1,
                },
            ),
            (
                [3, 0, 2, 4, 5],
                ChyError::CoincidentPunctures {
                    first: 1,
                    second: 2,
                },
            ),
            ([4, 4, 1, 4, -4], ChyError::SingularJacobian),
        ] {
            let mandelstam = five_point(channels);
            let chy = ChyKinematics::new(&mandelstam).unwrap();
            assert_eq!(chy.total_double_partial_residue(&order, &order), Err(error));
        }
    }

    fn four_point(a: i64, b: i64) -> Mandelstam {
        let c = -a - b;
        fixture([[0, a, c, b], [a, 0, b, c], [c, b, 0, a], [b, c, a, 0]])
    }

    fn five_point([a, b, c, d, e]: [i64; 5]) -> Mandelstam {
        let s02 = d - a - b;
        let s13 = e - b - c;
        let s24 = a - c - d;
        let s03 = b - d - e;
        let s14 = c - e - a;
        fixture([
            [0, a, s02, s03, e],
            [a, 0, b, s13, s14],
            [s02, b, 0, c, s24],
            [s03, s13, c, 0, d],
            [e, s14, s24, d, 0],
        ])
    }

    fn fixture<const N: usize>(entries: [[i64; N]; N]) -> Mandelstam {
        Mandelstam::new(
            entries
                .into_iter()
                .map(|row| row.map(integer).into())
                .collect(),
        )
        .unwrap()
    }

    fn integer(i: i64) -> BigRational {
        BigRational::from_integer(i.into())
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
