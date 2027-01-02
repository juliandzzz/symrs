//! Exact rational B-spline bases and cubic interpolating splines.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    RationalFunction, SparseMatrixError, SparseRationalFunctionMatrix, UniPolynomial,
};
use thiserror::Error;

use crate::math::{Piecewise, PiecewiseError, Predicate};
use crate::{Expr, Symbol};

/// Invalid spline inputs or errors from the exact backing solvers.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SplineError {
    /// A degree-`degree` basis function requires at least `degree + 2` knots.
    #[error("{count} knots do not define a B-spline basis of degree {degree}")]
    TooFewKnots { degree: usize, count: usize },
    /// The zero-based B-spline basis index is outside the knot vector.
    #[error("B-spline basis index {index} is outside 0..{count}")]
    BasisIndexOutOfBounds { index: usize, count: usize },
    /// The knot at `index` is smaller than the preceding knot.
    #[error("B-spline knot at index {index} is smaller than the previous knot")]
    DecreasingKnot { index: usize },
    /// The cubic boundary condition requires more data points.
    #[error("cubic spline requires at least {required} data points, got {count}")]
    TooFewDataPoints { count: usize, required: usize },
    /// The cubic spline node at `index` is not strictly greater than its predecessor.
    #[error("cubic spline node at index {index} is not strictly greater than the previous node")]
    NonIncreasingNode { index: usize },
    /// The shared exact sparse solver could not solve the spline system.
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
}

/// Boundary conditions for exact cubic spline interpolation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubicSplineBoundary {
    /// Both endpoint second derivatives are zero.
    Natural,
    /// The endpoint first derivatives equal the supplied slopes.
    Clamped {
        left: BigRational,
        right: BigRational,
    },
    /// The first two segments and the last two segments each coincide as polynomials.
    /// This condition requires at least four nodes.
    NotAKnot,
}

/// One positive-width span and its exact polynomial in the global variable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SplinePiece {
    /// Left endpoint of this span.
    pub start: BigRational,
    /// Right endpoint of this span.
    pub end: BigRational,
    /// Polynomial on this span, using unshifted powers of the input variable.
    pub polynomial: UniPolynomial,
}

/// An exact spline over contiguous rational spans.
/// B-spline bases are zero outside half-open support; cubic interpolants are
/// defined only on their closed node interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Spline {
    pieces: Vec<SplinePiece>,
    zero_extended: bool,
}

impl Spline {
    /// Returns positive-width spans in increasing knot order.
    #[must_use]
    pub fn pieces(&self) -> &[SplinePiece] {
        &self.pieces
    }

    /// Evaluates the spline at a rational point; returns `None` outside a cubic spline's domain.
    #[must_use]
    pub fn evaluate(&self, x: &BigRational) -> Option<BigRational> {
        let index = self.pieces.partition_point(|piece| &piece.start <= x);
        if index != 0 {
            let piece = &self.pieces[index - 1];
            if x < &piece.end || (!self.zero_extended && x == &piece.end) {
                return Some(piece.polynomial.evaluate(x));
            }
        }
        self.zero_extended.then(BigRational::zero)
    }

    /// Converts the same spline to the shared Piecewise representation for a real variable.
    ///
    /// # Errors
    /// Returns an error if Piecewise construction is cancelled or allocation fails.
    pub fn to_piecewise(&self, variable: &Symbol) -> Result<Piecewise, PiecewiseError> {
        let x = Expr::from(variable);
        let x_minus = |endpoint: &BigRational| Expr::add([x.clone(), Expr::from(-endpoint)]);
        let exclude_right = self
            .pieces
            .last()
            .filter(|_| self.zero_extended)
            .map(|piece| {
                (
                    Expr::integer(0),
                    Predicate::nonnegative(x_minus(&piece.end)),
                )
            });
        // Reverse order assigns each shared endpoint to the span starting there.
        let spans = self.pieces.iter().rev().map(|piece| {
            (
                piece.polynomial.to_polynomial(variable).to_expr(),
                Predicate::nonnegative(Expr::mul([
                    Expr::integer(-1),
                    x_minus(&piece.start),
                    x_minus(&piece.end),
                ])),
            )
        });
        Piecewise::new(
            exclude_right.into_iter().chain(spans),
            self.zero_extended.then(|| Expr::integer(0)),
        )
    }
}

/// Builds one exact, zero-based Cox–de Boor B-spline basis function.
/// Uses half-open degree-zero spans. Equal knots contribute no span, and a
/// recurrence term with zero denominator contributes zero.
/// The complete basis sums to one on `[t_degree, t_count)`, where the
/// number of basis functions `count` is `knots.len() - degree - 1`.
///
/// # Errors
/// Returns an error for too few knots, a decreasing knot, or an out-of-range index.
pub fn bspline_basis(
    knots: &[BigRational],
    degree: usize,
    index: usize,
) -> Result<Spline, SplineError> {
    let count = knots
        .len()
        .checked_sub(degree)
        .filter(|&count| count >= 2)
        .ok_or(SplineError::TooFewKnots {
            degree,
            count: knots.len(),
        })?
        - 1;
    if index >= count {
        return Err(SplineError::BasisIndexOutOfBounds { index, count });
    }
    if let Some(position) = knots.windows(2).position(|pair| pair[0] > pair[1]) {
        return Err(SplineError::DecreasingKnot {
            index: position + 1,
        });
    }
    let local = &knots[index..index + degree + 2];
    let pieces = local
        .windows(2)
        .enumerate()
        .filter(|(_, span)| span[0] < span[1])
        .map(|(i, span)| SplinePiece {
            start: span[0].clone(),
            end: span[1].clone(),
            polynomial: cox_de_boor_piece(local, degree, i),
        })
        .collect();
    Ok(Spline {
        pieces,
        zero_extended: true,
    })
}

/// Interpolates `(node, value)` data with an exact piecewise cubic of class `C²`.
///
/// # Errors
/// Returns an error if nodes are not strictly increasing, there are fewer than two
/// nodes (four for not-a-knot), or the exact sparse matrix solver fails.
pub fn cubic_spline(
    points: &[(BigRational, BigRational)],
    boundary: CubicSplineBoundary,
) -> Result<Spline, SplineError> {
    let required = if boundary == CubicSplineBoundary::NotAKnot {
        4
    } else {
        2
    };
    if points.len() < required {
        return Err(SplineError::TooFewDataPoints {
            count: points.len(),
            required,
        });
    }
    if let Some(position) = points.windows(2).position(|pair| pair[0].0 >= pair[1].0) {
        return Err(SplineError::NonIncreasingNode {
            index: position + 1,
        });
    }
    let widths: Vec<_> = points
        .windows(2)
        .map(|pair| &pair[1].0 - &pair[0].0)
        .collect();
    let slopes: Vec<_> = points
        .windows(2)
        .zip(&widths)
        .map(|(pair, width)| (&pair[1].1 - &pair[0].1) / width)
        .collect();
    let second = cubic_second_derivatives(&widths, &slopes, boundary)?;
    let pieces = points
        .windows(2)
        .zip(second.windows(2))
        .zip(widths.iter().zip(&slopes))
        .map(|((pair, second), (width, slope))| cubic_piece(pair, second, width, slope))
        .collect();
    Ok(Spline {
        pieces,
        zero_extended: false,
    })
}

fn cox_de_boor_piece(knots: &[BigRational], degree: usize, span: usize) -> UniPolynomial {
    let mut row = vec![UniPolynomial::zero(); degree + 1];
    row[span] = UniPolynomial::one();
    for order in 1..=degree {
        for i in 0..=degree - order {
            let left_width = &knots[i + order] - &knots[i];
            let right_width = &knots[i + order + 1] - &knots[i + 1];
            let mut value = UniPolynomial::zero();
            if !left_width.is_zero() {
                let affine = UniPolynomial::from_coefficients([-&knots[i], BigRational::one()]);
                value += (&row[i] * affine).scale(&left_width.recip());
            }
            if !right_width.is_zero() {
                let affine = UniPolynomial::from_coefficients([
                    knots[i + order + 1].clone(),
                    -BigRational::one(),
                ]);
                value += (&row[i + 1] * affine).scale(&right_width.recip());
            }
            row[i] = value;
        }
    }
    row.into_iter()
        .next()
        .expect("Cox–de Boor starts with at least one span")
}

fn cubic_second_derivatives(
    h: &[BigRational],
    slopes: &[BigRational],
    boundary: CubicSplineBoundary,
) -> Result<Vec<BigRational>, SparseMatrixError> {
    let last = h.len();
    let mut lhs = Vec::new();
    let mut rhs = vec![BigRational::zero(); last + 1];
    let mut row =
        |index: usize, first: usize, coefficients: Vec<BigRational>, value: BigRational| {
            lhs.extend(
                coefficients
                    .into_iter()
                    .enumerate()
                    .map(|(i, coefficient)| {
                        (
                            index,
                            first + i,
                            RationalFunction::from_rational(coefficient),
                        )
                    }),
            );
            rhs[index] = value;
        };
    let two = rational_integer(2);
    let six = rational_integer(6);
    for i in 1..last {
        row(
            i,
            i - 1,
            vec![h[i - 1].clone(), &two * (&h[i - 1] + &h[i]), h[i].clone()],
            &six * (&slopes[i] - &slopes[i - 1]),
        );
    }
    match boundary {
        CubicSplineBoundary::Natural => {
            row(0, 0, vec![BigRational::one()], BigRational::zero());
            row(last, last, vec![BigRational::one()], BigRational::zero());
        }
        CubicSplineBoundary::Clamped { left, right } => {
            row(
                0,
                0,
                vec![&two * &h[0], h[0].clone()],
                &six * (&slopes[0] - left),
            );
            row(
                last,
                last - 1,
                vec![h[last - 1].clone(), two * &h[last - 1]],
                six * (right - &slopes[last - 1]),
            );
        }
        CubicSplineBoundary::NotAKnot => {
            for (endpoint, i) in [(0, 0), (last, last - 2)] {
                row(
                    endpoint,
                    i,
                    vec![h[i + 1].clone(), -(&h[i] + &h[i + 1]), h[i].clone()],
                    BigRational::zero(),
                );
            }
        }
    }
    let matrix = SparseRationalFunctionMatrix::from_triplets(last + 1, last + 1, lhs)?;
    let rhs = SparseRationalFunctionMatrix::from_triplets(
        last + 1,
        1,
        rhs.into_iter()
            .enumerate()
            .map(|(i, value)| (i, 0, RationalFunction::from_rational(value))),
    )?;
    let solution = matrix.solve(&rhs)?;
    Ok((0..=last)
        .map(|i| {
            solution.get(i, 0).map_or_else(BigRational::zero, |entry| {
                entry
                    .as_rational()
                    .expect("a unique solution to a rational system is rational")
            })
        })
        .collect())
}

fn cubic_piece(
    pair: &[(BigRational, BigRational)],
    second: &[BigRational],
    width: &BigRational,
    slope: &BigRational,
) -> SplinePiece {
    let offset = UniPolynomial::from_coefficients([-&pair[0].0, BigRational::one()]);
    let six = rational_integer(6);
    let two = rational_integer(2);
    let cubic = (&second[1] - &second[0]) / (&six * width);
    let quadratic = &second[0] / &two;
    let linear = slope - width * (two * &second[0] + &second[1]) / six;
    let polynomial = ((offset.scale(&cubic) + UniPolynomial::constant(quadratic)) * &offset
        + UniPolynomial::constant(linear))
        * offset
        + UniPolynomial::constant(pair[0].1.clone());
    SplinePiece {
        start: pair[0].0.clone(),
        end: pair[1].0.clone(),
        polynomial,
    }
}

fn rational_integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{Assumptions, PiecewiseEvaluation};
    use crate::substitute;
    use std::collections::HashMap;

    use super::rational_integer as q;

    #[test]
    fn quadratic_basis_pieces_form_partition_of_unity_with_repeated_knots() {
        let knots = [q(0), q(0), q(0), q(1) / q(2), q(1), q(1), q(1)];
        let bases: Vec<_> = (0..4)
            .map(|i| bspline_basis(&knots, 2, i).unwrap())
            .collect();
        assert_eq!(
            bases[0].pieces()[0].polynomial,
            UniPolynomial::from_coefficients([q(1), q(-4), q(4)])
        );
        for x in [q(0), q(1) / q(4), q(1) / q(2), q(3) / q(4)] {
            assert_eq!(
                bases
                    .iter()
                    .map(|basis| basis.evaluate(&x).unwrap())
                    .sum::<BigRational>(),
                q(1)
            );
        }
        let interior = q(1) / q(2);
        let polynomial_on = |x: &BigRational, basis: &Spline| {
            basis
                .pieces()
                .iter()
                .find(|p| &p.start <= x && x < &p.end)
                .map(|p| p.polynomial.clone())
                .unwrap_or_default()
        };
        for midpoint in [q(1) / q(4), q(3) / q(4)] {
            assert_eq!(
                bases
                    .iter()
                    .map(|b| polynomial_on(&midpoint, b))
                    .sum::<UniPolynomial>(),
                UniPolynomial::one()
            );
        }
        for basis in &bases {
            let left = polynomial_on(&(q(1) / q(4)), basis);
            let right = polynomial_on(&(q(3) / q(4)), basis);
            assert_eq!(left.evaluate(&interior), right.evaluate(&interior));
            assert_eq!(
                left.derivative().evaluate(&interior),
                right.derivative().evaluate(&interior)
            );
        }
        for basis in bases {
            assert_eq!(basis.evaluate(&q(1)), Some(q(0)));
            assert_eq!(basis.evaluate(&q(-1)), Some(q(0)));
        }
        let empty = bspline_basis(&[q(0), q(0)], 0, 0).unwrap();
        assert!(empty.pieces().is_empty());
        assert_eq!(empty.evaluate(&q(0)), Some(q(0)));
    }

    #[test]
    fn piecewise_conversion_preserves_half_open_and_closed_support() {
        let basis = bspline_basis(&[q(1), q(2)], 0, 0).unwrap();
        let spline =
            cubic_spline(&[(q(1), q(2)), (q(2), q(4))], CubicSplineBoundary::Natural).unwrap();
        let x = Symbol::new("x");
        for spline in [basis, spline] {
            let piecewise = spline.to_piecewise(&x).unwrap();
            for input in [q(0), q(1), q(3) / q(2), q(2), q(3)] {
                let substitution = HashMap::from([(Expr::from(&x), Expr::from(input.clone()))]);
                let branches = piecewise.branches().iter().map(|branch| {
                    let Predicate::NonNegative(test) = &branch.condition else {
                        unreachable!()
                    };
                    (
                        substitute(&branch.value, &substitution).unwrap(),
                        Predicate::nonnegative(substitute(test, &substitution).unwrap()),
                    )
                });
                let specialized = Piecewise::new(branches, piecewise.default().cloned()).unwrap();
                let value = match specialized.evaluate(&Assumptions::new()) {
                    PiecewiseEvaluation::Selected { value, .. } => {
                        Some(value.as_rational().unwrap().clone())
                    }
                    PiecewiseEvaluation::Undefined { .. } => None,
                    result => panic!("expected a decided numeric spline value, got {result:?}"),
                };
                assert_eq!(value, spline.evaluate(&input));
            }
        }
    }

    #[test]
    fn natural_spline_interpolates_and_matches_two_derivatives_at_join() {
        let points = [(q(0), q(0)), (q(1), q(1)), (q(2), q(0))];
        let spline = cubic_spline(&points, CubicSplineBoundary::Natural).unwrap();
        for (x, y) in points {
            assert_eq!(spline.evaluate(&x), Some(y));
        }
        let left = &spline.pieces()[0].polynomial;
        let right = &spline.pieces()[1].polynomial;
        assert_eq!(left.degree(), Some(3));
        assert_eq!(
            left.derivative().evaluate(&q(1)),
            right.derivative().evaluate(&q(1))
        );
        assert_eq!(left.derivative().derivative().evaluate(&q(1)), q(-3));
        assert_eq!(right.derivative().derivative().evaluate(&q(1)), q(-3));
        assert_eq!(left.derivative().derivative().evaluate(&q(0)), q(0));
        assert_eq!(right.derivative().derivative().evaluate(&q(2)), q(0));
    }

    #[test]
    fn clamped_spline_recovers_cubic_from_two_nodes_and_endpoint_slopes() {
        let spline = cubic_spline(
            &[(q(0), q(0)), (q(2), q(8))],
            CubicSplineBoundary::Clamped {
                left: q(0),
                right: q(12),
            },
        )
        .unwrap();
        assert_eq!(
            spline.pieces()[0].polynomial,
            UniPolynomial::monomial(3, q(1))
        );
    }

    #[test]
    fn not_a_knot_recovers_two_cubics_on_nonuniform_nodes() {
        let points = [
            (q(0), q(0)),
            (q(1) / q(2), q(0)),
            (q(2), q(0)),
            (q(3), q(1)),
            (q(5), q(27)),
        ];
        let spline = cubic_spline(&points, CubicSplineBoundary::NotAKnot).unwrap();
        let right = UniPolynomial::from_coefficients([q(-8), q(12), q(-6), q(1)]);
        for piece in &spline.pieces()[..2] {
            assert!(piece.polynomial.is_zero());
        }
        for piece in &spline.pieces()[2..] {
            assert_eq!(piece.polynomial, right);
        }
    }

    #[test]
    fn invalid_knots_indices_and_boundary_data_are_rejected() {
        assert_eq!(
            bspline_basis(&[q(0), q(1)], usize::MAX, 0),
            Err(SplineError::TooFewKnots {
                degree: usize::MAX,
                count: 2
            })
        );
        assert_eq!(
            bspline_basis(&[q(0), q(1)], 0, 1),
            Err(SplineError::BasisIndexOutOfBounds { index: 1, count: 1 })
        );
        assert_eq!(
            bspline_basis(&[q(1), q(0)], 0, 0),
            Err(SplineError::DecreasingKnot { index: 1 })
        );
        assert_eq!(
            cubic_spline(&[(q(0), q(0)), (q(0), q(1))], CubicSplineBoundary::Natural),
            Err(SplineError::NonIncreasingNode { index: 1 })
        );
        assert_eq!(
            cubic_spline(
                &[(q(0), q(0)), (q(1), q(1)), (q(2), q(2))],
                CubicSplineBoundary::NotAKnot
            ),
            Err(SplineError::TooFewDataPoints {
                count: 3,
                required: 4
            })
        );
    }
}
