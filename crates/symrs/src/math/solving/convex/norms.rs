//! Norm, ball, box, and simplex support functions and Euclidean projections.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Expr, Symbol};

use super::elementary::absolute;
use super::polynomial::sum_squares;
use super::{ConvexError, Norm, dot, fresh, sqrt, subtract, symbols};
use crate::math::solving::real_geometry::formula::RealFormula;

impl Norm {
    pub(super) const fn dual(self) -> Self {
        match self {
            Self::L1 => Self::LInf,
            Self::L2 => Self::L2,
            Self::LInf => Self::L1,
        }
    }

    pub(super) fn value(self, point: &[Expr]) -> Expr {
        match self {
            Self::L1 => Expr::add(point.iter().cloned().map(absolute)),
            Self::L2 => sqrt(sum_squares(point)),
            Self::LInf => maximum(point.iter().cloned().map(absolute)),
        }
    }

    /// The caller establishes that the ball radius is nonnegative.
    pub(super) fn ball(
        self,
        coordinates: &[Symbol],
        radius: &Expr,
    ) -> Result<RealFormula, ConvexError> {
        let point = symbols(coordinates);
        let radius2 = || super::square(radius.clone());
        Ok(match self {
            Self::LInf => RealFormula::and_all(
                point
                    .into_iter()
                    .map(|x| RealFormula::expr_le(&super::square(x), &radius2()))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Self::L2 => RealFormula::expr_le(&sum_squares(&point), &radius2())?,
            Self::L1 => {
                let bounds = fresh(
                    coordinates
                        .iter()
                        .cloned()
                        .chain(radius.free_symbols_iter().cloned()),
                    coordinates.len(),
                );
                let caps = symbols(&bounds);
                let mut constraints = vec![RealFormula::expr_le(
                    &Expr::add(caps.iter().cloned()),
                    radius,
                )?];
                for (value, bound) in point.into_iter().zip(caps) {
                    symrs_core::check_cancelled()?;
                    constraints.push(RealFormula::expr_le(&value, &bound)?);
                    constraints.push(RealFormula::expr_le(
                        &Expr::mul([Expr::integer(-1), value]),
                        &bound,
                    )?);
                }
                bounds
                    .into_iter()
                    .fold(RealFormula::and_all(constraints), |formula, bound| {
                        RealFormula::exists(bound, formula)
                    })
            }
        })
    }

    pub(super) fn proximal(self, point: &[BigRational], step: &BigRational) -> Vec<Expr> {
        match self {
            Self::L1 => rational_vector(point.iter().map(|x| soft(x, step))),
            Self::L2 => radial(point, step, true),
            Self::LInf => {
                let cap = l1_threshold(point, step);
                rational_vector(point.iter().map(|x| x.signum() * x.abs().min(cap.clone())))
            }
        }
    }

    pub(super) fn project_unit_ball(self, point: &[BigRational]) -> Vec<Expr> {
        let one = BigRational::one();
        match self {
            Self::L1 => {
                let threshold = l1_threshold(point, &one);
                rational_vector(point.iter().map(|x| soft(x, &threshold)))
            }
            Self::L2 => radial(point, &one, false),
            Self::LInf => {
                rational_vector(point.iter().map(|x| x.signum() * x.abs().min(one.clone())))
            }
        }
    }
}

pub(super) fn box_support(dual: &[Expr], lower: &[BigRational], upper: &[BigRational]) -> Expr {
    let half = BigRational::new(1.into(), 2.into());
    let center = rational_vector(lower.iter().zip(upper).map(|(a, b)| (a + b) * &half));
    let radius = rational_vector(lower.iter().zip(upper).map(|(a, b)| (b - a) * &half));
    Expr::add([
        dot(&center, dual),
        dot(
            &radius,
            &dual.iter().cloned().map(absolute).collect::<Vec<_>>(),
        ),
    ])
}

pub(super) fn maximum(expressions: impl IntoIterator<Item = Expr>) -> Expr {
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    expressions
        .into_iter()
        .reduce(|a, b| {
            Expr::mul([
                half.clone(),
                Expr::add([a.clone(), b.clone(), absolute(subtract(a, b))]),
            ])
        })
        .expect("dimension is nonzero")
}

pub(super) fn project_simplex(point: &[BigRational]) -> Vec<Expr> {
    let threshold = simplex_threshold(point.to_vec(), &BigRational::one());
    rational_vector(
        point
            .iter()
            .map(|x| (x - &threshold).max(BigRational::zero())),
    )
}

pub(super) fn rational_vector(values: impl IntoIterator<Item = BigRational>) -> Vec<Expr> {
    values
        .into_iter()
        .map(Expr::from_normalized_rational)
        .collect()
}

fn radial(point: &[BigRational], radius: &BigRational, shrink: bool) -> Vec<Expr> {
    let length2: BigRational = point.iter().map(|x| x * x).sum();
    if length2 <= radius * radius {
        return if shrink {
            vec![Expr::integer(0); point.len()]
        } else {
            rational_vector(point.iter().cloned())
        };
    }
    let length = sqrt(Expr::from_normalized_rational(length2));
    let inverse = Expr::pow(length, -1).expect("length is positive outside the ball");
    let ratio = Expr::mul([Expr::from_normalized_rational(radius.clone()), inverse]);
    let scale = if shrink {
        subtract(Expr::integer(1), ratio)
    } else {
        ratio
    };
    point
        .iter()
        .map(|x| Expr::mul([Expr::from_normalized_rational(x.clone()), scale.clone()]))
        .collect()
}

fn soft(value: &BigRational, threshold: &BigRational) -> BigRational {
    value.signum() * (value.abs() - threshold).max(BigRational::zero())
}

fn l1_threshold(point: &[BigRational], radius: &BigRational) -> BigRational {
    let magnitudes: Vec<_> = point.iter().map(Signed::abs).collect();
    if magnitudes.iter().cloned().sum::<BigRational>() <= *radius {
        BigRational::zero()
    } else {
        simplex_threshold(magnitudes, radius)
    }
}

fn simplex_threshold(mut values: Vec<BigRational>, radius: &BigRational) -> BigRational {
    values.sort_unstable_by(|a, b| b.cmp(a));
    let mut total = -radius;
    let mut threshold = total.clone();
    for (i, value) in values.into_iter().enumerate() {
        if i > 0 && value <= threshold {
            break;
        }
        total += value;
        threshold = &total / BigRational::from_integer((i + 1).into());
    }
    threshold
}
