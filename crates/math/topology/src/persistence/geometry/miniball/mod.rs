//! Exact Euclidean minimum enclosing balls via affine-independent supports.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::linear::exact_field::CanonicalField;
use symrs_algebra::linear::exact_ldl::{LdlMode, record_ldl};

use super::{FilteredComplex, FiltrationValue, build_complex};
use crate::matrix::matrix;
use crate::{Result, TopologyError};

pub(super) fn cech_from_points<F: FiltrationValue>(
    points: &[Vec<BigRational>],
    max_dimension: usize,
    cutoff: &BigRational,
    birth: impl Fn(&BigRational) -> F,
) -> FilteredComplex<F> {
    Cloud {
        points,
        weights: None,
    }
    .cech(max_dimension, cutoff, birth)
}

pub(super) fn cech_from_euclidean_distances<F: FiltrationValue>(
    distances: &[Vec<BigRational>],
    max_dimension: usize,
    cutoff: &BigRational,
    birth: impl Fn(&BigRational) -> F,
) -> Result<FilteredComplex<F>> {
    // The Gram matrix relative to vertex zero is PSD exactly for squared
    // Euclidean distances. Positive LDLᵀ pivots give norm weights without roots.
    let n = distances.len();
    let gram = matrix(n, n, |i, j| {
        (&distances[i][0] + &distances[j][0] - &distances[i][j]) / BigInt::from(2)
    })?;
    let mut coordinates = vec![Vec::new(); n];
    let mut weights = Vec::new();
    let euclidean = record_ldl(
        &CanonicalField::<BigRational>::new(),
        &gram,
        LdlMode::PositiveSemidefinite,
        |k, weight, tail| {
            weights.push(weight.clone());
            for point in &mut coordinates[..k] {
                point.push(BigRational::zero());
            }
            coordinates[k].push(BigRational::one());
            for (point, entry) in coordinates[k + 1..].iter_mut().zip(tail) {
                point.push(entry.clone());
            }
            Ok(())
        },
    )?;
    if !euclidean {
        return Err(TopologyError::InvalidDistanceMatrix);
    }
    let cloud = Cloud {
        points: &coordinates,
        weights: Some(&weights),
    };
    Ok(cloud.cech(max_dimension, cutoff, birth))
}

struct Cloud<'a> {
    points: &'a [Vec<BigRational>],
    weights: Option<&'a [BigRational]>,
}

impl Cloud<'_> {
    fn cech<F: FiltrationValue>(
        &self,
        max_dimension: usize,
        cutoff: &BigRational,
        birth: impl Fn(&BigRational) -> F,
    ) -> FilteredComplex<F> {
        let diameter_squared = cutoff * BigInt::from(4);
        build_complex(
            self.points.len(),
            max_dimension,
            |prefix, vertex, parent| {
                if prefix.iter().any(|&i| {
                    self.distance(&self.points[i], &self.points[vertex]) > diameter_squared
                }) {
                    return None;
                }
                let ball = Ball::extend(self, prefix, vertex, parent, cutoff)?;
                Some((birth(&ball.radius_squared), ball))
            },
        )
    }

    fn distance(&self, left: &[BigRational], right: &[BigRational]) -> BigRational {
        let Some(weights) = self.weights else {
            return squared_distance(left, right);
        };
        left.iter()
            .zip(right)
            .zip(weights)
            .map(|((a, b), w)| (a - b).pow(2) * w)
            .sum()
    }

    fn dot(&self, left: &[BigRational], right: &[BigRational]) -> BigRational {
        let terms = left.iter().zip(right).map(|(a, b)| a * b);
        match self.weights {
            Some(weights) => terms.zip(weights).map(|(term, w)| term * w).sum(),
            None => terms.sum(),
        }
    }
}

#[derive(Clone)]
struct Ball {
    center: Vec<BigRational>,
    radius_squared: BigRational,
}

impl Ball {
    fn extend(
        cloud: &Cloud<'_>,
        prefix: &[usize],
        vertex: usize,
        previous: Option<&Self>,
        cutoff: &BigRational,
    ) -> Option<Self> {
        let point = &cloud.points[vertex];
        let singleton = || Self {
            center: point.clone(),
            radius_squared: BigRational::zero(),
        };
        let Some(previous) = previous else {
            return Some(singleton());
        };
        if previous.contains(cloud, point) {
            return Some(previous.clone());
        }

        // If the previous optimum excludes the added point, every defining support of
        // the new optimum must include that point. Dependent supports are unnecessary.
        let mut search = SupportSearch {
            cloud,
            prefix,
            anchor: point,
            cutoff,
            best: None,
        };
        search.visit(prefix, singleton(), &mut Vec::new());
        search.best
    }

    fn contains(&self, cloud: &Cloud<'_>, point: &[BigRational]) -> bool {
        cloud.distance(point, &self.center) <= self.radius_squared
    }
}

pub(super) fn squared_distance(left: &[BigRational], right: &[BigRational]) -> BigRational {
    left.iter().zip(right).map(|(a, b)| (a - b).pow(2)).sum()
}

/// Rounds the square root to nearest, ties to even, without converting the square to `f64`.
pub(super) fn rounded_sqrt(squared: &BigRational) -> f64 {
    if squared.is_zero() {
        return 0.0;
    }
    let (numerator, denominator) = (squared.numer(), squared.denom());
    let log_hint = i64::try_from(numerator.bits()).expect("addressable integer")
        - i64::try_from(denominator.bits()).expect("addressable integer");
    let compare_power = if log_hint >= 0 {
        numerator.cmp(&(denominator << log_hint))
    } else {
        (numerator << -log_hint).cmp(denominator)
    };
    let log_squared = if compare_power == Ordering::Less {
        log_hint - 1
    } else {
        log_hint
    };
    let scale = (log_squared.div_euclid(2) - 52).max(-1074);
    let (n, d) = if scale >= 0 {
        (numerator.clone(), denominator << (2 * scale))
    } else {
        (numerator << (-2 * scale), denominator.clone())
    };
    let mut significand = (&n / &d).sqrt().to_u64().expect("at most 53 bits");
    let midpoint = BigInt::from(2 * significand + 1);
    let rounded = (n << 2_u32).cmp(&(d * &midpoint * &midpoint));
    if rounded == Ordering::Greater || (rounded == Ordering::Equal && significand % 2 == 1) {
        significand += 1;
    }
    let unit_bits = if scale < -1022 {
        1_u64 << (scale + 1074)
    } else {
        u64::try_from(scale + 1023).expect("scale is normal") << 52
    };
    significand.to_f64().expect("significand is representable") * f64::from_bits(unit_bits)
}

struct SupportSearch<'a> {
    cloud: &'a Cloud<'a>,
    prefix: &'a [usize],
    anchor: &'a [BigRational],
    cutoff: &'a BigRational,
    best: Option<Ball>,
}

impl SupportSearch<'_> {
    fn visit(&mut self, remaining: &[usize], ball: Ball, directions: &mut Vec<Direction>) {
        // Adding an independent support point can only increase the circumradius.
        if &ball.radius_squared > self.cutoff
            || self
                .best
                .as_ref()
                .is_some_and(|best| ball.radius_squared >= best.radius_squared)
        {
            return;
        }
        if self
            .prefix
            .iter()
            .all(|&i| ball.contains(self.cloud, &self.cloud.points[i]))
        {
            self.best = Some(ball);
            return;
        }
        for (i, &vertex) in remaining.iter().enumerate() {
            let point = &self.cloud.points[vertex];
            if let Some(normal) =
                Direction::orthogonal_to(self.cloud, point, self.anchor, directions)
            {
                let next_ball = normal.add_support_point(self.cloud, &ball, point);
                directions.push(normal);
                self.visit(&remaining[i + 1..], next_ball, directions);
                directions.pop();
            }
        }
    }
}

struct Direction {
    vector: Vec<BigRational>,
    norm_squared: BigRational,
}

impl Direction {
    fn orthogonal_to(
        cloud: &Cloud<'_>,
        point: &[BigRational],
        anchor: &[BigRational],
        basis: &[Self],
    ) -> Option<Self> {
        let mut vector: Vec<_> = point.iter().zip(anchor).map(|(x, y)| x - y).collect();
        for direction in basis {
            let scale = cloud.dot(&vector, &direction.vector) / &direction.norm_squared;
            for (entry, component) in vector.iter_mut().zip(&direction.vector) {
                *entry -= &scale * component;
            }
        }
        let norm_squared = cloud.dot(&vector, &vector);
        (!norm_squared.is_zero()).then_some(Self {
            vector,
            norm_squared,
        })
    }

    fn add_support_point(&self, cloud: &Cloud<'_>, ball: &Ball, point: &[BigRational]) -> Ball {
        // Move orthogonally to the old support so all old distances change by the same amount.
        let excess = cloud.distance(point, &ball.center) - &ball.radius_squared;
        let offset = excess / (&self.norm_squared * BigInt::from(2));
        Ball {
            center: ball
                .center
                .iter()
                .zip(&self.vector)
                .map(|(c, v)| c + &offset * v)
                .collect(),
            radius_squared: &ball.radius_squared + offset.pow(2) * &self.norm_squared,
        }
    }
}
