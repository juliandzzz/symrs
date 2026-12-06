//! Internal-coordinate charts and an oriented Cartesian realization of Z-matrices.

mod z_matrix;

use std::cmp::Ordering;

use symrs_core::{DomainCondition, Expr};

use super::domain::{pi, positive, real, sign, sqrt};
use super::{Result, VibrationalError};

pub use z_matrix::{ZMatrix, ZReference, ZRow};

/// A Cartesian displacement or position, with components in `(x, y, z)` order.
pub type Cartesian = [Expr; 3];

/// An internal coordinate with zero-based atom indices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InternalCoordinate {
    /// Distance between two distinct sites.
    Bond([usize; 2]),
    /// Unsigned angle `i-j-k` in `[0, π]`, with vertex `j`.
    Angle([usize; 3]),
    /// Principal signed torsion `i-j-k-l` in `(-π, π]`.
    ///
    /// The sign is that of `(r_k-r_j) · ((r_i-r_j) × (r_l-r_k))`.
    Torsion([usize; 4]),
    /// Signed bend component `direction · (û_ji + û_jk)`.
    ///
    /// At a linear `i-j-k` reference use two fixed orthonormal directions
    /// transverse to the molecular axis. This nonsingular displacement chart
    /// is not the unsigned angle nor its derivative at collinearity.
    LinearBend {
        atoms: [usize; 3],
        direction: Cartesian,
    },
}

impl InternalCoordinate {
    /// Returns an exact coordinate, with unsolved real/nondegeneracy premises attached.
    pub fn evaluate(&self, positions: &[Cartesian]) -> Result<Expr> {
        self.form(positions, false)?.value()
    }

    pub(super) fn indices(&self) -> &[usize] {
        match self {
            Self::Bond(atoms) => atoms,
            Self::Angle(atoms) | Self::LinearBend { atoms, .. } => atoms,
            Self::Torsion(atoms) => atoms,
        }
    }

    pub(super) fn form(
        &self,
        positions: &[Cartesian],
        differentiable: bool,
    ) -> Result<CoordinateForm> {
        match self {
            Self::Bond(indices) => {
                let [a, b] = selected(positions, *indices)?;
                Ok(CoordinateForm::Scalar(norm(&difference(&a, &b))?))
            }
            Self::Angle(indices) => {
                let [a, b, c] = selected(positions, *indices)?;
                let u = difference(&a, &b);
                let v = difference(&c, &b);
                let y2 = squared_norm(&cross(&u, &v));
                let y = if differentiable {
                    sqrt(positive(
                        &y2,
                        "ordinary angle is not differentiable at collinearity",
                    )?)?
                } else {
                    sqrt(y2)?
                };
                let x = dot(&u, &v).with_conditions(conditions([norm(&u)?, norm(&v)?]));
                Ok(CoordinateForm::Polar { x, y })
            }
            Self::Torsion(indices) => {
                let [a, b, c, d] = selected(positions, *indices)?;
                let axis = difference(&c, &b);
                let u = difference(&a, &b);
                let w = difference(&d, &c);
                let n1 = cross(&axis, &u);
                let n2 = cross(&axis, &w);
                let x = dot(&n1, &n2).with_conditions(conditions([norm(&n1)?, norm(&n2)?]));
                let y = norm(&axis)? * dot(&axis, &cross(&u, &w));
                Ok(CoordinateForm::Polar { x, y })
            }
            Self::LinearBend { atoms, direction } => {
                let [a, b, c] = selected(positions, *atoms)?;
                let u = unit(&difference(&a, &b))?;
                let v = unit(&difference(&c, &b))?;
                let direction = real_triple(direction)?;
                let sum = std::array::from_fn(|i| &u[i] + &v[i]);
                let value = dot(&direction, &sum).with_conditions(conditions([norm(&direction)?]));
                Ok(CoordinateForm::Scalar(value))
            }
        }
    }
}

pub(super) enum CoordinateForm {
    Scalar(Expr),
    Polar { x: Expr, y: Expr },
}

impl CoordinateForm {
    fn value(self) -> Result<Expr> {
        match self {
            Self::Scalar(value) => Ok(value),
            Self::Polar { x, y } => {
                let half_pi = || Expr::rational(1, 2).map(|half| half * pi());
                let value = match (sign(&x.without_conditions()), sign(&y.without_conditions())) {
                    (Some(Ordering::Greater), Some(Ordering::Equal)) => Expr::integer(0),
                    (Some(Ordering::Less), Some(Ordering::Equal)) => pi(),
                    (Some(Ordering::Equal), Some(Ordering::Greater)) => half_pi()?,
                    (Some(Ordering::Equal), Some(Ordering::Less)) => -half_pi()?,
                    _ => return Ok(Expr::apply("ArcTan", [x, y])),
                };
                Ok(value.with_conditions(conditions([x, y])))
            }
        }
    }
}

fn selected<const N: usize>(
    positions: &[Cartesian],
    indices: [usize; N],
) -> Result<[Cartesian; N]> {
    for (i, &atom) in indices.iter().enumerate() {
        if atom >= positions.len() || indices[..i].contains(&atom) {
            return Err(VibrationalError::InvalidInput(
                "distinct, in-bounds atom indices required",
            ));
        }
    }
    let mut selected = indices.map(|i| positions[i].clone());
    for point in &mut selected {
        *point = real_triple(point)?;
    }
    Ok(selected)
}

fn real_triple([x, y, z]: &Cartesian) -> Result<Cartesian> {
    Ok([
        real(x, "real Cartesian component required")?,
        real(y, "real Cartesian component required")?,
        real(z, "real Cartesian component required")?,
    ])
}

fn conditions<const N: usize>(expressions: [Expr; N]) -> Vec<DomainCondition> {
    expressions
        .iter()
        .flat_map(Expr::domain_conditions)
        .cloned()
        .collect()
}

fn difference(a: &Cartesian, b: &Cartesian) -> Cartesian {
    std::array::from_fn(|i| &a[i] - &b[i])
}

fn dot(a: &Cartesian, b: &Cartesian) -> Expr {
    Expr::add(a.iter().zip(b).map(|(x, y)| x * y))
}

fn cross(a: &Cartesian, b: &Cartesian) -> Cartesian {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        &a[j] * &b[k] - &a[k] * &b[j]
    })
}

fn squared_norm(v: &Cartesian) -> Expr {
    dot(v, v)
}

fn norm(v: &Cartesian) -> Result<Expr> {
    sqrt(positive(
        &squared_norm(v),
        "zero-length vector in molecular chart",
    )?)
}

fn unit([x, y, z]: &Cartesian) -> Result<Cartesian> {
    let length = norm(&[x.clone(), y.clone(), z.clone()])?;
    Ok([x.div(&length)?, y.div(&length)?, z.div(&length)?])
}
