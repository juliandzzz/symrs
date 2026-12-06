use std::collections::BTreeSet;

use num_rational::BigRational;
use thiserror::Error;

use super::calculus::{DifferentiationError, differentiate};
use crate::math::structures::symbolic_expr_matrix::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
};
use crate::{Expr, ExprError, Symbol};

/// Right-handed orthogonal coordinates; vector components refer to the local unit basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordSystem {
    /// Cartesian `(x, y, z)`.
    Cartesian,
    /// Cylindrical `(r, theta, z)`, with `theta` the azimuth.
    Cylindrical,
    /// Spherical `(r, theta, phi)`, with polar angle `theta` and azimuth `phi`.
    Spherical,
}

/// Failures while constructing exact formal derivatives in a coordinate chart.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum VectorCalculusError {
    /// The coordinate list must consist of distinct symbols.
    #[error("coordinate symbol {0} is repeated")]
    RepeatedCoordinate(String),
    /// An input expression could not be differentiated.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// A direction could not be normalized, e.g. because it is zero.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The derivative matrix exceeded a construction limit.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl CoordSystem {
    /// Computes the gradient in the local orthonormal basis.
    pub fn gradient(
        self,
        scalar: &Expr,
        coords: &[Symbol; 3],
    ) -> Result<[Expr; 3], VectorCalculusError> {
        check_coordinates(coords)?;
        self.metric(coords).gradient(scalar, coords)
    }

    /// Computes divergence (scalar flux density).
    pub fn divergence(
        self,
        field: &[Expr; 3],
        coords: &[Symbol; 3],
    ) -> Result<Expr, VectorCalculusError> {
        check_coordinates(coords)?;
        self.metric(coords).divergence(field, coords)
    }

    /// Computes curl in the local orthonormal basis.
    pub fn curl(
        self,
        field: &[Expr; 3],
        coords: &[Symbol; 3],
    ) -> Result<[Expr; 3], VectorCalculusError> {
        check_coordinates(coords)?;
        let metric = self.metric(coords);
        let weighted = std::array::from_fn::<_, 3, _>(|i| {
            Expr::mul([metric.scale[i].clone(), field[i].clone()])
        });
        let component = |j: usize, k: usize| {
            let first = differentiate(&weighted[k], &coords[j])?;
            let second = differentiate(&weighted[j], &coords[k])?;
            Ok::<_, VectorCalculusError>(metric.on_chart(Expr::mul([
                Expr::add([first, Expr::mul([Expr::integer(-1), second])]),
                metric.inverse[j].clone(),
                metric.inverse[k].clone(),
            ])))
        };
        Ok([component(1, 2)?, component(2, 0)?, component(0, 1)?])
    }

    /// Computes the scalar Laplacian, the divergence of the gradient.
    pub fn laplacian(
        self,
        scalar: &Expr,
        coords: &[Symbol; 3],
    ) -> Result<Expr, VectorCalculusError> {
        check_coordinates(coords)?;
        let metric = self.metric(coords);
        metric.divergence(&metric.gradient(scalar, coords)?, coords)
    }

    /// Differentiates along the unit direction of the supplied real vector in the local basis.
    /// The direction must have nonzero norm on the coordinate chart.
    pub fn directional_derivative(
        self,
        scalar: &Expr,
        direction: &[Expr; 3],
        coords: &[Symbol; 3],
    ) -> Result<Expr, VectorCalculusError> {
        let gradient = self.gradient(scalar, coords)?;
        let squared_norm = Expr::add(
            direction
                .iter()
                .map(|value| Expr::mul([value.clone(), value.clone()])),
        );
        let inverse_norm =
            Expr::pow_rational(squared_norm, BigRational::new((-1).into(), 2.into()))?;
        let dot = Expr::add(
            gradient
                .into_iter()
                .zip(direction)
                .map(|(a, b)| Expr::mul([a, b.clone()])),
        );
        Ok(Expr::mul([inverse_norm, dot]))
    }

    fn metric(self, coords: &[Symbol; 3]) -> Metric {
        let one = Expr::integer(1);
        if self == Self::Cartesian {
            return Metric {
                scale: [one.clone(), one.clone(), one.clone()],
                inverse: [one.clone(), one.clone(), one],
            };
        }
        let radius = Expr::symbol(coords[0].name());
        let inverse_radius =
            Expr::pow(radius.clone(), -1).expect("coordinate symbol is not a literal zero");
        if self == Self::Cylindrical {
            return Metric {
                scale: [one.clone(), radius, one.clone()],
                inverse: [one.clone(), inverse_radius, one],
            };
        }
        let sine = Expr::apply("sin", [Expr::symbol(coords[1].name())]);
        let inverse_sine =
            Expr::pow(sine.clone(), -1).expect("symbolic sine is not a literal zero");
        Metric {
            scale: [one.clone(), radius.clone(), Expr::mul([radius, sine])],
            inverse: [
                one,
                inverse_radius.clone(),
                Expr::mul([inverse_radius, inverse_sine]),
            ],
        }
    }
}

/// Returns the matrix with entry `(i, j)` equal to `d exprs[i] / d vars[j]`.
pub fn jacobian(
    exprs: &[Expr],
    vars: &[Symbol],
) -> Result<SymbolicExprMatrix, VectorCalculusError> {
    check_coordinates(vars)?;
    derivative_matrix(exprs.len(), vars.len(), |row| partials(&exprs[row], vars))
}

/// Returns the matrix of second partial derivatives in the order of `vars`.
pub fn hessian(expr: &Expr, vars: &[Symbol]) -> Result<SymbolicExprMatrix, VectorCalculusError> {
    check_coordinates(vars)?;
    derivative_matrix(vars.len(), vars.len(), |row| {
        partials(&differentiate(expr, &vars[row])?, vars)
    })
}

/// Returns the Wronskian matrix with entry `(i, j)` equal to the `i`th derivative of `exprs[j]`.
pub fn wronskian(exprs: &[Expr], var: &Symbol) -> Result<SymbolicExprMatrix, VectorCalculusError> {
    let mut previous = Vec::new();
    derivative_matrix(exprs.len(), exprs.len(), |order| {
        if order == 0 {
            previous.extend_from_slice(exprs);
        } else {
            for entry in &mut previous {
                *entry = differentiate(entry, var)?;
            }
        }
        Ok(previous.clone())
    })
}

struct Metric {
    scale: [Expr; 3],
    inverse: [Expr; 3],
}

impl Metric {
    fn gradient(
        &self,
        scalar: &Expr,
        coords: &[Symbol; 3],
    ) -> Result<[Expr; 3], VectorCalculusError> {
        let component = |i: usize| {
            Ok::<_, VectorCalculusError>(self.on_chart(Expr::mul([
                self.inverse[i].clone(),
                differentiate(scalar, &coords[i])?,
            ])))
        };
        Ok([component(0)?, component(1)?, component(2)?])
    }

    fn divergence(
        &self,
        field: &[Expr; 3],
        coords: &[Symbol; 3],
    ) -> Result<Expr, VectorCalculusError> {
        let component = |i: usize, j: usize, k: usize| {
            differentiate(
                &Expr::mul([
                    field[i].clone(),
                    self.scale[j].clone(),
                    self.scale[k].clone(),
                ]),
                &coords[i],
            )
        };
        let sum = Expr::add([
            component(0, 1, 2)?,
            component(1, 2, 0)?,
            component(2, 0, 1)?,
        ]);
        Ok(Expr::mul(
            std::iter::once(sum).chain(self.inverse.iter().cloned()),
        ))
    }

    fn on_chart(&self, value: Expr) -> Expr {
        value.with_conditions(
            self.inverse
                .iter()
                .flat_map(|factor| factor.domain_conditions().iter().cloned()),
        )
    }
}

fn check_coordinates(vars: &[Symbol]) -> Result<(), VectorCalculusError> {
    let mut names = BTreeSet::new();
    for var in vars {
        if !names.insert(var) {
            return Err(VectorCalculusError::RepeatedCoordinate(
                var.name().to_owned(),
            ));
        }
    }
    Ok(())
}

fn derivative_matrix(
    rows: usize,
    columns: usize,
    mut row: impl FnMut(usize) -> Result<Vec<Expr>, VectorCalculusError>,
) -> Result<SymbolicExprMatrix, VectorCalculusError> {
    let empty = SymbolicExprMatrix::zeros(rows, columns)?;
    let limit = SymbolicMatrixLimits::default().max_input_entries;
    if rows * columns > limit {
        return Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::InputEntries,
            limit,
        }
        .into());
    }
    if rows == 0 || columns == 0 {
        return Ok(empty);
    }
    let entries = (0..rows).map(&mut row).collect::<Result<_, _>>()?;
    Ok(SymbolicExprMatrix::from_rows(entries)?)
}

fn partials(expr: &Expr, vars: &[Symbol]) -> Result<Vec<Expr>, VectorCalculusError> {
    vars.iter()
        .map(|var| Ok(differentiate(expr, var)?))
        .collect()
}
