//! Differential operators in the physical orthonormal frame of a validated chart.

use std::array::from_fn;

use symrs_core::{Expr, Symbol};

use crate::symbolic::{diff, integer, normalize};

use super::FluidError;

/// Physical components `(x,y,z)` or `(R,phi,Z)` in a right-handed frame.
pub type Vector = [Expr; 3];

/// A chart with distinct independent variables and an orthonormal vector frame.
#[derive(Clone, Debug)]
pub struct Geometry {
    time: Symbol,
    chart: Chart,
}

#[derive(Clone, Debug)]
enum Chart {
    Cartesian2(Symbol, Symbol),
    Cartesian3(Symbol, Symbol, Symbol),
    Axisymmetric(Symbol, Symbol),
}

impl Geometry {
    /// Cartesian geometry invariant in the third direction. Velocity, vorticity,
    /// and magnetic field may still have out-of-plane components.
    ///
    /// # Errors
    /// Returns an error unless the three arguments are distinct atomic symbols.
    pub fn cartesian_2d(t: &Expr, x: &Expr, y: &Expr) -> Result<Self, FluidError> {
        let [time, x, y] = coordinates([(t, "t"), (x, "x"), (y, "y")])?;
        Ok(Self {
            time,
            chart: Chart::Cartesian2(x, y),
        })
    }

    /// Cartesian three-dimensional geometry.
    ///
    /// # Errors
    /// Returns an error unless the four arguments are distinct atomic symbols.
    pub fn cartesian_3d(t: &Expr, x: &Expr, y: &Expr, z: &Expr) -> Result<Self, FluidError> {
        let [time, x, y, z] = coordinates([(t, "t"), (x, "x"), (y, "y"), (z, "z")])?;
        Ok(Self {
            time,
            chart: Chart::Cartesian3(x, y, z),
        })
    }

    /// Axisymmetric cylindrical geometry on `R > 0`; swirl is allowed.
    ///
    /// # Errors
    /// Returns an error unless the three arguments are distinct atomic symbols.
    pub fn axisymmetric(t: &Expr, r: &Expr, z: &Expr) -> Result<Self, FluidError> {
        let [time, r, z] = coordinates([(t, "t"), (r, "R"), (z, "Z")])?;
        Ok(Self {
            time,
            chart: Chart::Axisymmetric(r, z),
        })
    }

    /// Independent time variable.
    #[must_use]
    pub fn time_symbol(&self) -> &Symbol {
        &self.time
    }

    /// Partial derivative with respect to the chart's time variable.
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn time_derivative(&self, scalar: &Expr) -> Result<Expr, FluidError> {
        Ok(diff(scalar, &self.time)?)
    }

    /// Physical gradient of a scalar, with zero component in an invariant direction.
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn gradient(&self, scalar: &Expr) -> Result<Vector, FluidError> {
        let [x, y, z] = self.spatial_symbols();
        Ok([
            partial(scalar, x)?,
            partial(scalar, y)?,
            partial(scalar, z)?,
        ])
    }

    /// Divergence of a physical vector, including the cylindrical metric term.
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn divergence(&self, vector: &Vector) -> Result<Expr, FluidError> {
        Ok(trace(&self.vector_gradient(vector)?))
    }

    /// Curl (vorticity when its argument is a velocity field).
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn curl(&self, vector: &Vector) -> Result<Vector, FluidError> {
        let g = self.vector_gradient(vector)?;
        Ok([
            &g[2][1] - &g[1][2],
            &g[0][2] - &g[2][0],
            &g[1][0] - &g[0][1],
        ])
    }

    /// Covariant directional derivative `(along · ∇) vector`.
    ///
    /// # Errors
    /// Propagates unsupported symbolic differentiation.
    pub fn advect(&self, along: &Vector, vector: &Vector) -> Result<Vector, FluidError> {
        Ok(self.vector_gradient(vector)?.map(|row| dot(along, &row)))
    }

    pub(super) fn vector_gradient(&self, vector: &Vector) -> Result<[Vector; 3], FluidError> {
        let mut grad = [
            self.gradient(&vector[0])?,
            self.gradient(&vector[1])?,
            self.gradient(&vector[2])?,
        ];
        if let Chart::Axisymmetric(r, _) = &self.chart {
            let r = Expr::symbol(r.name());
            grad[0][1] = -vector[1].div(&r)?;
            grad[1][1] = vector[0].div(&r)?;
        }
        Ok(grad)
    }

    pub(super) fn symmetric_divergence(&self, tensor: &[Vector; 3]) -> Result<Vector, FluidError> {
        let [x, y, z] = self.spatial_symbols();
        let row_divergence = |row: &Vector| -> Result<Expr, FluidError> {
            Ok(partial(&row[0], x)? + partial(&row[1], y)? + partial(&row[2], z)?)
        };
        let mut result = [
            row_divergence(&tensor[0])?,
            row_divergence(&tensor[1])?,
            row_divergence(&tensor[2])?,
        ];
        if let Chart::Axisymmetric(r, _) = &self.chart {
            let r = Expr::symbol(r.name());
            result = add(
                &result,
                &[
                    (&tensor[0][0] - &tensor[1][1]).div(&r)?,
                    (2 * &tensor[1][0]).div(&r)?,
                    tensor[2][0].div(&r)?,
                ],
            );
        }
        Ok(result)
    }

    pub(super) fn dt(&self, vector: &Vector) -> Result<Vector, FluidError> {
        Ok([
            self.time_derivative(&vector[0])?,
            self.time_derivative(&vector[1])?,
            self.time_derivative(&vector[2])?,
        ])
    }

    pub(super) fn constant(&self, value: &Expr, name: &'static str) -> Result<(), FluidError> {
        let value = normalize(value)?;
        let spatial = self.spatial_symbols();
        if value
            .free_symbols_iter()
            .any(|symbol| symbol == &self.time || spatial.contains(&Some(symbol)))
        {
            return Err(FluidError::NonConstantParameter(name));
        }
        Ok(())
    }

    pub(super) fn stationary(&self, value: &Expr, name: &'static str) -> Result<(), FluidError> {
        if normalize(value)?.contains_symbol(&self.time) {
            return Err(FluidError::NonStationaryField(name));
        }
        Ok(())
    }

    pub(super) fn xy(&self) -> Result<[Expr; 2], FluidError> {
        match &self.chart {
            Chart::Cartesian2(x, y) | Chart::Cartesian3(x, y, _) => {
                Ok([x, y].map(|s| Expr::symbol(s.name())))
            }
            Chart::Axisymmetric(..) => Err(FluidError::WrongGeometry("Cartesian coordinates")),
        }
    }

    pub(super) fn xyz(&self) -> Result<Vector, FluidError> {
        let [_, x, y, z] = self.cartesian_spacetime()?;
        Ok([x, y, z].map(Expr::from))
    }

    pub(super) fn cartesian_spacetime(&self) -> Result<[&Symbol; 4], FluidError> {
        match &self.chart {
            Chart::Cartesian3(x, y, z) => Ok([&self.time, x, y, z]),
            _ => Err(FluidError::WrongGeometry(
                "three-dimensional Cartesian coordinates",
            )),
        }
    }

    pub(super) fn rz(&self) -> Result<[&Symbol; 2], FluidError> {
        match &self.chart {
            Chart::Axisymmetric(r, z) => Ok([r, z]),
            _ => Err(FluidError::WrongGeometry(
                "axisymmetric cylindrical coordinates",
            )),
        }
    }

    pub(super) fn time(&self) -> Expr {
        Expr::symbol(self.time.name())
    }

    /// Independent spatial symbols in physical frame order; `None` denotes an invariant direction.
    #[must_use]
    pub fn spatial_symbols(&self) -> [Option<&Symbol>; 3] {
        match &self.chart {
            Chart::Cartesian2(x, y) => [Some(x), Some(y), None],
            Chart::Cartesian3(x, y, z) => [Some(x), Some(y), Some(z)],
            Chart::Axisymmetric(r, z) => [Some(r), None, Some(z)],
        }
    }
}

pub(super) fn trace(a: &[Vector; 3]) -> Expr {
    &a[0][0] + &a[1][1] + &a[2][2]
}

pub(super) fn add(u: &Vector, v: &Vector) -> Vector {
    from_fn(|i| &u[i] + &v[i])
}

pub(super) fn sub(u: &Vector, v: &Vector) -> Vector {
    from_fn(|i| &u[i] - &v[i])
}

pub(super) fn scale(scalar: &Expr, vector: &Vector) -> Vector {
    from_fn(|i| scalar * &vector[i])
}

pub(super) fn dot(u: &Vector, v: &Vector) -> Expr {
    u.iter().zip(v).map(|(a, b)| a * b).sum()
}

pub(super) fn cross(u: &Vector, v: &Vector) -> Vector {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        &u[j] * &v[k] - &u[k] * &v[j]
    })
}

fn coordinates<const N: usize>(
    inputs: [(&Expr, &'static str); N],
) -> Result<[Symbol; N], FluidError> {
    let mut symbols = Vec::with_capacity(N);
    for (expression, label) in inputs {
        let symbol = expression
            .as_symbol()
            .filter(|_| expression.domain_conditions().is_empty())
            .ok_or(FluidError::InvalidCoordinate(label))?;
        if symbols.contains(symbol) {
            return Err(FluidError::RepeatedCoordinate(symbol.name().to_owned()));
        }
        symbols.push(symbol.clone());
    }
    Ok(from_fn(|i| symbols[i].clone()))
}

fn partial(scalar: &Expr, axis: Option<&Symbol>) -> Result<Expr, FluidError> {
    match axis {
        Some(axis) => Ok(diff(scalar, axis)?),
        None => Ok(integer(0).with_conditions(scalar.domain_conditions().iter().cloned())),
    }
}
