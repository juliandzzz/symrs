use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Symbol, SymbolicExprMatrix, free_symbols};

use super::{Chart, MetricTensor, Signature};
use crate::GeometryError;
use crate::scalar::{negate, scale};

impl MetricTensor {
    /// Flat spacetime of the given dimension in Cartesian coordinates, with signature (n−1, 1).
    pub fn minkowski(dimension: usize) -> Result<Self, GeometryError> {
        let names = ["t", "x", "y", "z", "w", "v"];
        let mut coordinates = Vec::new();
        coordinates.try_reserve_exact(dimension)?;
        for i in 0..dimension {
            symrs::check_cancelled()?;
            coordinates.push(match names.get(i) {
                Some(name) => Symbol::new(name),
                None => Symbol::new(format!("x{i}")),
            });
        }
        let chart = Chart::new(coordinates)?;
        let diagonal = (0..dimension).map(|i| (i, i, Expr::integer(if i == 0 { -1 } else { 1 })));
        let metric = SymbolicExprMatrix::from_triplets_with_limits(
            dimension,
            dimension,
            diagonal,
            SymbolicMatrixLimits::unbounded(),
        )?;
        Ok(Self {
            chart,
            inverse: metric.clone(),
            metric,
            determinant: Expr::integer(-1),
            limits: crate::DiffgeomLimits::default(),
            signature: Some(Signature::new(dimension - 1, 1)),
        })
    }

    /// Round two-sphere in (θ, φ), away from the polar axes, with constant radius.
    pub fn sphere2(radius: Expr) -> Result<Self, GeometryError> {
        let names = ["theta", "phi"];
        constant_on("radius", &radius, &names)?;
        let r2 = square(radius)?;
        let sin2 = square(sin(Expr::symbol("theta")))?;
        Self::diagonal(
            &names,
            vec![r2.clone(), Expr::mul([r2, sin2])],
            Signature::new(2, 0),
        )
    }

    /// Round three-sphere in hyperspherical (χ, θ, φ) coordinates with constant radius.
    pub fn sphere3(radius: Expr) -> Result<Self, GeometryError> {
        let names = ["chi", "theta", "phi"];
        constant_on("radius", &radius, &names)?;
        let r2 = square(radius)?;
        let angular = Expr::mul([r2.clone(), square(sin(Expr::symbol("chi")))?]);
        Self::diagonal(
            &names,
            vec![
                r2,
                angular.clone(),
                Expr::mul([angular, square(sin(Expr::symbol("theta")))?]),
            ],
            Signature::new(3, 0),
        )
    }

    /// Schwarzschild in (t, r, θ, φ), in geometrized units and off the coordinate horizons.
    pub fn schwarzschild(mass: Expr) -> Result<Self, GeometryError> {
        constant_on("mass", &mass, &SPHERICAL)?;
        Self::static_spherical(Expr::add([Expr::integer(1), schwarzschild_term(mass)?]))
    }

    /// Reissner–Nordström in (t, r, θ, φ), with geometrized mass and electric charge.
    pub fn reissner_nordstrom(mass: Expr, charge: Expr) -> Result<Self, GeometryError> {
        constant_on("mass", &mass, &SPHERICAL)?;
        constant_on("charge", &charge, &SPHERICAL)?;
        let charge_term = Expr::mul([square(charge)?, Expr::pow(Expr::symbol("r"), -2)?]);
        Self::static_spherical(Expr::add([
            Expr::integer(1),
            schwarzschild_term(mass)?,
            charge_term,
        ]))
    }

    /// FLRW in cosmic time with a formal smooth unary scale-factor family named by `scale_factor`.
    /// The scale factor is represented by Derivative(0, a, t), and its jets retain the same family.
    pub fn flrw(scale_factor: &Symbol, spatial_curvature: i8) -> Result<Self, GeometryError> {
        constant_on(
            "scale-factor family",
            &Expr::symbol(scale_factor.name()),
            &SPHERICAL,
        )?;
        Self::flrw_with_scale_factor(
            Expr::apply(
                "Derivative",
                [
                    Expr::integer(0),
                    Expr::symbol(scale_factor.name()),
                    Expr::symbol("t"),
                ],
            ),
            spatial_curvature,
        )
    }

    /// FLRW for an explicit differentiable expression in cosmic time `t`.
    /// The expression must use heads supported by [`symrs::differentiate`].
    /// Uses (t, r, θ, φ), k ∈ {−1, 0, 1}, and the regular region 1−kr² > 0.
    pub fn flrw_with_scale_factor(
        scale_factor: Expr,
        spatial_curvature: i8,
    ) -> Result<Self, GeometryError> {
        constant_on("scale factor", &scale_factor, &SPHERICAL[1..])?;
        if !(-1..=1).contains(&spatial_curvature) {
            return Err(GeometryError::SpatialCurvature(spatial_curvature));
        }
        let a2 = square(scale_factor)?;
        let r2 = square(Expr::symbol("r"))?;
        let f = Expr::add([
            Expr::integer(1),
            scale(r2.clone(), -i64::from(spatial_curvature), 1),
        ]);
        let angular = Expr::mul([a2.clone(), r2]);
        Self::diagonal(
            &SPHERICAL,
            vec![
                Expr::integer(-1),
                Expr::mul([a2, Expr::pow(f, -1)?]),
                angular.clone(),
                Expr::mul([angular, square(sin(Expr::symbol("theta")))?]),
            ],
            LORENTZ_4,
        )
    }

    /// Kerr in Boyer–Lindquist (t, r, θ, φ) coordinates; `spin` is J/M in geometrized units.
    pub fn kerr(mass: Expr, spin: Expr) -> Result<Self, GeometryError> {
        constant_on("mass", &mass, &SPHERICAL)?;
        constant_on("spin", &spin, &SPHERICAL)?;
        let r = Expr::symbol("r");
        let theta = Expr::symbol("theta");
        let r2 = square(r.clone())?;
        let a2 = square(spin.clone())?;
        let sin2 = square(sin(theta.clone()))?;
        let two_mr = Expr::mul([Expr::integer(2), mass, r]);
        let sigma = Expr::add([
            r2.clone(),
            Expr::mul([a2.clone(), square(Expr::apply("cos", [theta]))?]),
        ]);
        let delta = Expr::add([r2.clone(), a2.clone(), negate(two_mr.clone())]);
        let ratio = Expr::mul([two_mr, Expr::pow(sigma.clone(), -1)?]);
        let tt = Expr::add([Expr::integer(-1), ratio.clone()]);
        let t_phi = negate(Expr::mul([spin, sin2.clone(), ratio.clone()]));
        let phi_phi = Expr::mul([
            sin2.clone(),
            Expr::add([r2, a2.clone(), Expr::mul([a2, sin2, ratio])]),
        ]);
        let rr = Expr::mul([sigma.clone(), Expr::pow(delta, -1)?]);
        let rows = symmetric_rows(vec![tt, rr, sigma, phi_phi], [(0, 3, t_phi)]);
        Self::with_signature(chart(&SPHERICAL)?, rows, LORENTZ_4)
    }

    /// Four-dimensional anti-de Sitter spacetime on a static spherical chart.
    pub fn anti_de_sitter(radius: Expr) -> Result<Self, GeometryError> {
        Self::static_spherical(constant_curvature_static_factor(radius, 1)?)
    }

    /// Four-dimensional de Sitter spacetime on a static spherical chart.
    pub fn de_sitter(radius: Expr) -> Result<Self, GeometryError> {
        Self::static_spherical(constant_curvature_static_factor(radius, -1)?)
    }

    /// Gödel spacetime in (t, x, y, z) with constant positive length scale.
    pub fn godel(length_scale: Expr) -> Result<Self, GeometryError> {
        let names = ["t", "x", "y", "z"];
        constant_on("length scale", &length_scale, &names)?;
        let l2 = square(length_scale)?;
        let ex = Expr::apply("exp", [Expr::symbol("x")]);
        let yy = scale(Expr::mul([l2.clone(), square(ex.clone())?]), -1, 2);
        let ty = negate(Expr::mul([l2.clone(), ex]));
        let rows = symmetric_rows(vec![negate(l2.clone()), l2.clone(), yy, l2], [(0, 2, ty)]);
        Self::with_signature(chart(&names)?, rows, LORENTZ_4)
    }

    /// Brinkmann pp-wave in (u, v, x, y), with ds² = H du² − 2 du dv + dx² + dy².
    /// `profile` is an exact function of u, x and y, independent of v.
    /// Connection calculations require its Expr heads to support [`symrs::differentiate`].
    pub fn pp_wave(profile: Expr) -> Result<Self, GeometryError> {
        constant_on("pp-wave profile", &profile, &["v"])?;
        let rows = symmetric_rows(
            vec![
                profile,
                Expr::integer(0),
                Expr::integer(1),
                Expr::integer(1),
            ],
            [(0, 1, Expr::integer(-1))],
        );
        Self::with_signature(chart(&["u", "v", "x", "y"])?, rows, LORENTZ_4)
    }

    fn static_spherical(f: Expr) -> Result<Self, GeometryError> {
        let r2 = square(Expr::symbol("r"))?;
        let angular = Expr::mul([r2.clone(), square(sin(Expr::symbol("theta")))?]);
        Self::diagonal(
            &SPHERICAL,
            vec![negate(f.clone()), Expr::pow(f, -1)?, r2, angular],
            LORENTZ_4,
        )
    }

    fn diagonal(
        names: &[&str],
        diagonal: Vec<Expr>,
        signature: Signature,
    ) -> Result<Self, GeometryError> {
        Self::with_signature(chart(names)?, symmetric_rows(diagonal, []), signature)
    }
}

const SPHERICAL: [&str; 4] = ["t", "r", "theta", "phi"];
const LORENTZ_4: Signature = Signature::new(3, 1);

fn schwarzschild_term(mass: Expr) -> Result<Expr, GeometryError> {
    Ok(scale(
        Expr::mul([mass, Expr::pow(Expr::symbol("r"), -1)?]),
        -2,
        1,
    ))
}

fn constant_curvature_static_factor(radius: Expr, radial_sign: i64) -> Result<Expr, GeometryError> {
    constant_on("curvature radius", &radius, &SPHERICAL)?;
    let term = Expr::mul([square(Expr::symbol("r"))?, Expr::pow(radius, -2)?]);
    Ok(Expr::add([Expr::integer(1), scale(term, radial_sign, 1)]))
}

fn symmetric_rows<const N: usize>(
    diagonal: Vec<Expr>,
    off_diagonal: [(usize, usize, Expr); N],
) -> Vec<Vec<Expr>> {
    let n = diagonal.len();
    let mut rows = vec![vec![Expr::integer(0); n]; n];
    for (i, component) in diagonal.into_iter().enumerate() {
        rows[i][i] = component;
    }
    for (i, j, component) in off_diagonal {
        rows[i][j] = component.clone();
        rows[j][i] = component;
    }
    rows
}

fn chart(names: &[&str]) -> Result<Chart, GeometryError> {
    Chart::new(names.iter().map(Symbol::new).collect())
}

fn constant_on(
    parameter: &'static str,
    expression: &Expr,
    coordinates: &[&str],
) -> Result<(), GeometryError> {
    super::check_expression(expression)?;
    if let Some(coordinate) = free_symbols(expression)
        .into_iter()
        .find(|symbol| coordinates.contains(&symbol.name()))
    {
        return Err(GeometryError::CoordinateDependentParameter {
            parameter,
            coordinate: coordinate.name().to_owned(),
        });
    }
    Ok(())
}

fn square(value: Expr) -> Result<Expr, GeometryError> {
    Ok(Expr::pow(value, 2)?)
}

fn sin(value: Expr) -> Expr {
    Expr::apply("sin", [value])
}
