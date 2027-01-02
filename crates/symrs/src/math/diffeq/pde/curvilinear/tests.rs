use super::*;
use crate::{cos, exp, sin};

#[test]
fn cylinder_helmholtz_extracts_the_radial_barrier_and_axial_shift() {
    let chart = OrthogonalChart::cylindrical(["r", "phi", "z"].map(Symbol::new)).unwrap();
    let [r, phi, z] = ["r", "phi", "z"].map(Expr::symbol);
    let equation = ChartPde::Helmholtz { eigenvalue: n(25) };
    let result = chart.separate(&equation, &[n(9), n(25)]).unwrap();
    let radial = &result.spatial()[0];
    assert_eq!(radial.p, r);
    assert_eq!(radial.weight, r);
    assert_eq!(radial.eigenvalue, n(0));
    assert_eq!(
        radial.q.without_conditions(),
        Expr::mul([n(9), pow(&r, -1)]).without_conditions()
    );
    let factors = [
        pow(&r, 3),
        cos(Expr::mul([n(3), phi])),
        sin(Expr::mul([n(5), z])),
    ];
    assert!(result.factor_residuals(&factors).unwrap().iter().all(zero));
    let product = Expr::mul(factors);
    assert_zero(chart.residual(&equation, &product).unwrap());
    assert!(!zero(
        &chart.residual(&ChartPde::Laplace, &product).unwrap()
    ));
}

#[test]
fn sphere_laplace_checks_polar_drift_and_both_angular_constants() {
    let chart = OrthogonalChart::spherical(["r", "theta", "phi"].map(Symbol::new)).unwrap();
    let [r, theta, phi] = ["r", "theta", "phi"].map(Expr::symbol);
    let result = chart.separate(&ChartPde::Laplace, &[n(2), n(1)]).unwrap();
    let [radial, polar, azimuth] = result.spatial() else {
        panic!()
    };
    assert_eq!(radial.p, pow(&r, 2));
    assert_eq!(radial.q.without_conditions(), n(2));
    assert_eq!(polar.p, sin(&theta));
    assert_eq!(polar.weight, sin(&theta));
    assert_eq!(
        polar.q.without_conditions(),
        pow(&sin(&theta), -1).without_conditions()
    );
    assert_eq!(azimuth.eigenvalue, n(1));
    let factors = [r, cos(theta), n(1)];
    let dipole = chart.separate(&ChartPde::Laplace, &[n(2), n(0)]).unwrap();
    assert!(dipole.factor_residuals(&factors).unwrap().iter().all(zero));
    let residual = chart.laplace_beltrami(&Expr::mul(factors)).unwrap();
    assert!(!residual.domain_conditions().is_empty());
    assert_zero(residual);
    assert!(!zero(
        &azimuth.residual(&cos(Expr::mul([n(2), phi]))).unwrap()
    ));
}

#[test]
fn wave_and_diffusion_product_modes_verify_in_space_and_time() {
    let chart = OrthogonalChart::cartesian(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    for (equation, time_factor, order, multiplier) in [
        (
            ChartPde::Wave {
                time: Symbol::new("t"),
                speed: n(2),
            },
            cos(Expr::mul([n(10), t.clone()])),
            2,
            n(100),
        ),
        (
            ChartPde::Diffusion {
                time: Symbol::new("t"),
                diffusivity: n(3),
            },
            exp(Expr::mul([n(-75), t])),
            1,
            n(75),
        ),
    ] {
        let result = chart.separate(&equation, &[n(25), n(16)]).unwrap();
        assert_eq!(
            result.temporal(),
            Some((&Symbol::new("t"), order, &multiplier))
        );
        let factors = [
            sin(Expr::mul([n(3), x.clone()])),
            cos(Expr::mul([n(4), y.clone()])),
            time_factor,
        ];
        assert!(result.factor_residuals(&factors).unwrap().iter().all(zero));
        assert_zero(chart.residual(&equation, &Expr::mul(factors)).unwrap());
    }
}

#[test]
fn general_diagonal_metric_accepts_certified_rows_but_rejects_bad_drift() {
    let variables = ["x", "y"].map(Symbol::new);
    let [x, y] = variables.each_ref().map(Expr::from);
    let h = Expr::add([x.clone(), y.clone()]);
    let chart = OrthogonalChart::new(variables.to_vec(), vec![h.clone(), h.clone()]).unwrap();
    let laplacian = chart.laplace_beltrami(&pow(&x, 2)).unwrap();
    assert_zero(reduce(Expr::add([Expr::mul([pow(&h, 2), laplacian]), n(-2)])).unwrap());
    assert!(chart.separate(&ChartPde::Laplace, &[n(1)]).is_err());
    let mut rows = OrthogonalChart::cartesian(variables.to_vec())
        .unwrap()
        .separate(&ChartPde::Laplace, &[n(1)])
        .unwrap()
        .spatial()
        .to_vec();
    let result = chart
        .certify_separation(&ChartPde::Laplace, n(0), rows.clone())
        .unwrap();
    assert!(
        result
            .factor_residuals(&[exp(&x), sin(&y)])
            .unwrap()
            .iter()
            .all(zero)
    );
    rows[0].p = x;
    assert!(matches!(
        chart.certify_separation(&ChartPde::Laplace, n(0), rows),
        Err(PdeAnalysisError::VerificationFailed(_))
    ));
}

#[test]
fn high_dimensional_separation_and_large_integer_eigenvalues_are_unbounded() {
    let variables = (0..96)
        .map(|i| Symbol::new(format!("x{i}")))
        .collect::<Vec<_>>();
    let chart = OrthogonalChart::cartesian(variables).unwrap();
    let mut constants = vec![n(1); 95];
    constants[0] = pow(&n(2), 5000);
    let total = Expr::add([constants[0].clone(), n(95)]);
    let result = chart
        .separate(&ChartPde::Helmholtz { eigenvalue: total }, &constants)
        .unwrap();
    assert_eq!(result.spatial().len(), 96);
    assert_eq!(result.spatial()[0].eigenvalue, n(1));
    let field = Expr::add(chart.variables().iter().map(|x| pow(&Expr::from(x), 2)));
    assert_eq!(chart.laplace_beltrami(&field).unwrap(), n(192));
}

#[test]
fn degenerate_charts_and_coordinate_dependent_parameters_are_rejected() {
    let x = Symbol::new("x");
    assert!(OrthogonalChart::cartesian(Vec::new()).is_err());
    assert!(OrthogonalChart::new(vec![x.clone()], vec![n(0)]).is_err());
    assert!(OrthogonalChart::cartesian(vec![x.clone(), x.clone()]).is_err());
    let chart = OrthogonalChart::cartesian(vec![x.clone()]).unwrap();
    let wave = ChartPde::Wave {
        time: Symbol::new("t"),
        speed: n(1),
    };
    assert!(chart.separate(&wave, &[Expr::from(&x)]).is_err());
    assert!(chart.separate(&wave, &[Expr::symbol("t")]).is_err());
    assert!(chart.separate(&wave, &[]).is_err());
    let result = chart.separate(&wave, &[n(1)]).unwrap();
    assert!(result.factor_residuals(&[Expr::symbol("t"), n(1)]).is_err());
    let cancelled =
        symrs_core::with_timeout(std::time::Duration::ZERO, || chart.separate(&wave, &[n(1)]));
    assert!(matches!(cancelled, Err(PdeAnalysisError::Cancelled(_))));
}

#[test]
fn regular_interval_spectra_include_zero_modes_half_steps_and_multiplicity() {
    use crate::math::diffeq::greens::BoundaryCondition::{Dirichlet, Neumann};
    let x = Expr::symbol("x");
    let chart = OrthogonalChart::cartesian(vec![Symbol::new("x")]).unwrap();
    let result = chart.separate(&ChartPde::Laplace, &[]).unwrap();
    let row = &result.spatial()[0];
    for (boundary, index, lambda, mode) in [
        (
            SpectrumBoundary::Separated([Dirichlet, Dirichlet]),
            2,
            n(9),
            sin(Expr::mul([n(3), x.clone()])),
        ),
        (
            SpectrumBoundary::Separated([Neumann, Neumann]),
            0,
            n(0),
            n(1),
        ),
        (
            SpectrumBoundary::Separated([Neumann, Dirichlet]),
            0,
            Expr::rational(1, 4).unwrap(),
            cos(Expr::mul([Expr::rational(1, 2).unwrap(), x.clone()])),
        ),
        (
            SpectrumBoundary::Separated([Dirichlet, Neumann]),
            1,
            Expr::rational(9, 4).unwrap(),
            sin(Expr::mul([Expr::rational(3, 2).unwrap(), x.clone()])),
        ),
        (SpectrumBoundary::Periodic, 0, n(0), n(1)),
        (
            SpectrumBoundary::Periodic,
            1,
            n(4),
            cos(Expr::mul([n(2), x.clone()])),
        ),
        (
            SpectrumBoundary::Periodic,
            2,
            n(4),
            sin(Expr::mul([n(2), x.clone()])),
        ),
        (
            SpectrumBoundary::Periodic,
            8191,
            n(8192 * 8192),
            cos(Expr::mul([n(8192), x.clone()])),
        ),
    ] {
        let pair = row
            .interval_mode(
                [n(0), crate::pi()],
                &boundary,
                index,
                &crate::Assumptions::new(),
            )
            .unwrap();
        assert_eq!(pair.eigenvalue.without_conditions(), lambda);
        assert_eq!(pair.eigenfunction.without_conditions(), mode);
    }
}

#[test]
fn weighted_robin_spectrum_contains_the_exponential_ground_state() {
    use crate::math::diffeq::greens::BoundaryCondition::{Dirichlet, Robin};
    let row = SturmLiouville {
        coordinate: Symbol::new("x"),
        p: n(3),
        q: n(5),
        weight: n(2),
        eigenvalue: n(99),
    };
    let robin = Robin {
        value: n(2),
        derivative: n(1),
    };
    let boundary = SpectrumBoundary::Separated([robin.clone(), robin.clone()]);
    let facts = crate::Assumptions::new();
    let ground = row
        .interval_mode([n(2), n(3)], &boundary, 0, &facts)
        .unwrap();
    assert_eq!(ground.eigenvalue, Expr::rational(-7, 2).unwrap());
    let excited = row
        .interval_mode([n(2), n(3)], &boundary, 1, &facts)
        .unwrap();
    let twice = Expr::mul([n(2), excited.eigenvalue]);
    assert_zero(
        normal_form(Expr::add([
            twice,
            n(-5),
            Expr::mul([n(-3), pow(&crate::pi(), 2)]),
        ]))
        .unwrap(),
    );
    assert!(
        row.interval_mode([n(1), n(0)], &boundary, 0, &facts)
            .is_err()
    );
    let mixed = SpectrumBoundary::Separated([Dirichlet, robin]);
    assert!(row.interval_mode([n(0), n(1)], &mixed, 1, &facts).is_err());
}

#[test]
fn spherical_spectrum_links_regular_poles_and_radial_dirichlet_modes() {
    let chart = OrthogonalChart::spherical(["r", "theta", "phi"].map(Symbol::new)).unwrap();
    let result = chart.separate(&ChartPde::Laplace, &[n(0), n(0)]).unwrap();
    let polar = result.spatial()[1].regular_polar_mode(0, 1).unwrap();
    assert_eq!(polar.eigenvalue, n(2));
    assert_eq!(
        polar.eigenfunction.without_conditions(),
        cos(Expr::symbol("theta"))
    );
    let radial = result.spatial()[0]
        .regular_ball_mode(crate::pi(), 4, &crate::Assumptions::new())
        .unwrap();
    assert_eq!(radial.eigenvalue.without_conditions(), n(25));
    let equation = ChartPde::Helmholtz {
        eigenvalue: radial.eigenvalue,
    };
    let result = chart.separate(&equation, &[n(0), n(0)]).unwrap();
    let factors = [radial.eigenfunction, n(1), n(1)];
    assert!(result.factor_residuals(&factors).unwrap().iter().all(zero));
    assert_zero(chart.residual(&equation, &Expr::mul(factors)).unwrap());
    let nonzero = chart.separate(&ChartPde::Laplace, &[n(6), n(4)]).unwrap();
    let tesseral = nonzero.spatial()[1].regular_polar_mode(2, 0).unwrap();
    assert_eq!(tesseral.eigenvalue, n(6));
    assert_eq!(
        tesseral.eigenfunction.without_conditions(),
        pow(&sin(Expr::symbol("theta")), 2)
    );
    assert_zero(
        nonzero.spatial()[1]
            .residual(&tesseral.eigenfunction)
            .unwrap(),
    );
    assert!(nonzero.spatial()[1].regular_polar_mode(1, 0).is_err());
    let high = nonzero.spatial()[1].regular_polar_mode(2, 48).unwrap();
    assert_eq!(high.eigenvalue, n(2550));
}

#[test]
fn chart_guards_survive_warp_extraction_on_a_non_euclidean_metric() {
    let [u, v, w] = ["u", "v", "w"].map(Expr::symbol);
    let patch = crate::DomainCondition::NonZero(Expr::add([u.clone(), v, w]));
    let scales = [n(1), u.clone(), u.clone()].map(|h| h.with_domain_condition(patch.clone()));
    let chart =
        OrthogonalChart::new(["u", "v", "w"].map(Symbol::new).to_vec(), scales.to_vec()).unwrap();
    let result = chart.separate(&ChartPde::Laplace, &[n(3), n(7)]).unwrap();
    assert!(result.domain_conditions().contains(&patch));
    assert_eq!(result.spatial()[0].q.without_conditions(), n(10));
    assert_eq!(result.spatial()[0].p, pow(&u, 2));
    let mut bad = result.spatial().to_vec();
    bad[1].eigenvalue = n(4);
    assert!(matches!(
        chart.certify_separation(&ChartPde::Laplace, n(0), bad),
        Err(PdeAnalysisError::VerificationFailed(_))
    ));
}

#[test]
fn stretched_coordinates_recover_anisotropic_diffusion_and_nonconstant_flux() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let coordinates = ["x", "y"].map(Symbol::new);
    let equation = ChartPde::Diffusion {
        time: Symbol::new("t"),
        diffusivity: n(1),
    };
    let chart = OrthogonalChart::new(
        coordinates.to_vec(),
        vec![Expr::rational(1, 2).unwrap(), Expr::rational(1, 3).unwrap()],
    )
    .unwrap();
    let result = chart.separate(&equation, &[n(13), n(9)]).unwrap();
    let factors = [sin(&x), cos(&y), exp(Expr::mul([n(-13), t]))];
    assert!(result.factor_residuals(&factors).unwrap().iter().all(zero));
    assert_zero(chart.residual(&equation, &Expr::mul(factors)).unwrap());
    let chart = OrthogonalChart::new(
        coordinates.to_vec(),
        vec![Expr::mul([n(2), x.clone()]), n(1)],
    )
    .unwrap();
    let equation = ChartPde::Helmholtz { eigenvalue: n(1) };
    let result = chart.separate(&equation, &[n(0)]).unwrap();
    let factors = [sin(pow(&x, 2)), n(1)];
    assert!(result.factor_residuals(&factors).unwrap().iter().all(zero));
    assert_zero(chart.residual(&equation, &Expr::mul(factors)).unwrap());
}

fn n(value: i32) -> Expr {
    Expr::integer(value)
}
fn pow(base: &Expr, exponent: i32) -> Expr {
    Expr::pow(base.clone(), exponent).unwrap()
}
fn assert_zero(value: Expr) {
    assert!(zero(&value), "not zero: {value}");
}
