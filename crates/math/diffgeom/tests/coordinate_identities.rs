use std::collections::BTreeMap;

use symrs::math::numeric::eval::{binary64_work_precision, evaluate_real_binary64};
use symrs::math::{HighPrecisionReal, NumericEvaluationError};
use symrs::{Expr, ParseMode, ParseOptions, Symbol, parse_expr_with};
use symrs_diffgeom::symplectic::{ChartMap, SymplecticForm};
use symrs_diffgeom::{
    Chart, ComplexExpr, CoordinateTensor, DifferentialForm, MetricTensor, NullTetrad, PetrovType,
    Signature, brans_dicke, killing_conserved_quantity,
};

#[test]
fn scalar_curvature_of_an_unspecified_warp() {
    let metric = MetricTensor::with_signature(
        chart(["x", "y"]),
        vec![vec![e("1"), e("0")], vec![e("0"), e("f[x]^2")]],
        Signature::new(2, 0),
    )
    .unwrap();
    assert_eq!(
        metric.ricci_scalar().unwrap().without_conditions(),
        e("-2*Derivative[2, f, x]/f[x]").without_conditions(),
    );
}

#[test]
fn inverse_square_root_normalizes_a_null_tetrad() {
    let metric = MetricTensor::minkowski(4).unwrap();
    let tetrad = NullTetrad::new(
        &metric,
        ["1", "1", "0", "0"].map(e),
        ["1/2", "-1/2", "0", "0"].map(e),
        [
            complex("0", "0"),
            complex("0", "0"),
            complex("1/sqrt[2]", "0"),
            complex("0", "1/sqrt[2]"),
        ],
        [
            complex("0", "0"),
            complex("0", "0"),
            complex("1/sqrt[2]", "0"),
            complex("0", "-1/sqrt[2]"),
        ],
    )
    .unwrap();
    let scalars = tetrad.weyl_scalars(&metric.curvature().unwrap()).unwrap();
    assert_eq!(scalars.petrov_type().unwrap(), PetrovType::O);
}

#[test]
fn nonazimuthal_killing_vector_has_a_first_integral_on_the_meridian() {
    let metric = MetricTensor::sphere2(e("1")).unwrap();
    let vector = CoordinateTensor::vector(
        metric.chart().clone(),
        vec![e("sin[phi]"), e("cos[phi]*cos[theta]/sin[theta]")],
    )
    .unwrap();
    assert!(metric.killing_equations(&vector).unwrap().is_zero());
    let quantity =
        killing_conserved_quantity(&metric, &vector, &Symbol::new("s"), &[e("s"), e("Pi/2")])
            .unwrap();
    assert_eq!(quantity.without_conditions(), e("1"));
}

#[test]
fn polar_action_angle_map_is_darboux_on_its_regular_domain() {
    let target = chart(["x", "y"]);
    let omega = SymplecticForm::canonical(target.clone()).unwrap();
    let map = ChartMap::new(
        chart(["q", "p"]),
        target,
        vec![e("sqrt[2*q]*cos[p]"), e("sqrt[2*q]*sin[p]")],
    )
    .unwrap();
    let coefficient = map
        .certify_darboux(&omega)
        .unwrap()
        .coefficient(&[0, 1])
        .unwrap();
    assert_eq!(coefficient.without_conditions(), e("1"));
    assert!(!coefficient.domain_conditions().is_empty());
}

#[test]
fn spherical_flrw_satisfies_the_off_shell_noether_identity() {
    let metric = MetricTensor::flrw_with_scale_factor(e("t"), 0).unwrap();
    let equations = brans_dicke(&metric, &e("t"), &e("0"), &e("0"), &Symbol::new("Phi")).unwrap();
    assert!(equations.noether_residual().unwrap().is_zero());
}

#[test]
fn degree_one_spherical_harmonic_has_hodge_eigenvalue_two() {
    let metric = MetricTensor::sphere2(e("1")).unwrap();
    let harmonic = DifferentialForm::new(
        metric.chart().clone(),
        0,
        [(vec![], e("sin[theta]*cos[phi]"))],
    )
    .unwrap();
    let laplacian = harmonic.laplace_de_rham(&metric).unwrap();
    assert_eq!(
        laplacian.coefficient(&[]).unwrap().without_conditions(),
        e("2*sin[theta]*cos[phi]")
    );
}

#[test]
fn rational_kerr_volume_density_is_sigma_on_the_regular_locus() {
    let cross = "-2*M*r*a*(1-y^2)/(r^2+a^2*y^2)";
    let metric = MetricTensor::with_signature(
        chart(["t", "r", "y", "phi"]),
        vec![
            ["2*M*r/(r^2+a^2*y^2)-1", "0", "0", cross].map(e).to_vec(),
            ["0", "(r^2+a^2*y^2)/(r^2-2*M*r+a^2)", "0", "0"]
                .map(e)
                .to_vec(),
            ["0", "0", "(r^2+a^2*y^2)/(1-y^2)", "0"].map(e).to_vec(),
            [
                cross,
                "0",
                "0",
                "(1-y^2)*(r^2+a^2+2*M*r*a^2*(1-y^2)/(r^2+a^2*y^2))",
            ]
            .map(e)
            .to_vec(),
        ],
        Signature::new(3, 1),
    )
    .unwrap();
    let density = metric.volume_density().unwrap();
    assert_eq!(density.without_conditions(), e("r^2+a^2*y^2"));
    assert!(
        metric
            .domain_conditions()
            .iter()
            .all(|guard| density.domain_conditions().contains(guard))
    );
}

#[test]
fn volume_density_does_not_assume_coordinates_positive() {
    let metric =
        MetricTensor::with_signature(chart(["x"]), vec![vec![e("x^2")]], Signature::new(1, 0))
            .unwrap();
    let density = metric.volume_density().unwrap();
    let negative = symrs::substitute(&density, &[(e("x"), e("-3"))].into()).unwrap();
    assert_eq!(negative.without_conditions(), e("3"));
}

#[test]
fn angular_factors_cancel_after_expanding_products_of_sums() {
    let tensor = CoordinateTensor::from_components(
        chart(["theta"]),
        0,
        0,
        vec![e("((sin[theta]+x)*(sin[theta]-x)+cos[theta]^2)/(1-x^2)")],
    )
    .unwrap();
    let quotient = tensor.component(&[]).unwrap();
    assert_eq!(quotient.without_conditions(), e("1"));
    assert!(!quotient.domain_conditions().is_empty());
}

#[test]
fn metric_radicands_preserve_root_guards_and_compact_factors() {
    for degree in [8, 128, 2048] {
        let compact = format!("(a+b)^{degree}+(x+y)*(u+v)");
        let original = e(&format!("({compact}+c*(x+y))^(1/2)"));
        let expected = e(&format!("({compact}+c*x+c*y)^(1/2)"));
        let metric = MetricTensor::new(chart(["x"]), vec![vec![original.clone()]]).unwrap();
        let component = metric.component(0, 0).unwrap();
        assert_eq!(
            component.without_conditions(),
            expected.without_conditions()
        );
        for guard in original.domain_conditions() {
            assert!(component.domain_conditions().contains(guard));
        }
    }
}

#[test]
fn connection_observes_per_metric_scalar_budget() {
    let metric = MetricTensor::schwarzschild(e("M")).unwrap();
    let limits = symrs_diffgeom::DiffgeomLimits::default().with_max_scalar_nodes(2);
    assert!(matches!(
        metric.clone().with_limits(limits).connection(),
        Err(symrs_diffgeom::GeometryError::Limit {
            resource: "scalar expression nodes",
            limit: 2
        })
    ));
    assert!(metric.connection().is_ok());
}

#[test]
fn symbolic_kerr_invariants() {
    let metric = MetricTensor::kerr(e("M"), e("a")).unwrap();
    let connection = metric.connection().unwrap();
    let curvature = connection.curvature().unwrap();
    assert!(curvature.ricci().is_zero());
    let invariant = curvature.kretschmann().unwrap();
    assert!(!invariant.domain_conditions().is_empty());
    // In the cos(theta) basis the invariant must be rational in y alone.
    let rational = symrs::substitute(
        &invariant.without_conditions(),
        &[(e("cos[theta]"), e("y"))].into(),
    )
    .unwrap();
    let expected = e("48*M^2*(r^6-15*a^2*r^4*y^2+15*a^4*r^2*y^4-a^6*y^6)/(r^2+a^2*y^2)^6");
    assert_eq!(
        symrs::RationalFunction::from_expr_algebraic(&rational).unwrap(),
        symrs::RationalFunction::from_expr_algebraic(&expected).unwrap()
    );
    let derivative = connection
        .covariant_derivative(&curvature.weyl().unwrap())
        .unwrap();
    assert_eq!(derivative.variance(), (0, 5));
    // ∇ᵣ C_{trtr} at a=0; the final slot selects the differentiating direction.
    let radial = derivative.component(&[0, 1, 0, 1, 1]).unwrap();
    let static_limit =
        symrs::substitute(&radial.without_conditions(), &[(e("a"), e("0"))].into()).unwrap();
    assert_eq!(
        symrs::RationalFunction::cancel_expr_algebraic(&static_limit)
            .unwrap()
            .without_conditions(),
        e("6*M/r^4").without_conditions()
    );
}

#[test]
fn dense_metric_with_symbolic_entries_has_the_rank_one_inverse() {
    // I + u uᵀ with u=(1, …, 1, sin(x)). Its inverse is I − u uᵀ/(1 + uᵀu).
    let chart = chart(["x", "y", "z", "u", "v", "w", "t"]);
    let mut u = vec![e("1"); chart.dimension()];
    u[0] = e("sin[x]");
    let rows = u
        .iter()
        .enumerate()
        .map(|(i, a)| {
            u.iter()
                .enumerate()
                .map(|(j, b)| {
                    Expr::add([
                        Expr::integer(i64::from(i == j)),
                        Expr::mul([a.clone(), b.clone()]),
                    ])
                })
                .collect()
        })
        .collect();
    let metric = MetricTensor::new(chart, rows).unwrap();
    assert_eq!(metric.determinant().without_conditions(), e("7+sin[x]^2"));
    let off_diagonal = metric.inverse_component(0, 6).unwrap();
    assert_eq!(
        off_diagonal.without_conditions(),
        e("-sin[x]/(7+sin[x]^2)").without_conditions()
    );
    assert!(!off_diagonal.domain_conditions().is_empty());
}

#[test]
fn accelerated_plebanski_demianski_curvature() {
    // Full dyonic quartics, not a local jet or a numerical specialization.
    let p = "(k+2*n*p-epsilon*p^2+2*alpha*M*p^3-(alpha^2*(k+e^2+g^2)+Lambda/3)*p^4)";
    let q = "(k+e^2+g^2-2*M*q+epsilon*q^2-2*alpha*n*q^3-(alpha^2*k+Lambda/3)*q^4)";
    let sigma = "(q^2+p^2)";
    let omega = "(1-alpha*p*q)";
    let cross = e(&format!("(q^2*{p}+p^2*{q})/({sigma}*{omega}^2)"));
    let metric = MetricTensor::with_signature(
        chart(["tau", "q", "p", "sigma"]),
        vec![
            vec![
                e(&format!("({p}-{q})/({sigma}*{omega}^2)")),
                e("0"),
                e("0"),
                cross.clone(),
            ],
            vec![
                e("0"),
                e(&format!("{sigma}/({q}*{omega}^2)")),
                e("0"),
                e("0"),
            ],
            vec![
                e("0"),
                e("0"),
                e(&format!("{sigma}/({p}*{omega}^2)")),
                e("0"),
            ],
            vec![
                cross,
                e("0"),
                e("0"),
                e(&format!("(q^4*{p}-p^4*{q})/({sigma}*{omega}^2)")),
            ],
        ],
        Signature::new(3, 1),
    )
    .unwrap()
    .with_limits(symrs_diffgeom::DiffgeomLimits::default().with_max_scalar_nodes(65_536));
    let connection = metric.connection().unwrap();
    let curvature = connection.curvature().unwrap();
    assert_eq!(curvature.ricci_scalar().without_conditions(), e("4*Lambda"));
    assert!(!curvature.ricci_scalar().domain_conditions().is_empty());
    let radial = curvature.ricci().component(&[1, 1]).unwrap();
    let expected = e(&format!(
        "({sigma}/({q}*{omega}^2))*(Lambda-(e^2+g^2)*{omega}^4/{sigma}^2)"
    ));
    assert_eq!(
        symrs::RationalFunction::from_expr_algebraic(radial).unwrap(),
        symrs::RationalFunction::from_expr_algebraic(&expected).unwrap(),
    );
    assert!(!curvature.riemann().is_zero());
    let weyl = curvature.weyl().unwrap();
    let component = weyl.component(&[0, 1, 0, 1]).unwrap();
    assert!(!component.is_zero());
    let swapped = weyl.component(&[1, 0, 0, 1]).unwrap();
    assert_eq!(component.domain_conditions(), swapped.domain_conditions());
    let antisymmetry = Expr::add([component.clone(), swapped.clone()]);
    assert!(
        symrs::RationalFunction::from_expr_algebraic(&antisymmetry)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn rotating_kerr_is_ricci_flat() {
    let metric = MetricTensor::kerr(e("1"), e("1/2")).unwrap();
    assert!(metric.curvature().unwrap().ricci().is_zero());
}

#[test]
fn rotating_kerr_certifies_the_kinnersley_tetrad() {
    let metric = MetricTensor::kerr(e("1"), e("1/2")).unwrap();
    let delta = e("r^2 - 2*r + 1/4");
    let rho = e("r^2 + cos[theta]^2/4");
    let h = Expr::mul([e("sqrt[2]"), rho.clone()]);
    let divide = |n, d: &Expr| Expr::mul([e(n), Expr::pow(d.clone(), -1).unwrap()]);
    let ell = [
        divide("r^2+1/4", &delta),
        e("1"),
        e("0"),
        divide("1/2", &delta),
    ];
    let n = [
        divide("r^2/2+1/8", &rho),
        Expr::mul([delta, divide("-1/2", &rho)]),
        e("0"),
        divide("1/4", &rho),
    ];
    let parts = [
        [
            divide("sin[theta]*cos[theta]/4", &h),
            divide("r*sin[theta]/2", &h),
        ],
        [e("0"), e("0")],
        [divide("r", &h), divide("-cos[theta]/2", &h)],
        [
            divide("cos[theta]/(2*sin[theta])", &h),
            divide("r/sin[theta]", &h),
        ],
    ];
    let m = parts.clone().map(|[re, im]| ComplexExpr::new(re, im));
    let m_bar = parts.map(|[re, im]| ComplexExpr::new(re, Expr::mul([e("-1"), im])));
    NullTetrad::new(&metric, ell, n, m, m_bar).unwrap();
}

#[test]
fn de_sitter_scalar_can_be_sampled_in_the_regular_static_chart() {
    let metric = MetricTensor::de_sitter(e("2")).unwrap();
    let invariant = metric.kretschmann_scalar().unwrap();
    let evaluate_at = |r, theta| {
        let bindings = BTreeMap::from([("r", r), ("theta", theta)].map(|(name, value)| {
            (
                Symbol::new(name),
                HighPrecisionReal::from_f64(value, binary64_work_precision()).unwrap(),
            )
        }));
        evaluate_real_binary64(&invariant, &bindings)
    };
    let regular = evaluate_at(1.0, std::f64::consts::FRAC_PI_2)
        .unwrap_or_else(|error| panic!("{error}: {invariant}"));
    assert_eq!(regular, 1.5);
    assert!(matches!(
        evaluate_at(2.0, std::f64::consts::FRAC_PI_2),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
    assert!(matches!(
        evaluate_at(1.0, 0.0),
        Err(NumericEvaluationError::DomainViolation(_))
    ));
}

#[test]
fn spherical_charged_kretschmann_scalar_has_no_angular_factor() {
    let metric = MetricTensor::new(
        chart(["t", "r", "theta", "phi"]),
        [
            ["-(1-2*M/r+Q^2/r^2)", "0", "0", "0"],
            ["0", "1/(1-2*M/r+Q^2/r^2)", "0", "0"],
            ["0", "0", "r^2", "0"],
            ["0", "0", "0", "r^2*sin[theta]^2"],
        ]
        .map(|row| row.map(e).to_vec())
        .to_vec(),
    )
    .unwrap();
    let invariant = metric.kretschmann_scalar().unwrap();
    assert_eq!(
        invariant.without_conditions(),
        e("(-96*M*r*Q^2+48*M^2*r^2+56*Q^4)/r^8").without_conditions()
    );
    assert!(!invariant.domain_conditions().is_empty());
}

fn chart<const N: usize>(names: [&str; N]) -> Chart {
    Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
}

fn e(s: &str) -> Expr {
    parse_expr_with(
        s,
        ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
    )
    .unwrap_or_else(|error| panic!("{s}: {error}"))
}

fn complex(re: &str, im: &str) -> ComplexExpr {
    ComplexExpr::new(e(re), e(im))
}
