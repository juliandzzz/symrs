use std::collections::BTreeMap;

use symrs::math::numeric::eval::{binary64_work_precision, evaluate_real_binary64};
use symrs::{
    Expr, HighPrecisionReal, NumericEvaluationError, ParseMode, Symbol, parse_expr_with_mode,
};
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
    parse_expr_with_mode(s, ParseMode::MathematicaRealRationalPowers)
        .unwrap_or_else(|error| panic!("{s}: {error}"))
}

fn complex(re: &str, im: &str) -> ComplexExpr {
    ComplexExpr::new(e(re), e(im))
}
