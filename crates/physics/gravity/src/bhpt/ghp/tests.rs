use super::Direction::*;
use super::*;
use crate::bhpt::teukolsky::KerrMode;
use symrs_core::{Symbol, expand};
use symrs_diffgeom::MetricTensor;

#[test]
fn spin_and_boost_are_independently_checked() {
    let field = GhpScalar {
        value: int(3),
        weight: GhpType::new(1, 0),
    };
    assert_eq!(field.weight.spin(), BigRational::new(1.into(), 2.into()));
    assert_eq!(field.weight.boost(), field.weight.spin());
    let conjugate = field.conjugate();
    assert_eq!(conjugate.weight.spin(), -field.weight.spin());
    assert!(matches!(
        field.sum(&conjugate),
        Err(GhpError::TypeMismatch { .. })
    ));
    assert!(field.require(&GhpType::new(2, 1)).is_err());
    let product = field.product(&conjugate);
    assert_eq!(product.weight, Thorn.shift());
    assert_eq!(product.weight.prime(), ThornPrime.shift());
    assert_eq!(product.sum(&product).unwrap().value, int(18));
    let large = GhpType::new(BigInt::from(1) << 256usize, 0);
    assert_eq!(large.prime().prime(), large);
}

#[test]
fn projected_einstein_maxwell_and_weyl_fields_select_teukolsky_modes() {
    let (metric, tetrad) = geometry(int(1));
    let frame = GhpFrame::new(&metric, &tetrad).unwrap();
    let form = DifferentialForm::new(
        metric.chart().clone(),
        2,
        [(vec![1, 2], int(2)), (vec![0, 1], int(4))],
    )
    .unwrap();
    let [phi0, phi1, phi2] = frame.maxwell_scalars(&form).unwrap();
    let x = Expr::symbol("x");
    let inv_x = Expr::pow(x.clone(), -1).unwrap();
    assert_same(&phi0.value, &inv_x);
    assert_same(&phi1.value, &int(-2));
    assert_eq!(phi1.weight, GhpType::default());
    assert_eq!(phi2.weight, phi0.weight.prime());
    let curvature = metric.curvature().unwrap();
    let einstein = curvature.einstein().unwrap();
    let mixed = frame.component(&einstein, Thorn, ThornPrime).unwrap();
    assert_same(&mixed.value, &(half() * Expr::pow(x, -4).unwrap()));
    assert_eq!(mixed.weight, GhpType::default());
    let ll = frame.component(&einstein, Thorn, Thorn).unwrap();
    assert_eq!(ll.weight, phi0.product(&phi0.conjugate()).weight);
    let psi = weyl_scalars(&tetrad.weyl_scalars(&curvature).unwrap());
    for (s, field) in [(-2, &psi[4]), (-1, &phi2), (1, &phi0), (2, &psi[0])] {
        let mode = KerrMode::new(s, 1, int(1), int(0), int(1), int(0)).unwrap();
        assert!(field.require(&mode.ghp_type()).is_ok());
        assert!(field.require(&mode.ghp_type().prime()).is_err());
    }
    let wrong = DifferentialForm::zero(metric.chart().clone(), 1);
    assert!(matches!(
        frame.maxwell_scalars(&wrong),
        Err(GhpError::MaxwellDegree(1))
    ));
}

#[test]
fn local_boost_cancels_the_derivative_of_the_gauge_factor() {
    let v = Expr::symbol("v");
    let (metric, tetrad) = geometry(v.clone());
    let frame = GhpFrame::new(&metric, &tetrad).unwrap();
    let field = GhpScalar {
        weight: GhpType::new(1, 1),
        value: &v * &v,
    };
    let d = frame.derivative(Thorn, &field).unwrap();
    assert_eq!(d.weight, GhpType::new(2, 2));
    assert_same(&d.value, &(&v * &v));
    let d = frame.derivative(ThornPrime, &field).unwrap();
    assert_eq!(d.weight, GhpType::default());
    assert_same(&d.value, &(int(3) * half() * &v * &v));
}

#[test]
fn curvature_and_anholonomy_reproduce_all_six_ordered_commutators() {
    let (metric, tetrad) = geometry(int(1));
    let frame = GhpFrame::new(&metric, &tetrad).unwrap();
    let x = Expr::symbol("x");
    let field = GhpScalar {
        weight: GhpType::new(2, 0),
        value: &x * Expr::symbol("v") + Expr::symbol("y") + Expr::symbol("u"),
    };
    let legs = [Thorn, ThornPrime, Eth, EthPrime];
    for (i, &a) in legs.iter().enumerate() {
        for &b in &legs[i + 1..] {
            let ab = frame
                .derivative(a, &frame.derivative(b, &field).unwrap())
                .unwrap();
            let ba = frame
                .derivative(b, &frame.derivative(a, &field).unwrap())
                .unwrap();
            let bracket = frame.commutator(a, b, &field).unwrap();
            assert_eq!(bracket.weight, ab.weight);
            assert_eq!(bracket.weight, ba.weight);
            assert_same(&bracket.value, &(ab.value - ba.value));
        }
    }
    let boost = frame.commutator(Thorn, ThornPrime, &field).unwrap();
    assert_same(&boost.value, &field.value);
    let spin = frame.commutator(Eth, EthPrime, &field).unwrap();
    assert_same(
        &spin.value,
        &(-half() * &field.value * Expr::pow(x, -4).unwrap()),
    );
}

#[test]
fn transverse_pp_wave_bracket_contains_the_frame_derivative() {
    let x = Expr::symbol("x");
    let profile = &x * &x;
    let metric = MetricTensor::pp_wave(profile.clone()).unwrap();
    let transverse = |sign: i64| {
        [
            ComplexExpr::new(int(0), int(0)),
            ComplexExpr::new(int(0), int(0)),
            ComplexExpr::new(half(), sign * half()),
            ComplexExpr::new(-half(), sign * half()),
        ]
    };
    let tetrad = NullTetrad::new(
        &metric,
        [int(0), int(1), int(0), int(0)],
        [int(1), half() * profile, int(0), int(0)],
        transverse(1),
        transverse(-1),
    )
    .unwrap();
    let frame = GhpFrame::new(&metric, &tetrad).unwrap();
    let field = GhpScalar {
        weight: GhpType::default(),
        value: Expr::symbol("v"),
    };
    let bracket = frame.commutator(ThornPrime, Eth, &field).unwrap();
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert_same(&bracket.value, &(-half() * x * (1 + i)));
    assert_eq!(bracket.weight, GhpType::new(0, -2));
}

// ds² = v² du² − 2 du dv + 2 x² (dx² + dy²), with nonflat boost and spin connections.
fn geometry(boost: Expr) -> (MetricTensor, NullTetrad) {
    let chart = Chart::new(["u", "v", "x", "y"].map(Symbol::new).into()).unwrap();
    let v2 = Expr::pow(Expr::symbol("v"), 2).unwrap();
    let x = Expr::symbol("x");
    let scale = 2 * &x * &x;
    let metric = MetricTensor::with_signature(
        chart,
        vec![
            vec![v2.clone(), int(-1), int(0), int(0)],
            vec![int(-1), int(0), int(0), int(0)],
            vec![int(0), int(0), scale.clone(), int(0)],
            vec![int(0), int(0), int(0), scale],
        ],
        Signature::new(3, 1),
    )
    .unwrap();
    let inv = Expr::pow(boost.clone(), -1).unwrap();
    let pair = |sign: i64| {
        let c = half() * Expr::pow(x.clone(), -1).unwrap();
        [
            ComplexExpr::new(int(0), int(0)),
            ComplexExpr::new(int(0), int(0)),
            ComplexExpr::new(c.clone(), int(0)),
            ComplexExpr::new(int(0), sign * c),
        ]
    };
    let tetrad = NullTetrad::new(
        &metric,
        [int(0), boost, int(0), int(0)],
        [inv.clone(), half() * v2 * inv, int(0), int(0)],
        pair(1),
        pair(-1),
    )
    .unwrap();
    (metric, tetrad)
}

fn half() -> Expr {
    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
}

fn assert_same(a: &Expr, b: &Expr) {
    use symrs::simplification::{complex_im, complex_re};
    use symrs::{Assumptions, Predicate, RationalFunction};
    let mut chart = Assumptions::new();
    for name in ["u", "v", "x", "y"] {
        chart
            .assume(Predicate::Real(Expr::symbol(name)), true)
            .unwrap();
    }
    // Compare on the common regular chart, reducing I² = -1 before Q(u,v,x,y).
    let residual = expand(&(a - b)).unwrap();
    for part in [complex_re, complex_im] {
        let value = part(&residual, Some(&chart)).without_conditions();
        let reduced = RationalFunction::cancel_expr_algebraic(&value).unwrap();
        assert!(reduced.is_zero(), "{a} != {b}: {reduced}");
    }
}
