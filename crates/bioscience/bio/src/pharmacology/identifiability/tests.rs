use num_bigint::BigInt;
use symrs::{Expr, Polynomial};

use super::super::tmdd::{BindingReduction, TmddRates};

use super::*;

#[test]
fn one_compartment_mm_parameters_are_globally_identifiable() {
    let x = e("x");
    let v = e("vmax");
    let k = e("km");
    let u = e("u");
    let rate = mm_rhs(&x, &u);
    let model = model([("x", rate)], &["vmax", "km"], &["u"], [("y", x)]);
    let limits = IdentifiabilityLimits::default();
    let report = model.analyze_global(limits).unwrap();
    assert_eq!(report.local().augmented_rank(), 3);
    assert_eq!(
        report.parameters(),
        &[
            (s("vmax"), GlobalIdentifiability::GloballyIdentifiable),
            (s("km"), GlobalIdentifiability::GloballyIdentifiable),
        ]
    );
    let io = model.input_output_characteristic_set(limits).unwrap();
    assert_eq!(io.source_denominators().len(), 1);
    assert_eq!(io.equations().len(), 1);
    let dy = io.ring().coordinate(&s("y"), &[1]).unwrap();
    let y = e("y");
    assert_reduces(&io, &((k + y.clone()) * (dy - u) + v * y));
}

#[test]
fn two_compartment_mm_eliminates_the_unmeasured_exchange_state() {
    let central = e("x");
    let peripheral = e("z");
    let u = e("u");
    let exchange = &peripheral - &central;
    let model = model(
        [("x", mm_rhs(&central, &u) + &exchange), ("z", -exchange)],
        &["vmax", "km"],
        &["u"],
        [("y", central)],
    );
    let io = model
        .input_output_characteristic_set(IdentifiabilityLimits::default())
        .unwrap();
    assert_eq!(io.equations().len(), 1);
    let ring = io.ring();
    let dy = ring.coordinate(&s("y"), &[1]).unwrap();
    let ddy = ring.coordinate(&s("y"), &[2]).unwrap();
    let du = ring.coordinate(&s("u"), &[1]).unwrap();
    let k = e("km");
    let v = e("vmax");
    let y = e("y");
    let denominator = &k + &y;
    let equation = Expr::pow(denominator.clone(), 2).unwrap() * (ddy - du + 2 * &dy - u)
        + &v * k * dy
        + denominator * v * y;
    assert_reduces(&io, &equation);
}

fn mm_rhs(central: &Expr, input: &Expr) -> Expr {
    TmddRates {
        linear_elimination: Expr::integer(0),
        association: Expr::integer(1),
        dissociation: e("km"),
        receptor_synthesis: e("vmax"),
        receptor_degradation: e("vmax"),
        complex_internalization: e("vmax"),
    }
    .michaelis_menten_limit(
        BindingReduction::QuasiEquilibrium,
        central,
        &Expr::integer(1),
        input,
    )
    .unwrap()
    .free_drug_rhs
}

#[test]
fn target_binding_io_conservation_eliminates_hidden_free_target() {
    let ligand = e("l");
    let target = e("r");
    let complex = e("c");
    let rates = TmddRates {
        linear_elimination: e("ke"),
        association: e("kon"),
        dissociation: e("koff"),
        receptor_synthesis: Expr::integer(1),
        receptor_degradation: Expr::integer(1),
        complex_internalization: e("ki"),
    };
    let [dl, dr, dc] = rates.rhs(&[ligand.clone(), target, complex.clone()], &e("u"));
    let model = model(
        [("l", dl), ("r", dr), ("c", dc)],
        &["ke", "ki", "kon", "koff"],
        &["u"],
        [("yl", ligand), ("yc", complex)],
    );
    let io = model
        .input_output_characteristic_set(IdentifiabilityLimits::default())
        .unwrap();
    assert_eq!(io.equations().len(), 2);
    for equation in io.equations() {
        assert!(
            equation
                .variables()
                .iter()
                .all(|symbol| !["l", "r", "c"].contains(&symbol.name()))
        );
    }
    let ring = io.ring();
    let dl = ring.coordinate(&s("yl"), &[1]).unwrap();
    let dc = ring.coordinate(&s("yc"), &[1]).unwrap();
    assert_reduces(
        &io,
        &(dl.clone() + dc.clone() - e("u") + e("ke") * e("yl") + e("ki") * e("yc")),
    );
    let ddc = ring.coordinate(&s("yc"), &[2]).unwrap();
    let target_balance = dc.clone() + (e("ki") + e("koff")) * e("yc");
    let expected = e("yl") * (ddc + (e("ki") + e("koff")) * dc.clone())
        - dl * target_balance.clone()
        - e("kon") * Expr::pow(e("yl"), 2).unwrap() * (1 - dc - e("ki") * e("yc"))
        + e("yl") * target_balance;
    assert_reduces(&io, &expected);
}

#[test]
fn local_rank_is_not_global_and_the_plateau_layer_matters() {
    let p_squared = Expr::pow(e("p"), 2).unwrap();
    let limits = IdentifiabilityLimits::default();
    let ambiguous = model([("x", p_squared.clone())], &["p"], &[], [("y", e("x"))]);
    let report = ambiguous.analyze_global(limits).unwrap();
    assert_eq!(report.local().augmented_rank(), 2);
    assert_eq!(
        report.parameters(),
        &[(
            s("p"),
            GlobalIdentifiability::LocallyButNotGloballyIdentifiable { degree: 2 }
        )]
    );
    let resolving = model(
        [("x", e("p"))],
        &["p"],
        &[],
        [("y", e("x")), ("z", p_squared)],
    );
    assert_eq!(
        resolving
            .analyze_local(limits.with_max_jet_order(0))
            .unwrap()
            .jet_order(),
        0
    );
    assert!(matches!(
        resolving.analyze_global(limits.with_max_jet_order(0)),
        Err(IdentifiabilityError::ResourceLimit {
            resource: "jet order",
            ..
        })
    ));
    let resolved = resolving
        .analyze_global(limits.with_max_jet_order(1))
        .unwrap();
    assert_eq!(
        resolved.parameters(),
        &[(s("p"), GlobalIdentifiability::GloballyIdentifiable)]
    );
}

#[test]
fn parameter_products_are_identifiable_without_identifying_the_factors() {
    let product = e("a") * e("b");
    let model = model(
        [("x", -product.clone() * e("x"))],
        &["a", "b"],
        &[],
        [("y", e("x"))],
    );
    let limits = IdentifiabilityLimits::default();
    let local = model.analyze_local(limits).unwrap();
    assert_eq!(local.augmented_rank(), 2);
    assert_eq!(
        local.parameters(),
        &[
            (s("a"), LocalIdentifiability::Unidentifiable),
            (s("b"), LocalIdentifiability::Unidentifiable)
        ]
    );
    assert_eq!(
        local.laurent_monomial_exponents(limits).unwrap(),
        vec![vec![BigInt::from(1), BigInt::from(1)]]
    );
    assert!(
        local
            .identifies_combination(&f(product.clone()), limits)
            .unwrap()
    );
    assert!(
        !local
            .identifies_combination(&f(e("a") + e("b")), limits)
            .unwrap()
    );
    assert_eq!(
        model.analyze_combination(&f(product), limits).unwrap(),
        GlobalIdentifiability::GloballyIdentifiable
    );
}

#[test]
fn known_input_jets_and_time_are_not_unknown_coordinates() {
    let model = model(
        [("x", e("p") * e("t") * e("u"))],
        &["p"],
        &["u"],
        [("y", e("x") + e("u"))],
    );
    let report = model
        .analyze_global(IdentifiabilityLimits::default())
        .unwrap();
    assert_eq!(report.local().augmented_rank(), 2);
    assert_eq!(
        report.parameters(),
        &[(s("p"), GlobalIdentifiability::GloballyIdentifiable)]
    );
}

#[test]
fn minimum_measurements_distinguish_parameters_from_nuisance_states() {
    let model = model(
        [
            ("x", -e("a") * e("x")),
            ("z", -e("b") * e("z")),
            ("w", 0.into()),
        ],
        &["a", "b"],
        &[],
        [("y", e("x"))],
    );
    let limits = IdentifiabilityLimits::default();
    let global = model.analyze_global(limits).unwrap();
    assert_eq!(
        global.parameters(),
        &[
            (s("a"), GlobalIdentifiability::GloballyIdentifiable),
            (s("b"), GlobalIdentifiability::Unidentifiable)
        ]
    );
    let candidates = [s("x"), s("z"), s("w")];
    assert_eq!(
        model
            .minimal_state_measurements(&candidates, MeasurementGoal::Parameters, limits)
            .unwrap(),
        Some(vec![s("z")])
    );
    assert_eq!(
        model
            .minimal_state_measurements(&candidates, MeasurementGoal::AugmentedState, limits)
            .unwrap(),
        Some(vec![s("z"), s("w")])
    );
    assert_eq!(
        model
            .minimal_state_measurements(&[s("x"), s("w")], MeasurementGoal::Parameters, limits)
            .unwrap(),
        None
    );
    assert!(matches!(
        model.minimal_state_measurements(
            &candidates,
            MeasurementGoal::Parameters,
            limits.with_max_measurement_subsets(1)
        ),
        Err(IdentifiabilityError::ResourceLimit {
            resource: "measurement subsets",
            ..
        })
    ));
}

#[test]
fn resource_limits_and_invalid_models_fail_closed() {
    let model = model([("x", e("p") * e("x"))], &["p"], &[], [("y", e("x"))]);
    let limits = IdentifiabilityLimits::default();
    assert!(matches!(
        model.analyze_local(limits.with_max_symbolic_work(0)),
        Err(IdentifiabilityError::ResourceLimit {
            resource: "symbolic work",
            ..
        })
    ));
    assert!(matches!(
        model.input_output_characteristic_set(
            limits.with_differential(DiffAlgebraLimits::default().with_max_steps(0))
        ),
        Err(IdentifiabilityError::Differential(
            DiffAlgebraError::StepLimit(0)
        ))
    ));
    assert!(
        matches!(RationalOde::new(s("t"), vec![(s("x"), f(e("alien")))], vec![], vec![], vec![(s("y"), f(e("x")))]),
        Err(IdentifiabilityError::UndeclaredSymbol(symbol)) if symbol == s("alien"))
    );
}

fn assert_reduces(io: &InputOutputCharacteristicSet, relation: &Expr) {
    let polynomial = Polynomial::from_expr(relation).unwrap();
    let remainder = io
        .chain()
        .reduce(&polynomial, DiffAlgebraLimits::default())
        .unwrap();
    assert!(
        remainder.is_zero(),
        "nonzero differential remainder {remainder}"
    );
}

fn model<const N: usize, const M: usize>(
    dynamics: [(&str, Expr); N],
    parameters: &[&str],
    inputs: &[&str],
    outputs: [(&str, Expr); M],
) -> RationalOde {
    RationalOde::new(
        s("t"),
        dynamics
            .into_iter()
            .map(|(name, rhs)| (s(name), f(rhs)))
            .collect(),
        parameters.iter().map(|name| s(name)).collect(),
        inputs.iter().map(|name| s(name)).collect(),
        outputs
            .into_iter()
            .map(|(name, rhs)| (s(name), f(rhs)))
            .collect(),
    )
    .unwrap()
}

fn e(name: &str) -> Expr {
    Expr::symbol(name)
}
fn s(name: &str) -> Symbol {
    Symbol::new(name)
}
fn f(expr: Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(&expr).unwrap()
}
