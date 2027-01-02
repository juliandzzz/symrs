use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::CadLimits;
use symrs::{Expr, Symbol};
use symrs_crnt::CrntError;
use symrs_crnt::deficiency::{DeficiencyAnalysis, DeficiencyTheorem, classify_deficiency_theorems};
use symrs_crnt::dynamics::{HurwitzAnalysis, SteadyStateSystem, reduced_jacobian};
use symrs_crnt::network::{Complex, Reaction, ReactionNetwork, Species};

#[test]
fn explicit_multiplication_parses_as_a_stoichiometric_coefficient() {
    assert_eq!("2*A".parse::<Complex>().unwrap(), "2A".parse().unwrap());
    assert_eq!(
        "2 * A + B".parse::<Complex>().unwrap(),
        "2A + B".parse().unwrap()
    );
    assert!("2**A".parse::<Complex>().is_err());
    assert!("2*".parse::<Complex>().is_err());
    assert!("*A".parse::<Complex>().is_err());

    let network = network(&[("2*A -> B", 1)]);
    assert_eq!(network.species().len(), 2);
    let matrix = network
        .stoichiometric_matrix(SymbolicMatrixLimits::default())
        .unwrap();
    assert_eq!(matrix.entry(0, 0).unwrap(), Expr::integer(-2));
    assert_eq!(matrix.entry(1, 0).unwrap(), Expr::integer(1));
    assert_eq!(
        network.mass_action_odes().unwrap(),
        [
            symrs::parse_expr("-2*A^2").unwrap(),
            symrs::parse_expr("A^2").unwrap()
        ]
    );
}

#[test]
fn deficiency_analysis_exposes_each_linkage_hypothesis() {
    let network = network(&[
        ("0 -> X", 1),
        ("X -> 0", 1),
        ("X -> 2X", 1),
        ("2X -> X", 1),
        ("Y -> 2Y", 1),
        ("2Y -> Y", 1),
    ]);
    let analysis = DeficiencyAnalysis::new(&network, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(analysis.deficiency(), 1);
    assert_eq!(analysis.terminal_class_count(), 2);
    let mut classes: Vec<_> = analysis
        .linkage_classes()
        .map(|class| (class.deficiency(), class.terminal_classes().len()))
        .collect();
    classes.sort_unstable();
    assert_eq!(classes, [(0, 1), (1, 1)]);
    assert_eq!(
        classify_deficiency_theorems(&analysis),
        DeficiencyTheorem::DeficiencyOneUnique
    );
}

#[test]
fn complex_balance_is_exact_at_a_quadratic_surd() {
    let network = network(&[("0 -> 2X", 2), ("2X -> 0", 1)]);
    let root = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap();
    let point = |value: Expr| BTreeMap::from([(Symbol::new("X"), value)]);
    assert!(
        network
            .is_complex_balanced_exact(&point(root.clone()))
            .unwrap()
    );
    assert!(
        !network
            .is_complex_balanced_exact(&point(Expr::integer(1)))
            .unwrap()
    );
    let three = Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into())).unwrap();
    assert!(!network.is_complex_balanced_exact(&point(three)).unwrap());
    let negative = Expr::mul([Expr::integer(-1), root.clone()]);
    assert!(matches!(
        network.is_complex_balanced_exact(&point(negative)),
        Err(CrntError::NonPositiveValue(_))
    ));
    assert!(matches!(
        network.is_complex_balanced_exact(&BTreeMap::new()),
        Err(CrntError::MissingValue(_))
    ));
    let shifted = Expr::add([root, Expr::integer(1)]);
    assert!(matches!(
        network.is_complex_balanced_exact(&point(shifted)),
        Err(CrntError::UnsupportedPointValue(_))
    ));
    let wide = Expr::add((0..5_000).map(|index| Expr::symbol(format!("x{index}"))));
    assert!(matches!(
        network.is_complex_balanced_exact(&point(wide)),
        Err(CrntError::UnsupportedPointValue(_))
    ));
}

#[test]
fn positive_steady_state_count_matches_the_schlogl_cubic() {
    let network = network(&[
        ("0 -> X", 6),
        ("X -> 0", 11),
        ("2X -> 3X", 6),
        ("3X -> 2X", 1),
    ]);
    let system = SteadyStateSystem::new(&network, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(
        system
            .count_positive_steady_states(CadLimits::default())
            .unwrap(),
        3
    );
}

#[test]
fn boundary_decision_handles_a_long_linear_chain() {
    let names: Vec<String> = (0..10).map(|index| format!("X{index}")).collect();
    let network = ReactionNetwork::new(names.windows(2).map(|pair| {
        Reaction::parse(&format!("{} -> {}", pair[0], pair[1]), Expr::integer(1)).unwrap()
    }))
    .unwrap();
    let species = |range: &[String]| {
        range
            .iter()
            .map(|name| Species::new(name).unwrap())
            .collect::<Vec<_>>()
    };
    assert!(
        network
            .decide_boundary_equilibria(&[Expr::integer(1)], &species(&names[..9]))
            .unwrap()
    );
    assert!(
        !network
            .decide_boundary_equilibria(&[Expr::integer(1)], &species(&names[1..]))
            .unwrap()
    );
    assert!(
        !network
            .decide_boundary_equilibria(&[Expr::integer(1)], &species(&names[..8]))
            .unwrap()
    );
}

#[test]
fn edelstein_multistationarity_is_decided_by_the_curve_reduction() {
    let network = network(&[
        ("A -> 2A", 31),
        ("2A -> A", 1),
        ("A+B -> C", 1),
        ("C -> A+B", 1),
        ("C -> B", 1),
        ("B -> C", 1),
    ]);
    assert!(network.decide_multistationarity().unwrap().is_true());
}

#[test]
fn reversible_pair_has_no_multistationarity() {
    let network = network(&[("A -> B", 1), ("B -> A", 1)]);
    assert!(!network.decide_multistationarity().unwrap().is_true());
}

#[test]
fn diagonal_order_seven_hurwitz_polynomial_fits_the_default_budget() {
    let network =
        ReactionNetwork::new((1..=7).map(|index| {
            Reaction::parse(&format!("X{index} -> 0"), Expr::integer(index)).unwrap()
        }))
        .unwrap();
    let limits = SymbolicMatrixLimits::default();
    let jacobian = reduced_jacobian(&network, limits).unwrap();
    let analysis =
        HurwitzAnalysis::from_jacobian(&jacobian, &Symbol::new("lambda"), limits).unwrap();
    let expected = (1..=7).fold(Expr::integer(1), |product, index| {
        Expr::mul([
            product,
            Expr::add([Expr::symbol("lambda"), Expr::integer(index)]),
        ])
    });
    assert_eq!(
        analysis.characteristic_polynomial(),
        &symrs::Polynomial::from_expr(&expected).unwrap()
    );
}

#[test]
fn complex_balance_accepts_two_independent_quadratic_surds() {
    let network = ReactionNetwork::new([
        Reaction::parse("0 -> X", Expr::integer(2)).unwrap(),
        Reaction::parse("X -> 0", Expr::symbol("k1")).unwrap(),
        Reaction::parse("0 -> Y", Expr::integer(3)).unwrap(),
        Reaction::parse("Y -> 0", Expr::symbol("k2")).unwrap(),
    ])
    .unwrap();
    let root = |value: i32| {
        Expr::pow_rational(Expr::integer(value), BigRational::new(1.into(), 2.into())).unwrap()
    };
    let point = BTreeMap::from([
        (Symbol::new("X"), root(2)),
        (Symbol::new("Y"), root(3)),
        (Symbol::new("k1"), root(2)),
        (Symbol::new("k2"), root(3)),
    ]);
    assert!(network.is_complex_balanced_exact(&point).unwrap());
}

fn network(rules: &[(&str, i32)]) -> ReactionNetwork {
    ReactionNetwork::new(
        rules
            .iter()
            .map(|(rule, rate)| Reaction::parse(rule, Expr::integer(*rate)).unwrap()),
    )
    .unwrap()
}
