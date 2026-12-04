use super::*;
use symrs::{Assumptions, DomainCondition, PredicateDecision};

#[test]
fn conditional_mean_gradient_is_centered_and_represents_a_tangent() {
    let symbols = ["p0", "p1", "p2"].map(Symbol::new);
    let [p0, p1, p2] = ["p0", "p1", "p2"].map(Expr::symbol);
    let functional = Expr::mul([
        p1.clone(),
        Expr::pow(Expr::add([p0.clone(), p1.clone()]), -1).unwrap(),
    ]);
    let extension = Expr::add([
        functional.clone(),
        Expr::mul([
            p2.clone(),
            Expr::add([p0.clone(), p1.clone(), p2.clone(), Expr::integer(-1)]),
        ]),
    ]);
    let law = [r(1, 5), r(3, 10), r(1, 2)];
    let mut at_law = Vec::new();
    for parameter in [functional, extension] {
        let formulas = finite_support_eif(&parameter, &symbols).unwrap();
        assert!(
            formulas
                .iter()
                .flat_map(Expr::free_symbols_iter)
                .all(|symbol| symbols.contains(symbol))
        );
        let values = formulas
            .iter()
            .map(|formula| {
                let value = formula
                    .subs([
                        (&p0, exact(&law[0])),
                        (&p1, exact(&law[1])),
                        (&p2, exact(&law[2])),
                    ])
                    .unwrap();
                assert_satisfied_guards(&value);
                rational_value(&value)
            })
            .collect::<Vec<_>>();
        assert_eq!(values, [r(-6, 5), r(4, 5), r(0, 1)]);
        at_law = values;
    }
    assert!((&at_law[0] * &law[0] + &at_law[1] * &law[1] + &at_law[2] * &law[2]).is_zero());

    let h = [r(1, 10), r(-1, 5), r(1, 10)];
    let represented: BigRational = at_law
        .iter()
        .zip(&h)
        .map(|(value, mass_shift)| value * mass_shift)
        .sum();
    let quotient_rate = (&h[1] * &law[0] - &h[0] * &law[1]) / (&law[0] + &law[1]).pow(2);
    assert_eq!(represented, quotient_rate);
    assert_eq!(represented, r(-7, 25));
}

#[test]
fn contamination_coordinate_does_not_capture_symbols_in_values_or_conditions() {
    let p0 = Expr::symbol("p0");
    let p1 = Expr::symbol("p1");
    let passive = Expr::symbol("__symrs_eif_epsilon_0");
    let guard_symbol = Expr::symbol("__symrs_eif_epsilon_1");
    let functional = Expr::mul([passive.clone(), p0.clone()])
        .with_domain_condition(DomainCondition::NonZero(guard_symbol.clone()));
    let results = finite_support_eif(&functional, &[Symbol::new("p0"), Symbol::new("p1")]).unwrap();
    for (result, coefficient) in results.iter().zip([r(3, 4), r(-1, 4)]) {
        let value = result
            .subs([(&p0, exact(&r(1, 4))), (&p1, exact(&r(3, 4)))])
            .unwrap();
        let expected = Expr::mul([exact(&coefficient), passive.clone()])
            .with_domain_condition(DomainCondition::NonZero(guard_symbol.clone()));
        assert_eq!(value, expected);
    }
}

#[test]
fn invalid_or_unsupported_general_functionals_report_cause() {
    let p = Symbol::new("p");
    let value = Expr::symbol("p");
    assert_eq!(finite_support_eif(&value, &[]), Err(EifError::EmptySupport));
    assert_eq!(
        finite_support_eif(&value, &[p.clone(), p.clone()]),
        Err(EifError::DuplicateMassSymbol(p.clone()))
    );
    let unsupported = Expr::apply("unknown_smooth_head", [value]);
    assert!(matches!(
        finite_support_eif(&unsupported, &[p]),
        Err(EifError::Differentiation(
            DifferentiationError::UnsupportedFunction { .. }
        ))
    ));
}

#[test]
fn exact_ate_eif_matches_pointwise_aipw_in_original_row_order() {
    let atoms = observational_atoms();
    let law = AteLaw::new(atoms.clone()).unwrap();
    let theta = law.ate();
    assert_eq!(theta, r(5, 2));
    let eta = law.true_nuisances();
    assert_eq!(
        eta[&3],
        AipwNuisance {
            propensity: r(1, 3),
            control_mean: r(2, 1),
            treated_mean: r(2, 1)
        }
    );
    assert_eq!(
        eta[&9],
        AipwNuisance {
            propensity: r(1, 2),
            control_mean: r(1, 1),
            treated_mean: r(6, 1)
        }
    );
    let values = law.efficient_influence().unwrap();
    assert_eq!(values.len(), atoms.len());
    let expected = [13, 1, 1, -3, -11, 9, -11, 1].map(|n| r(n, 2));
    let mut mean = BigRational::zero();
    for ((atom, eif), expected) in atoms.iter().zip(values).zip(expected) {
        assert_satisfied_guards(&eif);
        let score = aipw_score(atom.treated, &atom.outcome, &eta[&atom.stratum], &theta).unwrap();
        assert_eq!(score, exact(&expected));
        assert_eq!(rational_value(&eif), expected);
        mean += &atom.mass * expected;
    }
    assert!(mean.is_zero());
}

#[test]
fn aipw_population_derivative_vanishes_for_symbolic_and_exact_directions() {
    let atoms = observational_atoms();
    let law = AteLaw::new(atoms.clone()).unwrap();
    let directions = BTreeMap::from([
        (
            3,
            AipwNuisance {
                propensity: Expr::symbol("__symrs_eif_epsilon_0"),
                control_mean: Expr::add([Expr::symbol("u"), Expr::integer(2)]),
                treated_mean: Expr::apply(
                    "opaque_direction",
                    [Expr::symbol("__symrs_aipw_epsilon")],
                ),
            },
        ),
        (
            9,
            AipwNuisance {
                propensity: Expr::symbol("s"),
                control_mean: Expr::symbol("h0"),
                treated_mean: Expr::symbol("h1"),
            },
        ),
    ]);
    let symbolic = law.aipw_nuisance_derivative(&directions).unwrap();
    assert!(symbolic.is_zero(), "{symbolic:?}");
    assert_satisfied_guards(&symbolic);

    let directions = BTreeMap::from([(3, [-1, -2, 3]), (9, [1, 1, -1])]);
    let exact_directions = directions
        .iter()
        .map(|(&stratum, &[p, m0, m1])| {
            (
                stratum,
                AipwNuisance {
                    propensity: Expr::integer(p),
                    control_mean: Expr::integer(m0),
                    treated_mean: Expr::integer(m1),
                },
            )
        })
        .collect();
    let derivative = law.aipw_nuisance_derivative(&exact_directions).unwrap();
    assert!(derivative.is_zero());
    assert_satisfied_guards(&derivative);

    let truth = law.true_nuisances();
    let theta = law.ate();
    let shifted_mean: BigRational = atoms
        .iter()
        .map(|atom| {
            let [p, m0, m1] = directions[&atom.stratum];
            let base = &truth[&atom.stratum];
            let shifted = AipwNuisance {
                propensity: &base.propensity + r(p, 12),
                control_mean: &base.control_mean + r(m0, 12),
                treated_mean: &base.treated_mean + r(m1, 12),
            };
            &atom.mass
                * rational_value(
                    &aipw_score(atom.treated, &atom.outcome, &shifted, &theta).unwrap(),
                )
        })
        .sum();
    assert_eq!(shifted_mean, r(-227, 7560));
}

#[test]
fn positivity_normalization_and_direction_support_are_validated() {
    assert_eq!(AteLaw::new(Vec::new()), Err(EifError::EmptySupport));
    let mut atoms = observational_atoms();
    atoms[0].mass = r(0, 1);
    assert_eq!(AteLaw::new(atoms), Err(EifError::NonpositiveMass(0)));
    let mut atoms = observational_atoms();
    atoms[0].mass = r(1, 13);
    assert_eq!(AteLaw::new(atoms), Err(EifError::UnnormalizedMass));
    let mut atoms = observational_atoms();
    atoms
        .iter_mut()
        .filter(|atom| atom.stratum == 3)
        .for_each(|atom| atom.treated = true);
    assert_eq!(AteLaw::new(atoms), Err(EifError::NoOverlap(3)));

    let law = AteLaw::new(observational_atoms()).unwrap();
    let direction = AipwNuisance {
        propensity: Expr::integer(1),
        control_mean: Expr::integer(-1),
        treated_mean: Expr::integer(2),
    };
    assert!(
        law.aipw_nuisance_derivative(&BTreeMap::from([(3, direction.clone())]))
            .unwrap()
            .is_zero()
    );
    assert!(
        law.aipw_nuisance_derivative(&BTreeMap::new())
            .unwrap()
            .is_zero()
    );
    assert_eq!(
        law.aipw_nuisance_derivative(&BTreeMap::from([(0, direction)])),
        Err(EifError::UnknownStratum(0))
    );
    for propensity in [r(-1, 2), r(0, 1), r(1, 1), r(3, 2)] {
        let nuisance = AipwNuisance {
            propensity,
            control_mean: r(0, 1),
            treated_mean: r(0, 1),
        };
        assert_eq!(
            aipw_score(true, &r(1, 1), &nuisance, &r(0, 1)),
            Err(EifError::InvalidPropensity)
        );
    }
}

#[test]
fn raw_rational_inputs_are_reduced_or_rejected() {
    let mut atoms = observational_atoms();
    atoms[0].mass = BigRational::new_raw((-2).into(), (-24).into());
    atoms[0].outcome = BigRational::new_raw(2.into(), (-2).into());
    let law = AteLaw::new(atoms.clone()).unwrap();
    assert_eq!(law.ate(), r(5, 2));
    atoms[0].outcome = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        AteLaw::new(atoms),
        Err(EifError::Expression(ExprError::ZeroDenominator))
    );
    let eta = AipwNuisance {
        propensity: r(1, 2),
        control_mean: r(1, 1),
        treated_mean: r(6, 1),
    };
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        aipw_score(false, &invalid, &eta, &r(5, 2)),
        Err(EifError::Expression(ExprError::ZeroDenominator))
    );
}

#[test]
fn orthogonality_keeps_direction_definedness() {
    let law = AteLaw::new(observational_atoms()).unwrap();
    let d = Expr::symbol("d");
    let direction = AipwNuisance {
        propensity: Expr::pow(d.clone(), -1).unwrap(),
        control_mean: Expr::integer(0),
        treated_mean: Expr::integer(0),
    };
    let derivative = law
        .aipw_nuisance_derivative(&BTreeMap::from([(9, direction)]))
        .unwrap();
    assert!(derivative.is_zero());
    assert!(
        derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(d))
    );
}

fn observational_atoms() -> Vec<AteAtom> {
    [
        (9, false, -1, 1),
        (3, false, 0, 2),
        (9, false, 2, 2),
        (9, true, 4, 1),
        (3, false, 4, 2),
        (9, true, 7, 2),
        (3, true, 1, 1),
        (3, true, 3, 1),
    ]
    .into_iter()
    .map(|(stratum, treated, y, mass)| AteAtom {
        stratum,
        treated,
        outcome: r(y, 1),
        mass: r(mass, 12),
    })
    .collect()
}

fn assert_satisfied_guards(expr: &Expr) {
    let assumptions = Assumptions::new();
    for condition in expr.domain_conditions() {
        assert_eq!(
            assumptions.decide_domain_condition(condition),
            PredicateDecision::True,
            "{condition:?}"
        );
    }
}

fn r(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
