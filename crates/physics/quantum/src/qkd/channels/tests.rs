use super::*;

#[test]
fn bell_ket_has_maximally_mixed_marginals_and_unit_purity() {
    let root = sqrt(fraction(1, 2)).unwrap();
    let bell = PureState::new(&[
        (root.clone(), Expr::integer(0)),
        real(0),
        real(0),
        (root, Expr::integer(0)),
    ])
    .unwrap();
    let state = DensityMatrix::from_pure(&bell).unwrap();
    assert_expr_rational(&state.purity().unwrap(), 1, 1);
    assert_expr_rational(&state.fidelity_pure(&bell).unwrap(), 1, 1);
    for traced in [0, 1] {
        let marginal = state.partial_trace(&[2, 2], &[traced]).unwrap();
        assert_eq!(marginal.dimension(), 2);
        assert_diagonal(&marginal, &[(1, 2), (1, 2)]);
        assert_expr_rational(&marginal.purity().unwrap(), 1, 2);
    }
    assert_diagonal(&state.partial_trace(&[2, 2], &[1, 0]).unwrap(), &[(1, 1)]);
}

#[test]
fn density_projector_accepts_a_symbolic_ry_statevector() {
    use crate::qinfo::circuit::{Circuit, Gate};

    let angle = Expr::symbol("theta");
    let mut circuit = Circuit::new(1).unwrap();
    circuit.push(Gate::Ry(0, angle.clone())).unwrap();
    let vector = circuit.statevector().unwrap();
    let amplitudes = vector
        .into_iter()
        .map(|value| (value, Expr::integer(0)))
        .collect::<Vec<_>>();
    let pure = PureState::new(&amplitudes).unwrap();
    let density = DensityMatrix::from_pure(&pure).unwrap();
    let cosine = Expr::apply("cos", [Expr::mul([fraction(1, 2), angle])]);
    assert_eq!(
        density.entry(0, 0).unwrap(),
        (Expr::pow(cosine, 2).unwrap(), Expr::integer(0)),
    );
    assert!(matches!(
        PureState::new(&[amplitudes[0].clone()]),
        Err(ChannelError::NormalizationUndecidable),
    ));
}

#[test]
fn conjugation_is_used_in_projectors_fidelity_and_kraus_application() {
    let root = sqrt(fraction(1, 2)).unwrap();
    let plus_i = PureState::new(&[
        (root.clone(), Expr::integer(0)),
        (Expr::integer(0), root.clone()),
    ])
    .unwrap();
    let minus_i = PureState::new(&[
        (root.clone(), Expr::integer(0)),
        (Expr::integer(0), scale(&root, -1, 1).unwrap()),
    ])
    .unwrap();
    let plus_i_density = DensityMatrix::from_pure(&plus_i).unwrap();
    assert_entry(&plus_i_density, 0, 1, (0, 1), (-1, 2));
    assert_entry(&plus_i_density, 1, 0, (0, 1), (1, 2));
    assert_expr_rational(&plus_i_density.fidelity_pure(&minus_i).unwrap(), 0, 1);
    let s = KrausMap::new(vec![(
        matrix(&[&[1, 0], &[0, 0]]),
        matrix(&[&[0, 0], &[0, 1]]),
    )])
    .unwrap();
    assert_eq!(s.trace_preservation(), TracePreservation::Preserving);
    let transformed = s.apply(&plus_i_density).unwrap();
    assert_entry(&transformed, 0, 1, (-1, 2), (0, 1));
    assert_expr_rational(&transformed.purity().unwrap(), 1, 1);
}

#[test]
fn partial_trace_preserves_left_to_right_retained_basis_order() {
    // |1, 2, 0⟩ in dimensions 2 × 3 × 2 maps to |1, 0⟩ after discarding axis 1.
    let mut amplitudes = vec![real(0); 12];
    amplitudes[10] = real(1);
    let state = DensityMatrix::from_pure(&PureState::new(&amplitudes).unwrap()).unwrap();
    assert_diagonal(
        &state.partial_trace(&[2, 3, 2], &[1]).unwrap(),
        &[(0, 1), (0, 1), (1, 1), (0, 1)],
    );
    assert_entry(
        &state.partial_trace(&[2, 3, 2], &[]).unwrap(),
        10,
        10,
        (1, 1),
        (0, 1),
    );
    assert!(matches!(
        state.partial_trace(&[2, 2], &[0]),
        Err(ChannelError::TensorDimensions)
    ));
    assert!(matches!(
        state.partial_trace(&[2, 3, 2], &[1, 1]),
        Err(ChannelError::TracedSubsystem(1))
    ));
    assert!(matches!(
        state.partial_trace(&[2, 3, 2], &[3]),
        Err(ChannelError::TracedSubsystem(3))
    ));
}

#[test]
fn normalized_gram_factor_builds_a_mixed_state_without_a_psd_assumption() {
    let root = sqrt(fraction(1, 2)).unwrap();
    let factor = SymbolicExprMatrix::from_rows(vec![
        vec![root.clone(), Expr::integer(0), Expr::integer(0)],
        vec![Expr::integer(0), root, Expr::integer(0)],
    ])
    .unwrap();
    let state =
        DensityMatrix::from_factor(factor, SymbolicExprMatrix::zeros(2, 3).unwrap()).unwrap();
    assert_diagonal(&state, &[(1, 2), (1, 2)]);
    assert_expr_rational(&state.fidelity_pure(&basis_zero()).unwrap(), 1, 2);
    assert!(matches!(
        DensityMatrix::from_factor(matrix(&[&[1, 1]]), matrix(&[&[0, 0]])),
        Err(ChannelError::NotNormalized)
    ));
    assert!(matches!(
        DensityMatrix::from_factor(matrix(&[&[1, 1]]), matrix(&[&[0]])),
        Err(ChannelError::Shape { .. })
    ));
}

#[test]
fn kraus_certification_distinguishes_false_unknown_and_true() {
    let state = DensityMatrix::from_pure(&basis_zero()).unwrap();
    let unknown = SymbolicExprMatrix::from_rows(vec![
        vec![Expr::symbol("x"), Expr::integer(0)],
        vec![Expr::integer(0), Expr::integer(1)],
    ])
    .unwrap();
    let symbolic =
        KrausMap::new(vec![(unknown, SymbolicExprMatrix::zeros(2, 2).unwrap())]).unwrap();
    assert_eq!(
        symbolic.trace_preservation(),
        TracePreservation::Undecidable
    );
    assert!(matches!(
        symbolic.apply(&state),
        Err(ChannelError::TracePreservationUndecidable)
    ));
    let lossy = KrausMap::new(vec![(
        matrix(&[&[1, 0], &[0, 0]]),
        matrix(&[&[0, 0], &[0, 0]]),
    )])
    .unwrap();
    assert_eq!(lossy.trace_preservation(), TracePreservation::NotPreserving);
    assert!(matches!(
        lossy.apply(&state),
        Err(ChannelError::NotTracePreserving)
    ));
    let scalar_trace = KrausMap::new(vec![
        (matrix(&[&[1, 0]]), matrix(&[&[0, 0]])),
        (matrix(&[&[0, 1]]), matrix(&[&[0, 0]])),
    ])
    .unwrap();
    assert_eq!(
        scalar_trace.trace_preservation(),
        TracePreservation::Preserving
    );
    assert_diagonal(&scalar_trace.apply(&state).unwrap(), &[(1, 1)]);
    assert!(matches!(
        scalar_trace.apply(&scalar_trace.apply(&state).unwrap()),
        Err(ChannelError::StateDimension { .. })
    ));
}

#[test]
fn builtin_kraus_maps_are_certified_at_endpoints_and_symbolically() {
    let parameter = Expr::symbol("p");
    let compound = Expr::add([Expr::symbol("q"), parameter.clone()]);
    for probability in [
        Expr::integer(0),
        fraction(1, 3),
        Expr::integer(1),
        parameter.clone(),
        compound,
    ] {
        let guarded = probability.as_rational().is_none();
        let p = Probability::new(probability.clone()).unwrap();
        for constructor in [
            KrausMap::depolarizing,
            KrausMap::dephasing,
            KrausMap::amplitude_damping,
            KrausMap::bit_flip,
            KrausMap::phase_flip,
        ] {
            let map = constructor(&p).unwrap();
            assert_eq!(
                map.trace_preservation(),
                TracePreservation::Preserving,
                "probability {probability:?}; map {map:?}"
            );
            if guarded {
                assert!(
                    map.domain_conditions()
                        .contains(&DomainCondition::predicate(
                            REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                            [probability.clone()]
                        ))
                );
            } else {
                assert!(map.domain_conditions().is_empty());
            }
        }
    }
}

#[test]
fn channel_conventions_give_exact_expected_populations_and_coherences() {
    let third = Probability::new(fraction(1, 3)).unwrap();
    let one = Probability::new(Expr::integer(1)).unwrap();
    let zero = DensityMatrix::from_pure(&basis_zero()).unwrap();
    let excited = DensityMatrix::from_pure(&PureState::new(&[real(0), real(1)]).unwrap()).unwrap();
    assert_diagonal(
        &KrausMap::depolarizing(&third)
            .unwrap()
            .apply(&zero)
            .unwrap(),
        &[(5, 6), (1, 6)],
    );
    assert_diagonal(
        &zero
            .apply_channel(&KrausMap::bit_flip(&third).unwrap())
            .unwrap(),
        &[(2, 3), (1, 3)],
    );
    assert_diagonal(
        &KrausMap::amplitude_damping(&third)
            .unwrap()
            .apply(&excited)
            .unwrap(),
        &[(1, 3), (2, 3)],
    );
    assert_diagonal(
        &KrausMap::amplitude_damping(&one)
            .unwrap()
            .apply(&excited)
            .unwrap(),
        &[(1, 1), (0, 1)],
    );
    let root = sqrt(fraction(1, 2)).unwrap();
    let plus = DensityMatrix::from_pure(
        &PureState::new(&[(root.clone(), Expr::integer(0)), (root, Expr::integer(0))]).unwrap(),
    )
    .unwrap();
    assert_diagonal(
        &KrausMap::dephasing(&one).unwrap().apply(&plus).unwrap(),
        &[(1, 2), (1, 2)],
    );
    assert_entry(
        &KrausMap::phase_flip(&third).unwrap().apply(&plus).unwrap(),
        0,
        1,
        (1, 6),
        (0, 1),
    );
    let p = Probability::new(Expr::symbol("p")).unwrap();
    let damped = KrausMap::amplitude_damping(&p)
        .unwrap()
        .apply(&plus)
        .unwrap();
    let (coherence, _) = damped.entry(0, 1).unwrap();
    let expected = scale(&sqrt(p.complement().unwrap()).unwrap(), 1, 2).unwrap();
    assert!(
        Expr::add([coherence.clone(), scale(&expected, -1, 1).unwrap()])
            .as_rational()
            .is_some_and(Zero::is_zero)
    );
    assert!(
        coherence
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [Expr::symbol("p")]
            ))
    );
}

#[test]
fn werner_convention_uses_the_singlet_weight() {
    let mixed = DensityMatrix::werner(&Probability::new(Expr::integer(0)).unwrap()).unwrap();
    assert_diagonal(&mixed, &[(1, 4); 4]);
    let state = DensityMatrix::werner(&Probability::new(fraction(1, 3)).unwrap()).unwrap();
    assert_entry(&state, 0, 0, (1, 6), (0, 1));
    assert_entry(&state, 1, 1, (1, 3), (0, 1));
    assert_entry(&state, 1, 2, (-1, 6), (0, 1));
    assert_expr_rational(&state.purity().unwrap(), 1, 3);
    assert_diagonal(
        &state.partial_trace(&[2, 2], &[0]).unwrap(),
        &[(1, 2), (1, 2)],
    );
    let root = sqrt(fraction(1, 2)).unwrap();
    let singlet = PureState::new(&[
        (Expr::integer(0), Expr::integer(0)),
        (root.clone(), Expr::integer(0)),
        (scale(&root, -1, 1).unwrap(), Expr::integer(0)),
        real(0),
    ])
    .unwrap();
    assert_expr_rational(&state.fidelity_pure(&singlet).unwrap(), 1, 2);
}

#[test]
fn guarded_zeros_keep_the_joint_domain_through_states_and_kraus_maps() {
    let ket_guard = DomainCondition::NonZero(Expr::symbol("ket_guard"));
    let map_guard = DomainCondition::NonZero(Expr::symbol("map_guard"));
    let guarded_zero = Expr::integer(0).with_domain_condition(ket_guard.clone());
    let ket = PureState::new(&[(Expr::integer(1), guarded_zero)]).unwrap();
    let state = DensityMatrix::from_pure(&ket).unwrap();
    let map = KrausMap::new(vec![(
        matrix(&[&[1]]),
        SymbolicExprMatrix::from_rows(vec![vec![
            Expr::integer(0).with_domain_condition(map_guard.clone()),
        ]])
        .unwrap(),
    )])
    .unwrap();
    assert!(map.domain_conditions().contains(&map_guard));
    let state = map
        .apply(&state)
        .unwrap()
        .partial_trace(&[1], &[0])
        .unwrap();
    let purity = state.purity().unwrap();
    assert_expr_rational(&purity, 1, 1);
    assert!(purity.domain_conditions().contains(&ket_guard));
    assert!(purity.domain_conditions().contains(&map_guard));
}

#[test]
fn invalid_inputs_and_computation_limits_are_typed() {
    let root_two = sqrt(Expr::integer(2)).unwrap();
    let hidden_four = Expr::mul([Expr::integer(2), root_two.clone(), root_two]);
    assert!(matches!(
        Probability::new(hidden_four),
        Err(ChannelError::ProbabilityOutOfRange)
    ));
    for value in [fraction(-1, 2), fraction(3, 2)] {
        assert!(matches!(
            Probability::new(value),
            Err(ChannelError::ProbabilityOutOfRange)
        ));
    }
    assert!(matches!(
        Probability::new(Expr::apply("unknown", [])),
        Err(ChannelError::UnsupportedScalar)
    ));
    assert!(matches!(
        Probability::new(Expr::symbol("x".repeat(MAX_NAME_BYTES + 1))),
        Err(ChannelError::Limit {
            resource: "symbol name bytes",
            ..
        })
    ));
    assert!(matches!(
        PureState::new(&[real(1), real(1)]),
        Err(ChannelError::NotNormalized)
    ));
    assert!(matches!(
        PureState::new(&[(Expr::symbol("x"), Expr::integer(0))]),
        Err(ChannelError::NormalizationUndecidable)
    ));
    assert!(matches!(
        PureState::new(&vec![real(0); MAX_DIMENSION + 1]),
        Err(ChannelError::Dimension(_))
    ));
    assert!(matches!(
        KrausMap::new(vec![]),
        Err(ChannelError::EmptyKrausMap)
    ));
    assert!(matches!(
        KrausMap::new(vec![
            (matrix(&[&[1]]), matrix(&[&[0]]));
            MAX_KRAUS_OPERATORS + 1
        ]),
        Err(ChannelError::Limit {
            resource: "Kraus operator count",
            ..
        })
    ));
}

fn real(value: i64) -> (Expr, Expr) {
    (Expr::integer(value), Expr::integer(0))
}

fn fraction(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn basis_zero() -> PureState {
    PureState::new(&[real(1), real(0)]).unwrap()
}

fn matrix(values: &[&[i64]]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        values
            .iter()
            .map(|row| row.iter().map(|&v| Expr::integer(v)).collect())
            .collect(),
    )
    .unwrap()
}

fn assert_diagonal(state: &DensityMatrix, diagonal: &[(i64, i64)]) {
    assert_eq!(state.dimension(), diagonal.len());
    for (r, c) in coordinates(diagonal.len(), diagonal.len()) {
        assert_entry(
            state,
            r,
            c,
            if r == c { diagonal[r] } else { (0, 1) },
            (0, 1),
        );
    }
}

fn assert_entry(
    state: &DensityMatrix,
    row: usize,
    column: usize,
    real: (i64, i64),
    imag: (i64, i64),
) {
    let (r, i) = state.entry(row, column).unwrap();
    assert_expr_rational(&r, real.0, real.1);
    assert_expr_rational(&i, imag.0, imag.1);
}

fn assert_expr_rational(expr: &Expr, numerator: i64, denominator: i64) {
    assert_eq!(
        expr.as_rational(),
        fraction(numerator, denominator).as_rational(),
        "actual {expr:?}"
    );
}
