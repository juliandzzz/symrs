use symrs_core::ExprView;

use super::*;

#[test]
fn pfaffian_sign_distinguishes_gapped_phases_but_does_not_hide_gap_closings() {
    let topological = KitaevChain::new(q(2), q(1), q(1)).unwrap();
    assert_eq!(topological.bulk_pfaffians(), [q(-5), q(3)]);
    assert_eq!(topological.bulk_phase(), KitaevPhase::Topological);
    let trivial = KitaevChain::new(q(-2), q(1), q(-5)).unwrap();
    assert_eq!(trivial.bulk_pfaffians(), [q(9), q(1)]);
    assert_eq!(trivial.bulk_phase(), KitaevPhase::Trivial);
    assert!(matches!(
        trivial.edge_modes(3),
        Err(KitaevError::NoTopologicalEdgeModes {
            phase: KitaevPhase::Trivial
        }),
    ));

    for mu in [-4, 4] {
        let transition = KitaevChain::new(q(2), q(1), q(mu)).unwrap();
        assert!(transition.bulk_pfaffians().iter().any(Zero::is_zero));
        assert_eq!(transition.bulk_phase(), KitaevPhase::Gapless);
    }
    let bare_metal = KitaevChain::new(q(2), q(0), q(1)).unwrap();
    assert_eq!(bare_metal.bulk_pfaffians(), [q(-5), q(3)]);
    assert_eq!(bare_metal.bulk_phase(), KitaevPhase::Gapless);
    assert!(matches!(
        bare_metal.edge_modes(3),
        Err(KitaevError::NoTopologicalEdgeModes {
            phase: KitaevPhase::Gapless
        }),
    ));
}

#[test]
fn edge_residual_distinguishes_sweet_spot_finite_hybridization_and_parity_zero() {
    let sweet_spot = KitaevChain::new(q(1), q(1), q(0)).unwrap();
    let modes = sweet_spot.edge_modes(4).unwrap();
    assert_eq!(
        modes.vectors(),
        (
            vec![[q(1), q(0)], [q(0), q(0)], [q(0), q(0)], [q(0), q(0)]],
            vec![[q(0), q(0)], [q(0), q(0)], [q(0), q(0)], [q(0), q(1)]],
        ),
    );
    assert!(modes.residual_squared().is_zero());
    assert!(matches!(
        sweet_spot.edge_modes(0),
        Err(KitaevError::EmptyChain)
    ));

    let finite = KitaevChain::new(q(1), q(1), q(1)).unwrap();
    assert_eq!(finite.edge_modes(1).unwrap().residual_squared(), q(1));
    assert_eq!(
        finite.edge_modes(3).unwrap().residual_squared(),
        BigRational::new(1.into(), 21.into()),
    );
    assert_eq!(
        finite.edge_modes(4).unwrap().residual_squared(),
        BigRational::new(1.into(), 85.into()),
    );

    let parity = KitaevChain::new(q(2), q(1), q(0)).unwrap();
    assert!(parity.edge_modes(3).unwrap().residual_squared().is_zero());
    assert!(
        parity
            .edge_modes(4)
            .unwrap()
            .residual_squared()
            .is_positive()
    );
}

#[test]
fn edge_residual_matches_direct_open_chain_action_in_both_majorana_sectors() {
    let mu = BigRational::new(1.into(), 3.into());
    for t in [q(-1), q(1)] {
        for delta_sign in [-1, 1] {
            let delta = BigRational::new((3 * delta_sign).into(), 4.into());
            let chain = KitaevChain::new(t.clone(), delta.clone(), mu.clone()).unwrap();
            for sites in 1..=8 {
                let modes = chain.edge_modes(sites).unwrap();
                let (left, right) = modes.vectors();
                let left_has_a = t.is_positive() == delta.is_positive();
                assert_eq!(left[0][usize::from(!left_has_a)], q(1));
                assert_eq!(right[sites - 1][usize::from(left_has_a)], q(1));
                for vector in [left, right] {
                    assert_eq!(
                        apply_open_chain_residual(&vector, &t, &delta, &mu),
                        modes.residual_squared(),
                    );
                }
            }
        }
    }
}

#[test]
fn honeycomb_phase_evaluation_retains_relative_phase_and_exact_band_touching() {
    let model = KitaevHoneycomb::new(q(2), q(-1), q(3)).unwrap();
    let x = GaussianRational::new(
        BigRational::new(3.into(), 5.into()),
        BigRational::new(4.into(), 5.into()),
    )
    .unwrap();
    let y = -GaussianRational::imaginary_unit();
    assert_eq!(
        model.flux_free_energy_squared_at_phases(&x, &y).unwrap(),
        BigRational::new(488.into(), 5.into()),
    );
    assert!(matches!(
        model.flux_free_energy_squared_at_phases(&x, &GaussianRational::from_integer(2)),
        Err(KitaevError::InvalidBondPhase { bond: 'y' }),
    ));

    let merging = KitaevHoneycomb::new(q(1), q(1), q(2)).unwrap();
    let minus_one = GaussianRational::from_integer(-1);
    assert!(
        merging
            .flux_free_energy_squared_at_phases(&minus_one, &minus_one)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn honeycomb_symbolic_bands_hold_for_arbitrary_angles_and_reduce_for_dimers() {
    let x = Expr::symbol("qx");
    let y = Expr::symbol("qy");
    let model = KitaevHoneycomb::new(q(2), q(-1), q(3)).unwrap();
    let [negative, positive] = model.flux_free_spectrum(&x, &y).unwrap();
    assert_eq!(negative, Expr::mul([Expr::integer(-1), positive.clone()]));
    let ExprView::RationalPow { base, exponent } = positive.view() else {
        panic!("expected a square-root branch");
    };
    assert_eq!(*exponent, BigRational::new(1.into(), 2.into()));
    let x_minus_y = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), y.clone()])]);
    assert_eq!(
        *base,
        Expr::add([
            Expr::integer(56),
            Expr::mul([Expr::integer(48), cos(&x)]),
            Expr::mul([Expr::integer(-24), cos(&y)]),
            Expr::mul([Expr::integer(-16), cos(x_minus_y)]),
        ]),
    );

    let dimers = KitaevHoneycomb::new(q(0), q(0), q(-2)).unwrap();
    assert_eq!(
        dimers.flux_free_spectrum(&x, &y).unwrap(),
        [Expr::integer(-4), Expr::integer(4)],
    );
}

#[test]
fn raw_rational_inputs_are_canonicalized_or_rejected() {
    let raw = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        KitaevChain::new(q(1), raw.clone(), q(0)),
        Err(KitaevError::InvalidRational {
            parameter: "pairing"
        }),
    ));
    assert!(matches!(
        KitaevHoneycomb::new(q(1), q(1), raw),
        Err(KitaevError::InvalidRational { parameter: "J_z" }),
    ));
    let unreduced = BigRational::new_raw((-4).into(), (-2).into());
    let chain = KitaevChain::new(unreduced, q(1), q(1)).unwrap();
    assert_eq!(chain.bulk_pfaffians(), [q(-5), q(3)]);
}

fn apply_open_chain_residual(
    v: &[[BigRational; 2]],
    t: &BigRational,
    delta: &BigRational,
    mu: &BigRational,
) -> BigRational {
    let mut av = vec![[q(0), q(0)]; v.len()];
    let forward_a_to_b = delta - t;
    let forward_b_to_a = delta + t;
    for (j, [a, b]) in v.iter().enumerate() {
        av[j][0] -= mu * b;
        av[j][1] += mu * a;
        if let Some([next_a, next_b]) = v.get(j + 1) {
            av[j][0] += &forward_a_to_b * next_b;
            av[j + 1][1] -= &forward_a_to_b * a;
            av[j][1] += &forward_b_to_a * next_a;
            av[j + 1][0] -= &forward_b_to_a * b;
        }
    }
    let norm = |entries: &[[BigRational; 2]]| -> BigRational {
        entries.iter().flatten().map(|x| x * x).sum()
    };
    norm(&av) / norm(v)
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
