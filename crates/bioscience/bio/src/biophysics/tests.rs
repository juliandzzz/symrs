use std::cmp::Ordering;

use num_bigint::BigUint;
use num_rational::BigRational;
use symrs::math::{
    EquivalenceOutcome, PiecewiseEvaluation, RealAlgebraicError, RealAlgebraicLimits,
    RealAlgebraicResource, TrigIdentityGoal, decide_equivalence, trig_identity,
};
use symrs::{
    Assumptions, Expr, ExprView, Predicate, RealAlgebraic, Symbol, UniPolynomial, differentiate,
    exp, pi, real_roots, simplify_elementary, substitute, taylor_series,
};
use symrs_control::hopf::{HopfCriticality, HopfError};

use super::cable::{CableBoundary, PassiveCable};
use super::helix::{PolandScheragaEnds, poland_scheraga, zimm_bragg};
use super::neural::{
    Conductance, FastState, Membrane, MorrisLecar, ReducedHodgkinHuxley, WilsonCowanPopulation,
    fitzhugh_nagumo, wilson_cowan,
};
use super::polymer::response::{WlcSeriesError, thermodynamic_extension_series};
use super::polymer::{
    fjc_extension_fraction, fjc_extension_series, fjc_linear_extension_approximation,
    fjc_mean_square_end_to_end, wlc_gaussian_force_approximation,
    wlc_linear_response_force_approximation, wlc_marko_siggia_force_approximation,
    wlc_mean_square_end_to_end,
};
use super::rna::{
    MatchingAsymptoticError, maximum_noncrossing_matching, noncrossing_matching_asymptotic,
    noncrossing_matching_count, noncrossing_matching_ogf, noncrossing_perfect_matching_count,
};

#[test]
fn helix_partition_moments_agree_with_enumerated_runs() {
    for n in 0..=7 {
        let sum = zimm_bragg(n, &int(2), &int(3));
        let (mut expected_z, mut expected_m) = (0, 0);
        for state in 0..(1u32 << n) {
            let starts = (state & !(state << 1)).count_ones();
            let count = state.count_ones();
            let weight = 2i64.pow(starts) * 3i64.pow(count);
            expected_z += weight;
            expected_m += weight * i64::from(count);
        }
        assert_eq!(sum.partition_sum(), &int(expected_z));
        assert_eq!(sum.weighted_bound_sites(), &int(expected_m));
        assert_eq!(
            sum.helicity().unwrap(),
            (n != 0).then(|| rational(expected_m, n as i64 * expected_z))
        );
    }
    assert!(zimm_bragg(1, &int(1), &int(-1)).helicity().is_err());
}

#[test]
fn helix_first_moment_is_symbolic_log_weight_derivative() {
    let s = Expr::symbol("s");
    let sigma = Expr::symbol("sigma");
    let sum = zimm_bragg(4, &sigma, &s);
    let derivative = differentiate(sum.partition_sum(), s.as_symbol().unwrap()).unwrap();
    same_value(sum.weighted_bound_sites(), &(s * derivative));
}

#[test]
fn poland_scheraga_matches_configuration_weights_for_both_end_conditions() {
    for n in 1..=7usize {
        for ends in [PolandScheragaEnds::Free, PolandScheragaEnds::Bound] {
            let result = poland_scheraga(n, &int(2), ends, |g| rational(1, (g * g) as i64));
            let (mut weight_sum, mut site_sum) = (int(0), int(0));
            for mask in 0..(1 << n) {
                let bound: Vec<_> = (0..n).filter(|i| mask & (1 << i) != 0).collect();
                if ends == PolandScheragaEnds::Bound
                    && (bound.first() != Some(&0) || bound.last() != Some(&(n - 1)))
                {
                    continue;
                }
                let mut weight = int(1 << bound.len());
                for pair in bound.windows(2) {
                    let g = pair[1] - pair[0] - 1;
                    if g > 0 {
                        weight *= rational(1, (g * g) as i64);
                    }
                }
                weight_sum += &weight;
                site_sum += weight * Expr::integer(bound.len());
            }
            assert_eq!(result.partition_sum(), &weight_sum);
            assert_eq!(result.weighted_bound_sites(), &site_sum);
        }
    }
    let pinned = poland_scheraga(0, &int(2), PolandScheragaEnds::Bound, |_| {
        panic!("no loops")
    });
    assert_eq!(pinned.partition_sum(), &int(1));
    assert_eq!(pinned.helicity().unwrap(), None);
}

#[test]
fn matching_recurrence_agrees_with_exhaustive_arc_subsets() {
    for n in 0..=6 {
        for minimum in 0..=3 {
            let arcs: Vec<_> = (0..n)
                .flat_map(|i| ((i + minimum + 1)..n).map(move |j| (i, j)))
                .collect();
            let count = (0..(1 << arcs.len()))
                .filter(|mask| {
                    let edges: Vec<_> = arcs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &edge)| (mask & (1 << i) != 0).then_some(edge))
                        .collect();
                    edges.iter().enumerate().all(|(i, &(a, b))| {
                        edges[i + 1..]
                            .iter()
                            .all(|&(c, d)| a < c && b != c && b != d && !(c < b && b < d))
                    })
                })
                .count();
            assert_eq!(noncrossing_matching_count(n, minimum), BigUint::from(count));
        }
    }
    assert!(noncrossing_matching_count(100, 0) > BigUint::from(u128::MAX));
}

#[test]
fn matching_ogf_derivatives_equal_factorial_times_counts() {
    let z = Symbol::new("z");
    for minimum in 0..=2 {
        let mut derivative = noncrossing_matching_ogf(minimum, &z).unwrap();
        let mut factorial = BigUint::from(1u8);
        for order in 0..=4usize {
            assert_eq!(
                at(&derivative, &z, int(0)).without_conditions(),
                Expr::integer(&factorial * noncrossing_matching_count(order, minimum))
            );
            if order < 4 {
                derivative = differentiate(&derivative, &z).unwrap();
                factorial *= order + 1;
            }
        }
    }
}

#[test]
fn catalan_perfect_matchings_and_abstract_graph_optimum() {
    let expected = [1u32, 1, 2, 5, 14, 42, 132, 429];
    for (pairs, answer) in expected.into_iter().enumerate() {
        assert_eq!(
            noncrossing_perfect_matching_count(pairs),
            BigUint::from(answer)
        );
    }
    let edges = [(0, 2), (0, 5), (1, 4), (2, 3), (3, 5)];
    let has_edge = |i, j| edges.contains(&(i, j));
    assert_eq!(maximum_noncrossing_matching(6, 0, has_edge), 3);
    assert_eq!(maximum_noncrossing_matching(6, 1, has_edge), 2);
    assert_eq!(maximum_noncrossing_matching(6, 3, has_edge), 1);
    assert_eq!(
        maximum_noncrossing_matching(4, 0, |i, j| [(0, 2), (1, 3)].contains(&(i, j))),
        1
    );
}

#[test]
fn matching_asymptotics_certify_dominance_and_motzkin_amplitude() {
    let z = Symbol::new("z");
    let default = RealAlgebraicLimits::default();
    let motzkin = noncrossing_matching_asymptotic(0, &z, default).unwrap();
    let third = BigRational::new(1.into(), 3.into());
    let expected = RealAlgebraic::from_rational(third.clone()).unwrap();
    assert!(motzkin.singularity().equals(&expected).unwrap());
    let (a, variable) = motzkin.amplitude();
    let ExprView::RationalPow { base, exponent } = a.view() else {
        panic!("expected a positive square root");
    };
    assert_eq!(exponent, rational(1, 2).as_rational().unwrap());
    let amplitude_squared = at(base, variable, Expr::from_normalized_rational(third));
    let formal_pi = Expr::symbol("P");
    let expression = substitute(&amplitude_squared, &[(pi(), formal_pi.clone())].into()).unwrap();
    same_value(&(expression * formal_pi), &rational(27, 4));

    let interior_two = noncrossing_matching_asymptotic(2, &z, default).unwrap();
    let independently_factored =
        UniPolynomial::from_coefficients([-1, 2, 1].map(|n| BigRational::from_integer(n.into())));
    let other_roots = real_roots(&independently_factored.to_polynomial(&z)).unwrap();
    assert_eq!(other_roots.len(), 2);
    let zero = RealAlgebraic::from_rational(BigRational::from_integer(0.into())).unwrap();
    let positive = other_roots
        .iter()
        .find(|r| r.compare(&zero).unwrap() == Ordering::Greater)
        .unwrap();
    assert!(interior_two.singularity().equals(positive).unwrap());
    let limits = RealAlgebraicLimits {
        max_degree: 2,
        ..default
    };
    assert!(matches!(
        noncrossing_matching_asymptotic(3, &z, limits),
        Err(MatchingAsymptoticError::Algebraic(
            RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Degree,
                ..
            }
        ))
    ));
}

#[test]
fn fjc_switches_at_removable_singularity_and_retains_nonzero_branch() {
    let load = Expr::symbol("load");
    let piecewise = fjc_extension_fraction(&load).unwrap();
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::equal(load, int(0)), true)
        .unwrap();
    assert!(
        matches!(piecewise.evaluate(&assumptions), PiecewiseEvaluation::Selected { branch_index: Some(0), value, .. } if value.is_zero())
    );
    let nonzero = fjc_extension_fraction(&int(2)).unwrap();
    assert!(
        matches!(nonzero.evaluate(&Assumptions::new()), PiecewiseEvaluation::Selected { branch_index: None, value, .. } if value == Expr::apply("coth", [int(2)]) - rational(1, 2))
    );
    assert_eq!(
        fjc_linear_extension_approximation(&int(-2)).unwrap(),
        rational(-2, 3)
    );
    assert_eq!(
        fjc_mean_square_end_to_end(3, &rational(5, 2)).unwrap(),
        rational(75, 4)
    );
}

#[test]
fn fjc_weak_force_series_matches_the_langevin_expansion() {
    let rational =
        |numerator: i64, denominator: i64| BigRational::new(numerator.into(), denominator.into());
    let series = fjc_extension_series(7).unwrap();
    assert_eq!(series[0], rational(0, 1));
    assert_eq!(series[1], rational(1, 3));
    assert_eq!(series[2], rational(0, 1));
    assert_eq!(series[3], rational(-1, 45));
    assert_eq!(series[4], rational(0, 1));
    assert_eq!(series[5], rational(2, 945));
    assert_eq!(series[6], rational(0, 1));
    assert_eq!(series[7], rational(-1, 4725));
    assert!(matches!(
        fjc_extension_series(usize::MAX),
        Err(
            symrs::math::CombinatoricsError::SequenceIndexLimitExceeded {
                requested: usize::MAX,
                maximum: symrs::math::combinatorics::sequences::MAX_SEQUENCE_INDEX,
            }
        )
    ));
}

#[test]
fn wlc_end_to_end_law_reconstructs_tangent_correlation() {
    let length = Symbol::new("L");
    let l = Expr::symbol(length.name());
    let size = wlc_mean_square_end_to_end(&l, &int(3)).unwrap();
    let derivative = differentiate(&size, &length).unwrap();
    let second = differentiate(&derivative, &length).unwrap();
    assert!(
        simplify_elementary(&at(&size, &length, int(0)))
            .unwrap()
            .is_zero()
    );
    assert!(
        simplify_elementary(&at(&derivative, &length, int(0)))
            .unwrap()
            .is_zero()
    );
    same_value(&second, &(int(2) * exp(rational(-1, 3) * &l)));
    assert_eq!(
        wlc_marko_siggia_force_approximation(&rational(1, 2)).unwrap(),
        rational(5, 4)
    );
    assert!(wlc_marko_siggia_force_approximation(&int(2)).is_err());
    assert!(wlc_mean_square_end_to_end(&l, &int(-1)).is_err());
}

#[test]
fn wlc_rod_limit_and_gaussian_force_are_separate_from_interpolation() {
    let l = Symbol::new("L");
    let size = wlc_mean_square_end_to_end(&Expr::symbol(l.name()), &int(1)).unwrap();
    let series = taylor_series(&size, &l, 4).unwrap();
    let expected = [int(0), int(0), int(1), rational(-1, 3), rational(1, 12)];
    for (value, coefficient) in expected.iter().zip(series.coefficients()) {
        assert_eq!(value.as_rational().unwrap(), coefficient);
    }
    let fraction = rational(1, 10);
    let force = wlc_linear_response_force_approximation(&int(1), &int(1), &fraction).unwrap();
    // At L=p=1, the exact variance is 2 exp(-1). Keep exp(-1) opaque.
    let formal_exponential = Expr::symbol("E0");
    let force = substitute(&force, &[(exp(int(-1)), formal_exponential.clone())].into()).unwrap();
    same_value(&(force * formal_exponential), &rational(3, 20));
    assert_eq!(
        wlc_gaussian_force_approximation(&fraction).unwrap(),
        rational(3, 20)
    );
    assert!(wlc_linear_response_force_approximation(&int(0), &int(1), &fraction).is_err());
}

#[test]
fn thermodynamic_wlc_series_matches_orthonormal_rotor_schur_complement() {
    let series = thermodynamic_extension_series(9).unwrap();
    let zero = BigRational::from_integer(0.into());
    assert_eq!(series.len(), 10);
    assert!(
        series
            .iter()
            .step_by(2)
            .all(|coefficient| coefficient == &zero)
    );
    assert_eq!(&series[1], rational(2, 3).as_rational().unwrap());
    assert_eq!(&series[3], rational(-44, 135).as_rational().unwrap());
    assert_eq!(
        thermodynamic_extension_series(0).unwrap().as_slice(),
        std::slice::from_ref(&zero),
    );
    assert_eq!(thermodynamic_extension_series(6).unwrap(), &series[..=6]);
    assert!(matches!(
        thermodynamic_extension_series(usize::MAX),
        Err(WlcSeriesError::OrderOverflow)
    ));

    let variable = Symbol::new("h");
    let h = Expr::symbol(variable.name());
    let h_squared = Expr::pow(h.clone(), 2).unwrap();
    let lambda = Expr::add(series.into_iter().enumerate().map(|(k, coefficient)| {
        let integrated = coefficient / num_bigint::BigInt::from(k + 1);
        Expr::from_normalized_rational(integrated) * Expr::pow(h.clone(), k + 1).unwrap()
    }));
    // In the orthonormal basis the squared edge coupling (l,l+1) is
    // (l+1)^2/[(2l+1)(2l+3)]. Eliminating modes of degree >5 affects λ
    // only starting at order 12 (at least six upward and six downward steps).
    let mut denominator = int(15) + &lambda;
    for l in (1..5).rev() {
        let coupling_squared = rational((l + 1) * (l + 1), (2 * l + 1) * (2 * l + 3));
        denominator = int(l * (l + 1) / 2) + &lambda
            - coupling_squared * &h_squared * Expr::pow(denominator, -1).unwrap();
    }
    let secular_residual = lambda * denominator - rational(1, 3) * h_squared;
    let verified = taylor_series(&secular_residual, &variable, 10).unwrap();
    assert!(
        verified
            .coefficients()
            .iter()
            .all(|coefficient| coefficient == &zero)
    );
}

#[test]
fn cable_impulse_solves_passive_heat_equation_off_the_source() {
    let [x, t] = states("x", "t");
    let cable = PassiveCable::new(&int(2), &int(3)).unwrap();
    let kernel = cable
        .whole_line_impulse(&Expr::symbol(x.name()), &Expr::symbol(t.name()))
        .unwrap();
    let dt = differentiate(&kernel, &t).unwrap();
    let dxx = differentiate(&differentiate(&kernel, &x).unwrap(), &x).unwrap();
    let residual = dt - int(2) * dxx + int(3) * kernel;
    let point = at(&at(&residual, &x, int(2)), &t, int(1));
    let ExprView::Add(terms) = point.view() else {
        panic!("expected a residual sum");
    };
    let scale = Expr::pow_rational(int(8) * pi(), BigRational::new(3.into(), 2.into())).unwrap();
    let residual = Expr::add(terms.iter().map(|term| term * &scale));
    same_value(&residual, &int(0));
    assert!(PassiveCable::new(&int(0), &int(1)).is_err());
    assert!(cable.whole_line_impulse(&int(0), &int(-1)).is_err());
}

#[test]
fn finite_cable_kernels_have_the_unit_flux_jump_and_end_conditions() {
    let x = Symbol::new("x");
    let variable = Expr::symbol(x.name());
    let cable = PassiveCable::new(&int(1), &int(0)).unwrap();
    for boundary in [CableBoundary::Clamped, CableBoundary::Sealed] {
        let left = cable
            .interval_resolvent(boundary, &int(2), &variable, &int(1), &int(1))
            .unwrap();
        let right = cable
            .interval_resolvent(boundary, &int(2), &int(1), &variable, &int(1))
            .unwrap();
        let dx_left = differentiate(&left, &x).unwrap();
        let dx_right = differentiate(&right, &x).unwrap();
        same_value(&at(&left, &x, int(1)), &at(&right, &x, int(1)));
        let jump = at(&(dx_right.clone() - &dx_left), &x, int(1));
        let jump = trig_identity(&jump, TrigIdentityGoal::DoubleAngleExpansion)
            .unwrap()
            .expression;
        let jump = substitute(
            &jump,
            &[
                (Expr::apply("cosh", [int(1)]), Expr::symbol("C")),
                (Expr::apply("sinh", [int(1)]), Expr::symbol("S")),
            ]
            .into(),
        )
        .unwrap();
        same_value(&jump, &int(-1));
        let end = match boundary {
            CableBoundary::Clamped => left,
            CableBoundary::Sealed => dx_left,
        };
        let boundary_value = at(&end, &x, int(0));
        same_value(&elementary_at_zero(&boundary_value), &int(0));
    }
    assert!(
        cable
            .interval_resolvent(CableBoundary::Sealed, &int(2), &int(2), &int(1), &int(1))
            .is_err()
    );
    let full = cable.whole_line_resolvent(&int(0), &int(4)).unwrap();
    same_value(&elementary_at_zero(&full), &rational(1, 4));
}

#[test]
fn fhn_fast_layer_and_hopf_match_independent_planar_normalization() {
    let [v, w] = states("v", "w");
    let system = fitzhugh_nagumo(
        [v.clone(), w.clone()],
        &int(0),
        &int(0),
        &rational(1, 2),
        &int(2),
    )
    .unwrap();
    let fast = system.fast_critical_manifold(FastState::First).unwrap();
    assert_eq!(fast.residual(), &system.nullcline_residuals()[0]);
    let ev = |v0| at(fast.normal_eigenvalue(), &v, int(v0));
    assert_eq!([ev(0), ev(1), ev(2)], [int(1), int(0), int(-3)]);
    assert_eq!(
        at(fast.residual(), &v, int(1)),
        rational(2, 3) - Expr::symbol(w.name())
    );

    // u=v, z=w-v gives u′=-z-u³/3, z′=u+u³/3. Angular averaging
    // gives -(1/3)⟨cos^4 θ⟩=-1/8 for q/2, hence -1/2 for q.
    let mode = [[int(1), int(0)], [int(1), int(-1)]];
    let hopf = system
        .hopf_coefficient_at(&[int(0), int(0)], &int(1), &mode)
        .unwrap();
    assert_eq!(hopf.coefficient(), &rational(-1, 2));
    assert_eq!(hopf.criticality(), HopfCriticality::Supercritical);
    assert!(matches!(
        system.hopf_coefficient_at(&[int(0), int(0)], &int(2), &mode),
        Err(HopfError::InvalidMode)
    ));
}

#[test]
fn conductance_models_and_wilson_cowan_match_exact_nullcline_points() {
    let [v, n] = states("v", "n");
    let membrane = Membrane {
        drive: int(2),
        capacitance: int(2),
        leak: channel(1, 0),
    };
    let ml = MorrisLecar {
        membrane: membrane.clone(),
        inward: channel(3, 5),
        outward: channel(4, -2),
        inward_midpoint: int(1),
        inward_width: int(2),
        outward_midpoint: int(1),
        outward_width: int(4),
        recovery_rate: int(3),
    }
    .system([v.clone(), n.clone()])
    .unwrap();
    let midpoint = |f| elementary_at_zero(&at(&at(f, &v, int(1)), &n, rational(1, 2)));
    assert_eq!(midpoint(&ml.nullcline_residuals()[0]), rational(1, 2));
    assert_eq!(midpoint(&ml.nullcline_residuals()[1]), int(0));
    let ml_fast = ml.fast_critical_manifold(FastState::Second).unwrap();
    assert_eq!(midpoint(ml_fast.normal_eigenvalue()), int(-3));

    let hh = ReducedHodgkinHuxley {
        membrane,
        inward: channel(8, 3),
        outward: channel(16, 0),
        inward_activation: rational(1, 2),
        inactivation_offset: int(1),
        inactivation_slope: int(1),
        outward_opening: Expr::symbol(v.name()),
        outward_closing: int(1),
    }
    .system([v.clone(), n.clone()])
    .unwrap();
    assert_eq!(midpoint(&hh.nullcline_residuals()[0]), rational(1, 2));
    assert_eq!(midpoint(&hh.nullcline_residuals()[1]), int(0));
    let population = WilsonCowanPopulation {
        time_constant: int(2),
        refractory: int(1),
        excitatory_gain: int(2),
        inhibitory_gain: int(1),
        drive: rational(1, 3),
        slope: int(5),
        threshold: rational(2, 3),
    };
    let wc = wilson_cowan([v.clone(), n.clone()], &population, &population).unwrap();
    for residual in wc.nullcline_residuals() {
        let point = at(&at(residual, &v, rational(1, 3)), &n, rational(1, 3));
        assert!(simplify_elementary(&point).unwrap().is_zero());
    }
}

fn states(a: &str, b: &str) -> [Symbol; 2] {
    [Symbol::new(a), Symbol::new(b)]
}

fn int(value: i64) -> Expr {
    Expr::integer(value)
}

fn rational(a: i64, b: i64) -> Expr {
    Expr::rational(a, b).unwrap()
}

fn at(expression: &Expr, variable: &Symbol, point: Expr) -> Expr {
    substitute(expression, &[(Expr::symbol(variable.name()), point)].into()).unwrap()
}

fn same_value(left: &Expr, right: &Expr) {
    assert_eq!(
        decide_equivalence(&left.without_conditions(), &right.without_conditions()),
        EquivalenceOutcome::Equivalent,
        "left: {left}; right: {right}"
    );
}

fn elementary_at_zero(expression: &Expr) -> Expr {
    let replacements = [
        (Expr::apply("sinh", [int(0)]), int(0)),
        (Expr::apply("cosh", [int(0)]), int(1)),
        (Expr::apply("tanh", [int(0)]), int(0)),
        (Expr::apply("abs", [int(0)]), int(0)),
    ];
    let specialized = substitute(expression, &replacements.into()).unwrap();
    simplify_elementary(&specialized)
        .unwrap()
        .without_conditions()
}

fn channel(conductance: i64, reversal: i64) -> Conductance {
    Conductance {
        conductance: int(conductance),
        reversal: int(reversal),
    }
}
