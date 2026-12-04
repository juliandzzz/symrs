use super::*;

#[test]
fn binomial_optimizer_matches_the_log_likelihood_ratio() {
    let result = bernoulli_chernoff(4, &q(1, 4), &q(2, 1), Tail::Upper).unwrap();
    // The tilt makes successes and failures equiprobable. The two factors
    // in the likelihood ratio are then (1/2)^2 and (3/2)^2.
    assert_eq!(result.tilt, ChernoffTilt::Finite(log(3, 1)));
    assert_eq!(
        result.probability_upper_bound,
        exp(Expr::add([
            Expr::mul([Expr::integer(-2), log(2, 1)]),
            Expr::mul([Expr::integer(-2), log(2, 3)]),
        ]))
    );

    let below_mean = bernoulli_chernoff(4, &q(3, 4), &q(2, 1), Tail::Lower).unwrap();
    assert_eq!(below_mean.tilt, ChernoffTilt::Finite(log(1, 3)));
    assert_eq!(
        below_mean.probability_upper_bound,
        result.probability_upper_bound
    );
}

#[test]
fn bernoulli_preserves_support_endpoint_masses_and_impossible_events() {
    let p = q(1, 3);
    let upper = bernoulli_chernoff(4, &p, &q(4, 1), Tail::Upper).unwrap();
    let lower = bernoulli_chernoff(4, &p, &q(0, 1), Tail::Lower).unwrap();
    assert_eq!(upper.tilt, ChernoffTilt::PositiveInfinity);
    assert_eq!(
        upper.probability_upper_bound,
        exp(Expr::mul([Expr::integer(4), log(1, 3)]))
    );
    assert_eq!(lower.tilt, ChernoffTilt::NegativeInfinity);
    assert_eq!(
        lower.probability_upper_bound,
        exp(Expr::mul([Expr::integer(4), log(2, 3)]))
    );

    let impossible = bernoulli_chernoff(4, &p, &q(9, 2), Tail::Upper).unwrap();
    assert_eq!(impossible.tilt, ChernoffTilt::PositiveInfinity);
    assert_eq!(impossible.probability_upper_bound, Expr::integer(0));

    let deterministic = bernoulli_chernoff(4, &q(1, 1), &q(4, 1), Tail::Upper).unwrap();
    assert_eq!(deterministic.tilt, ChernoffTilt::Finite(Expr::integer(0)));
    assert_eq!(deterministic.probability_upper_bound, Expr::integer(1));
    assert_eq!(
        bernoulli_chernoff(0, &p, &q(-1, 1), Tail::Lower)
            .unwrap()
            .probability_upper_bound,
        Expr::integer(0)
    );
}

#[test]
fn rademacher_uses_the_tilt_for_the_signed_sum() {
    let result = rademacher_chernoff(4, &q(2, 1), Tail::Upper).unwrap();
    // The first-order equation is tanh(t) = 1/2, so exp(2t) = 3.
    assert_eq!(
        result.tilt,
        ChernoffTilt::Finite(Expr::mul([Expr::from(q(1, 2)), log(3, 1)]))
    );
    assert_eq!(
        result.probability_upper_bound,
        exp(Expr::add([
            Expr::mul([Expr::integer(-3), log(3, 2)]),
            Expr::mul([Expr::integer(-1), log(1, 2)]),
        ]))
    );
    let endpoint = rademacher_chernoff(4, &q(-4, 1), Tail::Lower).unwrap();
    assert_eq!(endpoint.tilt, ChernoffTilt::NegativeInfinity);
    assert_eq!(
        endpoint.probability_upper_bound,
        exp(Expr::mul([Expr::integer(4), log(1, 2)]))
    );
}

#[test]
fn poisson_uses_tilted_intensity_and_preserves_zero_mass_endpoint() {
    let rate = q(2, 1);
    let result = poisson_chernoff(&rate, &q(1, 1), Tail::Lower).unwrap();
    assert_eq!(result.tilt, ChernoffTilt::Finite(log(1, 2)));
    assert_eq!(
        result.probability_upper_bound,
        exp(Expr::add([
            Expr::integer(-1),
            Expr::mul([Expr::integer(-1), log(1, 2)]),
        ]))
    );
    let at_zero = poisson_chernoff(&rate, &q(0, 1), Tail::Lower).unwrap();
    assert_eq!(at_zero.tilt, ChernoffTilt::NegativeInfinity);
    assert_eq!(at_zero.probability_upper_bound, exp(Expr::integer(-2)));
    let below_zero = poisson_chernoff(&rate, &q(-1, 3), Tail::Lower).unwrap();
    assert_eq!(below_zero.probability_upper_bound, Expr::integer(0));
    assert_eq!(
        poisson_chernoff(&q(0, 1), &q(1, 1), Tail::Upper)
            .unwrap()
            .probability_upper_bound,
        Expr::integer(0)
    );
}

#[test]
fn sub_gaussian_minimizes_the_quadratic_envelope_on_the_tail_half_line() {
    let result = sub_gaussian_chernoff(&q(3, 1), &q(-6, 1), Tail::Lower).unwrap();
    assert_eq!(result.tilt, ChernoffTilt::Finite(Expr::integer(-2)));
    assert_eq!(result.probability_upper_bound, exp(Expr::integer(-6)));
    let opposite_tail = sub_gaussian_chernoff(&q(3, 1), &q(-6, 1), Tail::Upper).unwrap();
    assert_eq!(opposite_tail.tilt, ChernoffTilt::Finite(Expr::integer(0)));
    assert_eq!(opposite_tail.probability_upper_bound, Expr::integer(1));
    let zero_proxy = sub_gaussian_chernoff(&q(0, 1), &q(-6, 1), Tail::Lower).unwrap();
    assert_eq!(zero_proxy.tilt, ChernoffTilt::NegativeInfinity);
    assert_eq!(zero_proxy.probability_upper_bound, Expr::integer(0));
}

#[test]
fn chernoff_validates_the_exact_input_domain() {
    let raw = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        rademacher_chernoff(4, &raw, Tail::Upper),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        bernoulli_chernoff(4, &q(5, 4), &q(4, 1), Tail::Upper),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        poisson_chernoff(&q(-2, 1), &q(4, 1), Tail::Upper),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        sub_gaussian_chernoff(&q(-2, 1), &q(4, 1), Tail::Upper),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn symmetric_local_lemma_certifies_both_sides_of_the_euler_threshold() {
    let limits = TcsLimits::default();
    // The ninth and tenth partial sums bracket 1/e between
    // 133496/362880 and 1334961/3628800, inside this interval.
    assert!(symmetric_local_lemma(&q(367_879, 3_000_000), 2, &limits).unwrap());
    assert!(!symmetric_local_lemma(&q(367_880, 3_000_000), 2, &limits).unwrap());
    assert!(symmetric_local_lemma(&q(0, 1), usize::MAX, &limits).unwrap());
    assert!(!symmetric_local_lemma(&q(1, 1), usize::MAX, &limits).unwrap());
    let too_few_terms = TcsLimits {
        max_work: 3,
        ..limits
    };
    assert!(matches!(
        symmetric_local_lemma(&q(3, 8), 0, &too_few_terms),
        Err(TcsError::LimitExceeded(_))
    ));
}

#[test]
fn asymmetric_local_lemma_checks_each_vertex_and_ignores_duplicate_edges() {
    let limits = TcsLimits::default();
    let witness = [q(1, 3), q(1, 4)];
    let edges = [(0, 1), (1, 0), (0, 1)];
    // RHS is (1/3)(3/4) = 1/4 at 0 and (1/4)(2/3) = 1/6 at 1.
    assert!(asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &edges, &witness, &limits).unwrap());
    assert!(!asymmetric_local_lemma(&[q(1, 4), q(1, 5)], &edges, &witness, &limits).unwrap());
    assert!(asymmetric_local_lemma(&[q(0, 1)], &[], &[q(0, 1)], &limits).unwrap());
    for bad_edges in [[(0, 0)], [(0, 2)]] {
        assert!(matches!(
            asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &bad_edges, &witness, &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }
    for bad_witness in [&witness[..1], &[q(1, 3), q(1, 1)]] {
        assert!(matches!(
            asymmetric_local_lemma(&[q(1, 4), q(1, 6)], &edges, bad_witness, &limits),
            Err(TcsError::InvalidInput(_))
        ));
    }
}

#[test]
fn shearer_returns_the_exact_independent_set_polynomial_of_a_path() {
    let limits = TcsLimits::default();
    let path = [(0, 1), (1, 2)];
    // 1 - (1/5 + 1/3 + 2/5) + (1/5)(2/5) = 11/75.
    assert_eq!(
        shearer_check(&[q(1, 5), q(1, 3), q(2, 5)], &path, &limits).unwrap(),
        ShearerCheck::Positive {
            avoidance_lower_bound: q(11, 75)
        }
    );
    assert_eq!(
        shearer_check(&[], &[], &limits).unwrap(),
        ShearerCheck::Positive {
            avoidance_lower_bound: q(1, 1)
        }
    );
}

#[test]
fn shearer_rejects_nonpositive_induced_subsets_even_if_the_full_polynomial_is_positive() {
    let limits = TcsLimits::default();
    // Two disjoint edges each give -1/2; the full polynomial is their product, 1/4.
    let probabilities: [_; 4] = std::array::from_fn(|_| q(3, 4));
    assert_eq!(
        shearer_check(&probabilities, &[(0, 1), (2, 3)], &limits).unwrap(),
        ShearerCheck::NonPositive {
            vertices: vec![0, 1],
            polynomial: q(-1, 2)
        }
    );
    assert_eq!(
        shearer_check(&[q(1, 2), q(1, 2)], &[(0, 1)], &limits).unwrap(),
        ShearerCheck::NonPositive {
            vertices: vec![0, 1],
            polynomial: q(0, 1)
        }
    );
}

#[test]
fn shearer_agrees_with_direct_independent_set_enumeration() {
    const POSSIBLE_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let probabilities = [q(1, 10), q(1, 5), q(2, 5), q(1, 2)];
    let limits = TcsLimits::default();
    for graph in 0..(1 << POSSIBLE_EDGES.len()) {
        let edges: Vec<_> = POSSIBLE_EDGES
            .iter()
            .enumerate()
            .filter_map(|(i, &edge)| (graph & (1 << i) != 0).then_some(edge))
            .collect();
        let subset_count = 1 << probabilities.len();
        let direct: Vec<_> = (0..subset_count)
            .map(|induced| {
                (0usize..subset_count)
                    .filter(|&s| {
                        s & !induced == 0
                            && edges
                                .iter()
                                .all(|&(u, v)| s & (1 << u) == 0 || s & (1 << v) == 0)
                    })
                    .map(|set| {
                        let product: BigRational = probabilities
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| set & (1 << i) != 0)
                            .map(|(_, p)| p)
                            .product();
                        if set.count_ones().is_multiple_of(2) {
                            product
                        } else {
                            -product
                        }
                    })
                    .sum::<BigRational>()
            })
            .collect();
        match shearer_check(&probabilities, &edges, &limits).unwrap() {
            ShearerCheck::Positive {
                avoidance_lower_bound,
            } => {
                assert!(direct.iter().all(Signed::is_positive));
                assert_eq!(avoidance_lower_bound, direct[subset_count - 1]);
            }
            ShearerCheck::NonPositive {
                vertices,
                polynomial,
            } => {
                let mask = vertices.into_iter().fold(0usize, |set, v| set | (1 << v));
                assert!(!polynomial.is_positive());
                assert_eq!(polynomial, direct[mask]);
            }
        }
    }
}

#[test]
fn shearer_checks_budget_before_building_the_subset_table() {
    let limits = TcsLimits::default();
    let too_many = vec![q(0, 1); usize::BITS as usize];
    assert!(matches!(
        shearer_check(&too_many, &[], &limits),
        Err(TcsError::LimitExceeded(_))
    ));
    let small = TcsLimits {
        max_states: 7,
        ..limits
    };
    assert!(matches!(
        shearer_check(&too_many[..3], &[], &small),
        Err(TcsError::LimitExceeded(_))
    ));
    let small = TcsLimits {
        max_work: 7,
        ..limits
    };
    assert!(matches!(
        shearer_check(&too_many[..3], &[], &small),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        shearer_check(&too_many[..3], &[(2, 3)], &limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn paley_zygmund_reduces_to_the_second_moment_bound_and_checks_known_moments() {
    // If X is 2 with probability 1/3 and otherwise 0, E[X]=2/3 and E[X^2]=4/3.
    let mean = Expr::from(q(2, 3));
    let second = Expr::from(q(4, 3));
    assert_eq!(
        paley_zygmund_bound(&mean, &second, &q(0, 1)).unwrap(),
        Expr::from(q(1, 3))
    );
    assert_eq!(
        paley_zygmund_bound(&mean, &second, &q(1, 2)).unwrap(),
        Expr::from(q(1, 12))
    );
    assert_eq!(
        paley_zygmund_bound(&mean, &second, &q(1, 1)).unwrap(),
        Expr::integer(0)
    );
    assert!(matches!(
        paley_zygmund_bound(&mean, &second, &q(3, 2)),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        paley_zygmund_bound(&Expr::integer(2), &Expr::integer(3), &q(0, 1)),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn paley_zygmund_keeps_conditions_for_symbolic_moments() {
    let mean = Expr::symbol("mu");
    let second = Expr::symbol("m2");
    let formula = paley_zygmund_bound(&mean, &second, &q(1, 2)).unwrap();
    let variance = second.clone() - Expr::pow(mean.clone(), 2).unwrap();
    assert!(
        formula
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [mean.clone()]
            ))
    );
    assert!(
        formula
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                [variance]
            ))
    );
    assert_eq!(
        formula.without_conditions(),
        Expr::mul([
            Expr::from(q(1, 4)),
            Expr::pow(mean, 2).unwrap(),
            Expr::pow(second, -1).unwrap(),
        ])
        .without_conditions()
    );
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn log(n: i64, d: i64) -> Expr {
    ln(Expr::from(q(n, d)))
}
