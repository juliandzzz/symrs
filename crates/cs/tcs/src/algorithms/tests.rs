use super::*;
use num_bigint::BigInt;

fn q(a: i64, b: i64) -> BigRational {
    BigRational::new(a.into(), b.into())
}

fn certify(lp: StandardFormLinearProgram, expected: BigRational) -> OptimalityCertificate {
    let mut witness = certify_competitive_ratio(&lp, LinearProgramLimits::default()).unwrap();
    assert_eq!(witness.objective_value, expected);
    assert_eq!(witness.boundedness.objective_upper_bound, expected);
    let copy = witness.clone();
    witness.primal[0] += BigRational::one();
    assert!(!lp.verify_outcome(&LinearProgramOutcome::Optimal(witness)));
    let mut forged = copy.clone();
    forged
        .boundedness
        .dual_multipliers
        .fill(BigRational::zero());
    assert!(!lp.verify_outcome(&LinearProgramOutcome::Optimal(forged)));
    copy
}

#[test]
fn ski_days_agree_with_closed_forms_and_equalizing_policy() {
    for b in 1usize..=6 {
        let limits = TcsLimits::default();
        certify(
            deterministic_ski_rental(b, limits).unwrap(),
            BigRational::new((2 * b - 1).into(), b.into()),
        );
        let p = BigInt::from(b).pow(b as u32);
        let expected = BigRational::new(p.clone(), &p - BigInt::from(b - 1).pow(b as u32));
        let solution = certify(randomized_ski_rental(b, limits).unwrap(), expected.clone());
        let policy = &solution.boundedness.dual_multipliers[1..];
        assert_eq!(policy.iter().sum::<BigRational>(), BigRational::one());
        for h in 1..=b {
            let cost: BigRational = policy
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let cost = if i < h { b + i } else { h };
                    p * BigRational::new(cost.into(), h.into())
                })
                .sum();
            assert_eq!(cost, expected);
        }
    }
}

#[test]
fn cover_witnesses_sum_to_harmonic_charge() {
    let w = certify(
        greedy_set_cover(4, TcsLimits::default()).unwrap(),
        q(25, 12),
    );
    assert_eq!(w.primal[..4], [q(1, 1), q(1, 2), q(1, 3), q(1, 4)]);
}

#[test]
fn exact_matching_fraction_is_at_most_the_harmonic_relaxation() {
    let limits = TcsLimits::default();
    for (n, expected) in [(1, q(1, 1)), (2, q(3, 4)), (3, q(13, 18))] {
        certify(online_matching_nested(n, limits).unwrap(), expected.clone());
        certify(online_matching_harmonic(n, limits).unwrap(), expected);
    }
    let integral = certify_competitive_ratio(
        &online_matching_nested(4, limits).unwrap(),
        LinearProgramLimits::default(),
    )
    .unwrap();
    let fractional = certify(online_matching_harmonic(4, limits).unwrap(), q(17, 24));
    assert!(integral.objective_value < fractional.objective_value);
}

#[test]
fn malformed_or_oversized_models_are_rejected_before_allocation() {
    let small = TcsLimits {
        max_matrix_entries: 5,
        ..TcsLimits::default()
    };
    assert!(matches!(
        randomized_ski_rental(0, small),
        Err(TcsError::InvalidInput(_))
    ));
    assert!(matches!(
        randomized_ski_rental(2, small),
        Err(TcsError::LimitExceeded(_))
    ));
    assert!(matches!(
        online_matching_nested(usize::MAX, small),
        Err(TcsError::LimitExceeded(_))
    ));
}
