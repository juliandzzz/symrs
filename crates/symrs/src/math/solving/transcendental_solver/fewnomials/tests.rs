use super::*;
use num_bigint::BigUint;
use symrs_algebra::high_precision::BinaryPrecision;

#[test]
fn positive_bound_uses_support_not_input_size_or_machine_word_shifts() {
    let mut exponential = vec![term(1, 0, 0), term(-3, 0, 1), term(2, 0, 2)];
    assert_eq!(
        khovanskii_rolle_bound(&exponential).unwrap(),
        Some(2u8.into())
    );
    exponential.push(term(-2, 0, 2));
    assert_eq!(
        khovanskii_rolle_bound(&exponential).unwrap(),
        Some(1u8.into())
    );
    let mixed = [term(1, 1, -1), term(-1, 0, 0)];
    assert_eq!(khovanskii_rolle_bound(&mixed).unwrap(), Some(2u8.into()));
    let support: Vec<_> = (0..130)
        .map(|i| FewnomialTerm::univariate(q(1), frac(i, 3), q(i)))
        .collect();
    assert_eq!(
        khovanskii_rolle_bound(&support).unwrap(),
        Some((BigUint::from(1u8) << 130usize) - 2u8)
    );
}

#[test]
fn exponential_polynomial_has_two_separated_positive_roots() {
    // 4 x exp(-x) = 1 has one crossing on each side of its maximum.
    let terms = [term(4, 1, -1), term(-1, 0, 0)];
    let result = isolate_fewnomial_roots(&terms, &interval(0, 4), &delta()).unwrap();
    assert_eq!(result.root_count(), Some(2));
    assert_eq!(khovanskii_rolle_bound(&terms).unwrap(), Some(2u8.into()));
    let left = &result.certified[0][0];
    let right = &result.certified[1][0];
    assert!(left.upper() < q(1) && right.lower() > q(2));
    for x in [left, right] {
        assert!(x.width() <= delta());
        assert!(x.mul_int(4).mul(&x.neg().exp().unwrap()).contains(&q(1)));
    }
}

#[test]
fn exact_endpoint_and_shared_cut_roots_are_each_counted_once() {
    let terms = [term(1, 3, 0), term(-1, 1, 0)];
    let domain = interval(-1, 1);
    let result = isolate_fewnomial_roots(&terms, &domain, &delta()).unwrap();
    assert_eq!(result.root_count(), Some(3));
    for (root, expected) in result.certified.iter().zip([-1, 0, 1]) {
        assert!(root[0].contains(&q(expected)));
        assert!(domain.encloses(&root[0]));
    }
}

#[test]
fn rational_endpoint_and_nondyadic_coefficients_are_not_rounded_away() {
    let domain = RealBall::from_bounds(frac(1, 3), q(1), precision()).unwrap();
    let terms = [term(3, 1, 0), term(-1, 0, 0)];
    let result = isolate_fewnomial_roots(&terms, &domain, &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    assert_eq!(result.certified[0][0].lower(), frac(1, 3));
    let polynomial = [term(1, 2, 0), term(-4, 1, 0), term(3, 0, 0)];
    let result = isolate_fewnomial_roots(&polynomial, &interval(1, 3), &delta()).unwrap();
    assert_eq!(result.root_count(), Some(2));
}

#[test]
fn fractional_and_negative_powers_preserve_the_original_domain() {
    let sqrt = FewnomialTerm::univariate(q(1), frac(1, 2), q(0));
    let terms = [sqrt.clone(), term(-2, 0, 0)];
    let result = isolate_fewnomial_roots(&terms, &interval(1, 6), &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    assert!(result.certified[0][0].contains(&q(4)));
    let reciprocal = [term(1, -1, 0), term(1, 0, 0)];
    let negative = RealBall::from_bounds(q(-2), frac(-1, 2), precision()).unwrap();
    let result = isolate_fewnomial_roots(&reciprocal, &negative, &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    assert!(result.certified[0][0].contains(&q(-1)));
    let opposite = FewnomialTerm::univariate(q(-1), frac(1, 2), q(0));
    for invalid in [[sqrt, opposite], reciprocal] {
        assert!(matches!(
            isolate_fewnomial_roots(&invalid, &interval(0, 1), &delta()),
            Err(Error::Domain(_))
        ));
    }
}

#[test]
fn tangent_and_identically_zero_equations_never_claim_completeness() {
    let domain = interval(-1, 1);
    let singular = isolate_fewnomial_roots(&[term(1, 2, 0)], &domain, &delta()).unwrap();
    assert!(singular.certified.is_empty());
    assert_eq!(singular.root_count(), None);
    assert!(
        singular
            .unresolved
            .iter()
            .any(|cell| cell[0].contains_zero())
    );
    assert!(
        singular
            .unresolved
            .iter()
            .all(|cell| cell[0].width() <= delta())
    );
    let zero = [term(2, 3, 4), term(-2, 3, 4)];
    let all = isolate_fewnomial_roots(&zero, &domain, &delta()).unwrap();
    assert_eq!(all.unresolved, vec![vec![domain]]);
    assert_eq!(khovanskii_rolle_bound(&zero).unwrap(), None);
}

#[test]
fn coupled_exponential_system_encloses_the_logarithm() {
    let system = [
        vec![product(1, [0, 0], [1, 0]), product(-2, [0, 0], [0, 0])],
        vec![product(1, [1, 0], [0, 0]), product(-1, [0, 1], [0, 0])],
    ];
    let result =
        isolate_fewnomial_system(&system, &[interval(0, 1), interval(0, 1)], &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    let log_two = RealBall::from_integer(2, precision()).ln().unwrap();
    for x in &result.certified[0] {
        assert!(x.overlaps(&log_two));
        assert!(x.width() <= delta());
    }
}

#[test]
fn simultaneous_cut_faces_do_not_duplicate_or_hide_roots() {
    let system = [
        vec![product(1, [2, 0], [0, 0]), product(-1, [0, 0], [0, 0])],
        vec![product(1, [1, 0], [0, 0]), product(-1, [0, 1], [0, 0])],
    ];
    let result =
        isolate_fewnomial_system(&system, &[interval(-2, 2), interval(-2, 2)], &delta()).unwrap();
    assert_eq!(result.root_count(), Some(2));
    for sign in [-1, 1] {
        assert!(result.certified.iter().any(|root| {
            root.iter()
                .all(|x| x.contains(&q(sign)) && x.width() <= delta())
        }));
    }
}

#[test]
fn three_dimensional_triangular_system_tracks_nonlinear_products() {
    let system = [
        vec![
            product(1, [1, 0, 0], [1, 0, 0]),
            product(-1, [0; 3], [0; 3]),
        ],
        vec![
            product(1, [0, 1, 0], [0; 3]),
            product(-1, [2, 0, 0], [0; 3]),
        ],
        vec![
            product(1, [0, 0, 1], [0; 3]),
            product(-1, [1, 1, 0], [0; 3]),
        ],
    ];
    let domain = [interval(0, 1), interval(0, 1), interval(0, 1)];
    let result = isolate_fewnomial_system(&system, &domain, &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    let root = &result.certified[0];
    assert!(root.iter().all(|x| x.width() <= delta()));
    assert!(root[0].mul(&root[0].exp().unwrap()).contains(&q(1)));
    assert!(root[1].overlaps(&root[0].mul(&root[0])));
    assert!(root[2].overlaps(&root[0].mul(&root[1])));
}

#[test]
fn an_expanded_proof_cannot_import_a_root_from_outside_the_domain() {
    // The nearest zero (1,1) of ((x-1)(x-2), x-y) is just outside.
    let system = [
        vec![
            product(1, [2, 0], [0; 2]),
            product(-3, [1, 0], [0; 2]),
            product(2, [0; 2], [0; 2]),
        ],
        vec![product(1, [1, 0], [0; 2]), product(-1, [0, 1], [0; 2])],
    ];
    let x = RealBall::from_bounds(frac(3, 4), frac(255, 256), precision()).unwrap();
    let result = isolate_fewnomial_system(&system, &[x.clone(), x], &delta()).unwrap();
    assert_eq!(result.root_count(), Some(0));
}

#[test]
fn precision_stalls_keep_the_root_covered_without_relaxing_delta() {
    let interval = RealBall::from_bounds(q(0), q(1), BinaryPrecision::new(8).unwrap()).unwrap();
    let result =
        isolate_fewnomial_roots(&[term(1, 0, 1), term(-2, 0, 0)], &interval, &delta()).unwrap();
    assert!(result.certified.is_empty());
    assert_eq!(result.root_count(), None);
    let root = RealBall::from_integer(2, precision()).ln().unwrap();
    assert!(result.unresolved.iter().any(|cell| cell[0].overlaps(&root)));
}

#[test]
fn deficient_system_reports_the_continuum_but_can_still_exclude_a_box() {
    let row = vec![product(1, [1, 0], [0; 2]), product(-1, [0, 1], [0; 2])];
    let system = [row.clone(), row];
    let domain = [interval(-1, 1), interval(-1, 1)];
    let result = isolate_fewnomial_system(&system, &domain, &delta()).unwrap();
    assert_eq!(result.root_count(), None);
    assert_eq!(result.unresolved, vec![domain.to_vec()]);
    let empty =
        isolate_fewnomial_system(&system, &[interval(-2, -1), interval(1, 2)], &delta()).unwrap();
    assert_eq!(empty.root_count(), Some(0));
}

#[test]
fn sparse_high_degree_and_large_common_exponential_offsets_do_not_expand() {
    for degree in [4097, 1_000_003] {
        let terms = [term(1, degree, 100_000_000), term(-1, 0, 100_000_000)];
        let result = isolate_fewnomial_roots(&terms, &interval(0, 1), &delta()).unwrap();
        assert_eq!(result.root_count(), Some(1));
        assert!(result.certified[0][0].contains(&q(1)));
    }
}

#[test]
fn bounded_powers_are_not_limited_to_machine_word_degrees() {
    let huge = BigRational::from_integer(num_bigint::BigInt::from(1u8) << 100usize);
    let terms = [FewnomialTerm::univariate(q(1), huge, q(0)), term(-1, 0, 0)];
    let result = isolate_fewnomial_roots(&terms, &interval(0, 1), &delta()).unwrap();
    assert_eq!(result.root_count(), Some(1));
    assert!(result.certified[0][0].contains(&q(1)));
}

#[test]
fn large_exact_cancellations_do_not_create_spurious_roots() {
    for n in [64, 4096] {
        let mut terms: Vec<_> = (1..=n)
            .flat_map(|i| [term(1, i, i), term(-1, i, i)])
            .collect();
        terms.extend([term(1, 1, 0), term(-3, 0, 0)]);
        let result = isolate_fewnomial_roots(&terms, &interval(-5, 5), &delta()).unwrap();
        assert_eq!(result.root_count(), Some(1));
        assert!(result.certified[0][0].contains(&q(3)));
    }
}

#[test]
fn input_errors_and_cancellation_do_not_return_partial_root_counts() {
    let terms = [term(1, 1, 1)];
    let domain = [interval(-1, 1), interval(-1, 1)];
    assert_eq!(
        isolate_fewnomial_system(&[], &domain, &delta()),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(
        isolate_fewnomial_system(&[terms.to_vec(), terms.to_vec()], &domain, &delta()),
        Err(Error::DimensionMismatch)
    );
    assert!(matches!(
        isolate_fewnomial_roots(&terms, &domain[0], &q(0)),
        Err(Error::Domain(_))
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            isolate_fewnomial_roots(&terms, &domain[0], &delta()),
            Err(Error::Cancelled(_))
        ));
        assert!(matches!(
            khovanskii_rolle_bound(&terms),
            Err(Error::Cancelled(_))
        ));
    });
}

fn precision() -> BinaryPrecision {
    BinaryPrecision::new(96).unwrap()
}
fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
fn frac(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
fn delta() -> BigRational {
    frac(1, 1 << 32)
}
fn interval(lo: i64, hi: i64) -> RealBall {
    RealBall::from_bounds(q(lo), q(hi), precision()).unwrap()
}
fn term(c: i64, a: i64, b: i64) -> FewnomialTerm {
    FewnomialTerm::univariate(q(c), q(a), q(b))
}
fn product<const N: usize>(c: i64, powers: [i64; N], rates: [i64; N]) -> FewnomialTerm {
    FewnomialTerm {
        coefficient: q(c),
        powers: powers.into_iter().map(q).collect(),
        rates: rates.into_iter().map(q).collect(),
    }
}
