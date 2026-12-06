use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use super::*;
use crate::{TcsError, TcsLimits};

#[test]
fn macaulay_recovers_explicit_cofactors_at_the_required_degree() {
    let vars = [Symbol::new("x")];
    let axioms = [
        int_poly(&vars, [([2], 1), ([0], -2)]),
        int_poly(&vars, [([1], 1), ([0], -1)]),
    ];
    let limits = TcsLimits::default();

    assert!(
        search_nullstellensatz(&vars, &axioms, 1, limits)
            .unwrap()
            .is_none()
    );
    let cert = search_nullstellensatz(&vars, &axioms, 2, limits)
        .unwrap()
        .unwrap();
    // -(x^2 - 2) + (x + 1)(x - 1) = 1.
    assert!((&cert.cofactors()[0] + &Polynomial::one()).is_zero());
    assert!((&cert.cofactors()[1] - int_poly(&vars, [([1], 1), ([0], 1)])).is_zero());
    assert!(cert.verify(&vars, &axioms, 2, limits).unwrap());
    assert!(!cert.verify(&vars, &axioms, 1, limits).unwrap());

    let bogus =
        NullstellensatzCertificate::new(vec![Polynomial::one(), cert.cofactors()[1].clone()]);
    assert!(!bogus.verify(&vars, &axioms, 2, limits).unwrap());
    assert!(
        NullstellensatzCertificate::new(vec![])
            .verify(&vars, &axioms, 2, limits)
            .is_err()
    );
}

#[test]
fn macaulay_embeds_subrings_and_handles_a_zero_generator() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let x = int_poly(&vars[..1], [([1], 1)]);
    let xy_minus_one = int_poly(&vars, [([1, 1], 1), ([0, 0], -1)]);
    let axioms = [xy_minus_one, Polynomial::zero(), x];
    let limits = TcsLimits::default();
    let cert = search_nullstellensatz(&vars, &axioms, 2, limits)
        .unwrap()
        .unwrap();
    // -(xy - 1) + yx = 1, and the zero generator contributes nothing.
    assert!((&cert.cofactors()[0] + &Polynomial::one()).is_zero());
    assert!(cert.cofactors()[1].is_zero());
    assert!((&cert.cofactors()[2] - int_poly(&vars[1..], [([1], 1)])).is_zero());
    assert!(cert.verify(&vars, &axioms, 2, limits).unwrap());

    let constant = polynomial(&[], [(Monomial(Box::new([])), q(3, 7))]);
    let cert = search_nullstellensatz(&[], &[constant], 0, limits)
        .unwrap()
        .unwrap();
    assert_eq!(cert.cofactors()[0].terms().next().unwrap().1, &q(7, 3));
}

#[test]
fn macaulay_distinguishes_a_missing_proof_from_a_size_limit() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let x = int_poly(&vars[..1], [([1], 1)]);
    let limits = TcsLimits::default();
    assert!(
        search_nullstellensatz(&vars, std::slice::from_ref(&x), 3, limits)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        search_nullstellensatz(&vars, std::slice::from_ref(&x), u32::MAX, limits),
        Err(TcsError::LimitExceeded(_))
    ));
    let matrix_limited = TcsLimits {
        max_matrix_entries: 1,
        ..limits
    };
    assert!(matches!(
        search_nullstellensatz(&vars, &[x], 2, matrix_limited),
        Err(TcsError::LimitExceeded(_))
    ));
}

#[test]
fn macaulay_recovers_sparse_degree_four_pigeonhole_refutation() {
    const PIGEONS: usize = 4;
    const HOLES: usize = 3;
    const N: usize = PIGEONS * HOLES;
    let limits = TcsLimits::default();
    let vars: Vec<_> = (0..PIGEONS)
        .flat_map(|i| (0..HOLES).map(move |j| Symbol::new(format!("x{i}{j}"))))
        .collect();
    let variable_power = |index| {
        let mut powers = [0; N];
        powers[index] = 1;
        powers
    };
    let mut axioms = Vec::new();
    for i in 0..PIGEONS {
        let row = (0..HOLES).map(|j| (variable_power(i * HOLES + j), 1));
        axioms.push(int_poly(&vars, row.chain([([0; N], -1)])));
    }
    for i in 0..PIGEONS {
        for k in (i + 1)..PIGEONS {
            for j in 0..HOLES {
                let mut powers = variable_power(i * HOLES + j);
                powers[k * HOLES + j] = 1;
                axioms.push(int_poly(&vars, [(powers, 1)]));
            }
        }
    }
    assert!(
        search_nullstellensatz(&vars, &axioms, 3, limits)
            .unwrap()
            .is_none()
    );
    let proof = search_nullstellensatz(&vars, &axioms, 4, limits)
        .unwrap()
        .unwrap();
    assert!(proof.verify(&vars, &axioms, 4, limits).unwrap());
    assert!(!proof.verify(&vars, &axioms, 3, limits).unwrap());
}

#[test]
fn pc_checks_each_rule_and_uses_exact_rational_combination() {
    let vars = [Symbol::new("x")];
    let x = int_poly(&vars, [([1], 1)]);
    let input = int_poly(&vars, [([1], 1), ([0], -2)]);
    let mut proof = vec![
        line(input.clone(), PcRule::Input(0)),
        line(
            int_poly(&vars, [([2], 1), ([1], -1)]),
            PcRule::Boolean(vars[0].clone()),
        ),
        line(
            int_poly(&vars, [([2], 1), ([1], -2)]),
            PcRule::Multiply {
                line: 0,
                variable: vars[0].clone(),
            },
        ),
        line(x.clone(), combine(1, q(1, 1), 2, q(-1, 1))),
        line(int_poly(&[], [([], 2)]), combine(3, q(1, 1), 0, q(-1, 1))),
        line(Polynomial::one(), combine(4, q(1, 2), 4, q(0, 1))),
    ];
    let inputs = &[input];
    let limits = TcsLimits::default();
    assert!(verify_polynomial_calculus(&vars, inputs, PcMode::Boolean, &proof, 2, limits).unwrap());
    assert!(
        !verify_polynomial_calculus(&vars, inputs, PcMode::Boolean, &proof, 1, limits).unwrap()
    );
    assert!(
        verify_polynomial_calculus(&vars, inputs, PcMode::Rational, &proof, 2, limits).is_err()
    );
    proof[2].polynomial = int_poly(&vars, [([2], 1), ([1], -3)]);
    assert!(
        !verify_polynomial_calculus(&vars, inputs, PcMode::Boolean, &proof, 2, limits).unwrap()
    );
    proof[2].rule = PcRule::Multiply {
        line: 2,
        variable: vars[0].clone(),
    };
    assert!(verify_polynomial_calculus(&vars, inputs, PcMode::Boolean, &proof, 2, limits).is_err());
}

#[test]
fn pcr_requires_explicit_disjoint_complements() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let x = int_poly(&vars[..1], [([1], 1)]);
    let y = int_poly(&vars[1..], [([1], 1)]);
    let proof = [
        line(x.clone(), PcRule::Input(0)),
        line(y.clone(), PcRule::Input(1)),
        line(
            int_poly(&vars, [([1, 0], 1), ([0, 1], 1)]),
            combine(0, q(1, 1), 1, q(1, 1)),
        ),
        line(
            int_poly(&vars, [([1, 0], 1), ([0, 1], 1), ([0, 0], -1)]),
            PcRule::Complement(vars[1].clone()),
        ),
        line(Polynomial::one(), combine(2, q(1, 1), 3, q(-1, 1))),
    ];
    let pairs = [(vars[0].clone(), vars[1].clone())];
    let inputs = &[x, y];
    let limits = TcsLimits::default();
    assert!(
        verify_polynomial_calculus(&vars, inputs, PcMode::Resolution(&pairs), &proof, 1, limits)
            .unwrap()
    );
    assert!(verify_polynomial_calculus(&vars, inputs, PcMode::Boolean, &proof, 1, limits).is_err());
    let bad_pairs = [pairs[0].clone(), pairs[0].clone()];
    assert!(
        verify_polynomial_calculus(
            &vars,
            inputs,
            PcMode::Resolution(&bad_pairs),
            &proof,
            1,
            limits
        )
        .is_err()
    );
}

#[test]
fn boolean_reduction_collides_exponents_and_cancels_terms() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let poly = int_poly(
        &vars,
        [
            ([u32::MAX, 2], 3),
            ([1, 1], -2),
            ([0, 4], 1),
            ([0, 2], -1),
            ([0, 0], 7),
        ],
    );
    let expected = int_poly(&vars, [([1, 1], 1), ([0, 0], 7)]);
    assert_eq!(
        boolean_multilinear_reduce(&poly, TcsLimits::default()).unwrap(),
        expected
    );

    let malformed = polynomial(
        &vars,
        [(
            Monomial(Box::new([1, 1])),
            BigRational::new_raw(1.into(), 0.into()),
        )],
    );
    assert!(matches!(
        boolean_multilinear_reduce(&malformed, TcsLimits::default()),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn ldl_certifies_singular_psd_and_detects_a_forged_diagonal() {
    let limits = TcsLimits::default();
    let matrix = [[1, 2, 1], [2, 4, 2], [1, 2, 3]].map(|r| r.map(|n| q(n, 1)).to_vec());
    let lower = vec![vec![], vec![q(2, 1)], vec![q(1, 1), q(0, 1)]];
    let diagonal = vec![q(1, 1), q(0, 1), q(2, 1)];
    let independent = LdlCertificate::from_factors(lower.clone(), diagonal.clone());
    assert!(independent.verify(&matrix, limits).unwrap());
    let computed = certify_psd(&matrix, limits).unwrap().unwrap();
    assert_eq!(computed, independent);
    let forged = LdlCertificate::from_factors(lower, vec![q(1, 1), q(0, 1), q(3, 1)]);
    assert!(!forged.verify(&matrix, limits).unwrap());
    let indefinite = vec![vec![q(0, 1), q(1, 1)], vec![q(1, 1), q(0, 1)]];
    assert!(certify_psd(&indefinite, limits).unwrap().is_none());
}

#[test]
fn moment_matrix_returns_the_labeled_monomial_basis() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let limits = TcsLimits::default();
    let moments = [
        ([0, 0], 1),
        ([0, 1], 3),
        ([1, 0], 2),
        ([0, 2], 9),
        ([1, 1], 6),
        ([2, 0], 4),
    ]
    .into_iter()
    .map(|(powers, value)| (Monomial(Box::new(powers)), q(value, 1)))
    .collect();
    let point = Pseudoexpectation::new(vars.to_vec(), 2, moments, limits).unwrap();
    let matrix = point.moment_matrix(limits).unwrap();
    let basis = [[0, 0], [0, 1], [1, 0]].map(|powers| Monomial(Box::new(powers)));
    let entries = [[1, 3, 2], [3, 9, 6], [2, 6, 4]].map(|row| row.map(|n| q(n, 1)).to_vec());
    assert_eq!(matrix.basis(), &basis);
    assert_eq!(matrix.entries(), &entries);
}

#[test]
fn pseudoexpectation_certifies_a_rational_point_with_localizing_witness() {
    let vars = [Symbol::new("x")];
    let limits = TcsLimits::default();
    let candidate = Pseudoexpectation::new(
        vars.to_vec(),
        3,
        indexed_moments([q(1, 1), q(1, 2), q(1, 4), q(1, 8)]),
        limits,
    )
    .unwrap();
    let constraints = SosConstraints {
        equalities: &[int_poly(&vars, [([1], 2), ([0], -1)])],
        inequalities: &[int_poly(&vars, [([1], 1)]), int_poly(&vars, [([4], -1)])],
    };
    assert_eq!(
        candidate
            .expectation(&int_poly(&vars, [([2], 3), ([1], 1)]), limits)
            .unwrap(),
        q(5, 4)
    );
    let computed = candidate.certify(constraints, limits).unwrap().unwrap();
    let moment = LdlCertificate::from_factors(vec![vec![], vec![q(1, 2)]], vec![q(1, 1), q(0, 1)]);
    let local = LdlCertificate::from_factors(vec![vec![], vec![q(1, 2)]], vec![q(1, 2), q(0, 1)]);
    let expected =
        PseudoexpectationCertificate::from_factors(moment.clone(), vec![Some(local), None]);
    assert_eq!(computed, expected);
    assert!(expected.verify(&candidate, constraints, limits).unwrap());
    let forged =
        PseudoexpectationCertificate::from_factors(moment.clone(), vec![Some(moment), None]);
    assert!(!forged.verify(&candidate, constraints, limits).unwrap());
}

#[test]
fn pseudoexpectation_tests_shifted_equalities_and_localizing_positivity() {
    let vars = [Symbol::new("x")];
    let limits = TcsLimits::default();
    // Equal weight at -1 and +1: the linear functional is PSD but E[x]=0
    // alone does not establish either x=0 or x>=0 in the required degree.
    let moments = indexed_moments([q(1, 1), q(0, 1), q(1, 1)]);
    let candidate = Pseudoexpectation::new(vars.to_vec(), 3, moments, limits).unwrap();
    let free = SosConstraints {
        equalities: &[],
        inequalities: &[],
    };
    assert!(candidate.certify(free, limits).unwrap().is_some());
    let x = &[int_poly(&vars, [([1], 1)])];
    assert!(
        candidate
            .certify(
                SosConstraints {
                    equalities: x,
                    ..free
                },
                limits
            )
            .unwrap()
            .is_none()
    );
    assert!(
        candidate
            .certify(
                SosConstraints {
                    inequalities: x,
                    ..free
                },
                limits
            )
            .unwrap()
            .is_none()
    );

    let unnormalized = Pseudoexpectation::new(vars.to_vec(), 3, BTreeMap::new(), limits).unwrap();
    assert!(unnormalized.certify(free, limits).unwrap().is_none());
    let limits = TcsLimits {
        max_matrix_entries: 3,
        ..limits
    };
    assert!(matches!(
        candidate.certify(free, limits),
        Err(TcsError::LimitExceeded(_))
    ));
}

#[test]
fn positivstellensatz_verifies_refutation_with_equalities_and_inequalities() {
    let vars = [Symbol::new("x"), Symbol::new("y")];
    let constraints = SosConstraints {
        equalities: &[int_poly(&vars, [([1, 0], 1), ([0, 1], -1)])],
        inequalities: &[
            int_poly(&vars[..1], [([1], 1)]),
            int_poly(&vars[1..], [([1], -1), ([0], -1)]),
        ],
    };
    let mut cert = PositivstellensatzCertificate {
        equality_cofactors: vec![-Polynomial::one()],
        terms: [0, 1]
            .map(|i| SosPreorderTerm {
                inequalities: vec![i],
                squares: vec![WeightedSquare {
                    weight: q(1, 1),
                    polynomial: Polynomial::one(),
                }],
            })
            .to_vec(),
    };
    let target = -Polynomial::one();
    let limits = TcsLimits::default();
    // -(x - y) + x + (-y - 1) = -1.
    assert!(cert.verify(&target, constraints, 1, limits).unwrap());
    assert!(!cert.verify(&target, constraints, 0, limits).unwrap());
    cert.terms[0].squares[0].weight = q(-1, 1);
    assert!(!cert.verify(&target, constraints, 1, limits).unwrap());
}

#[test]
fn positivstellensatz_checks_the_full_inequality_product() {
    let vars = [Symbol::new("x")];
    let x = int_poly(&vars, [([1], 1)]);
    let constraints = SosConstraints {
        equalities: &[],
        inequalities: &[x.clone(), int_poly(&vars, [([1], -1), ([0], 1)])],
    };
    let mut cert = PositivstellensatzCertificate {
        equality_cofactors: vec![],
        terms: vec![SosPreorderTerm {
            inequalities: vec![0, 1],
            squares: vec![WeightedSquare {
                weight: q(1, 2),
                polynomial: x,
            }],
        }],
    };
    let target = polynomial(
        &vars,
        [
            (Monomial(Box::new([3])), q(1, 2)),
            (Monomial(Box::new([4])), q(-1, 2)),
        ],
    );
    let limits = TcsLimits::default();
    // 1/2 * x^2 * x * (1 - x) = 1/2 * (x^3 - x^4).
    assert!(cert.verify(&target, constraints, 4, limits).unwrap());
    cert.terms[0].inequalities.pop();
    assert!(!cert.verify(&target, constraints, 4, limits).unwrap());
    cert.terms[0].inequalities.push(0);
    assert!(matches!(
        cert.verify(&target, constraints, 4, limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn boolean_moments_reduce_powers_and_use_squarefree_matrix_labels() {
    let vars = [Symbol::new("x")];
    let limits = TcsLimits::default();
    let candidate = Pseudoexpectation::new_boolean(
        vars.to_vec(),
        4,
        indexed_moments([q(1, 1), q(1, 2)]),
        limits,
    )
    .unwrap();
    let x = int_poly(&vars, [([1], 1)]);
    let x_squared = int_poly(&vars, [([2], 1)]);
    assert_eq!(candidate.expectation(&x_squared, limits).unwrap(), q(1, 2));
    assert_eq!(candidate.expectation(&x, limits).unwrap(), q(1, 2));
    let moment = candidate.moment_matrix(limits).unwrap();
    assert_eq!(
        moment.basis(),
        &[Monomial(Box::new([0])), Monomial(Box::new([1]))]
    );
    assert_eq!(
        moment.entries(),
        &[vec![q(1, 1), q(1, 2)], vec![q(1, 2), q(1, 2)]]
    );

    let constraints = SosConstraints {
        equalities: &[x_squared - x],
        inequalities: &[int_poly(&vars, [([3], 1)])],
    };
    let computed = candidate.certify(constraints, limits).unwrap().unwrap();
    // The localizing matrix for x^3 = x is [1/2; 1/2] [1, 1].
    let (_, localizing) = computed.factors();
    let local = LdlCertificate::from_factors(vec![vec![], vec![q(1, 1)]], vec![q(1, 2), q(0, 1)]);
    assert_eq!(localizing, &[Some(local)]);
    assert!(computed.verify(&candidate, constraints, limits).unwrap());

    let malformed = indexed_moments([q(1, 1), q(1, 2), q(1, 4)]);
    assert!(matches!(
        Pseudoexpectation::new_boolean(vars.to_vec(), 4, malformed, limits),
        Err(TcsError::InvalidInput(_))
    ));
}

#[test]
fn boolean_positivstellensatz_checks_the_quotient_and_rejects_zero_weights() {
    let vars = [Symbol::new("x")];
    let limits = TcsLimits::default();
    let constraints = SosConstraints {
        equalities: &[int_poly(&vars, [([1], 1), ([0], -2)])],
        inequalities: &[],
    };
    let mut cert = PositivstellensatzCertificate {
        equality_cofactors: vec![int_poly(&vars, [([1], 1), ([0], 1)])],
        terms: vec![SosPreorderTerm {
            inequalities: Vec::new(),
            squares: vec![WeightedSquare {
                weight: q(1, 1),
                polynomial: Polynomial::one(),
            }],
        }],
    };
    // (x+1)(x-2) + 1 = x^2 - x - 1, equal to -1 only in the Boolean quotient.
    assert!(
        !cert
            .verify(&-Polynomial::one(), constraints, 2, limits)
            .unwrap()
    );
    assert!(
        cert.verify_boolean_refutation(constraints, 2, limits)
            .unwrap()
    );
    assert!(
        !cert
            .verify_boolean_refutation(constraints, 1, limits)
            .unwrap()
    );
    cert.terms[0].squares.push(WeightedSquare {
        weight: q(0, 1),
        polynomial: Polynomial::one(),
    });
    assert!(
        !cert
            .verify_boolean_refutation(constraints, 2, limits)
            .unwrap()
    );
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn polynomial(
    vars: &[Symbol],
    terms: impl IntoIterator<Item = (Monomial, BigRational)>,
) -> Polynomial {
    Polynomial {
        variables: vars.to_vec(),
        terms: terms.into_iter().collect(),
    }
}

fn int_poly<const N: usize>(
    vars: &[Symbol],
    terms: impl IntoIterator<Item = ([u32; N], i64)>,
) -> Polynomial {
    polynomial(
        vars,
        terms
            .into_iter()
            .map(|(powers, coefficient)| (Monomial(Box::new(powers)), q(coefficient, 1))),
    )
}

fn indexed_moments(
    moments: impl IntoIterator<Item = BigRational>,
) -> BTreeMap<Monomial, BigRational> {
    moments
        .into_iter()
        .enumerate()
        .map(|(k, value)| (Monomial(Box::new([k as u32])), value))
        .collect()
}

fn line(polynomial: Polynomial, rule: PcRule) -> PcLine {
    PcLine { polynomial, rule }
}

fn combine(left: usize, left_scale: BigRational, right: usize, right_scale: BigRational) -> PcRule {
    PcRule::LinearCombination {
        left,
        left_scale,
        right,
        right_scale,
    }
}
