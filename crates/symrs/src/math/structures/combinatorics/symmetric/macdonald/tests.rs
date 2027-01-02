use num_traits::One;

use super::*;

#[test]
fn macdonald_degree_two_has_the_known_reduced_coefficient() {
    let q = variable("q");
    let t = variable("t");
    let one = RationalFunction::one();
    let expected = one
        .add(&q)
        .unwrap()
        .mul(&one.sub(&t).unwrap())
        .unwrap()
        .div(&one.sub(&q.mul(&t).unwrap()).unwrap())
        .unwrap();
    let polynomial = macdonald_p(&[2]).unwrap();
    assert_eq!(polynomial.coefficient(&[2]), Some(&one));
    assert_eq!(polynomial.coefficient(&[1, 1]), Some(&expected));
    assert_eq!(polynomial.terms().len(), 2);
}

#[test]
fn hall_littlewood_degree_three_matches_one_row_generating_function_and_pieri() {
    // The coefficient of z³ in ∏ᵢ (1−t xᵢ z)/(1−xᵢ z), divided by 1−t.
    let one = RationalFunction::one();
    let t = variable("t");
    let step = one.sub(&t).unwrap();
    let row = hall_littlewood_p(&[3]).unwrap();
    assert_eq!(row.coefficient(&[3]), Some(&one));
    assert_eq!(row.coefficient(&[2, 1]), Some(&step));
    assert_eq!(row.coefficient(&[1, 1, 1]), Some(&step.pow(2).unwrap()));
    assert_eq!(row.terms().len(), 3);

    // P₂ P₁ = P₃ + P₂₁. In monomials m₂P₁ contributes no m₁₁₁,
    // while m₁₁P₁ contributes 3m₁₁₁.
    let hook = hall_littlewood_p(&[2, 1]).unwrap();
    let expected = step
        .mul(&RationalFunction::from_rational(ratio(3, 1)))
        .unwrap()
        .sub(&step.pow(2).unwrap())
        .unwrap();
    assert_eq!(hook.coefficient(&[1, 1, 1]), Some(&expected));
    assert_eq!(hook.terms().len(), 2);
}

#[test]
fn macdonald_parameter_lines_match_the_classical_bases_symbolically() {
    let q = Symbol::new("q");
    let t = Symbol::new("t");
    let diagonal = HashMap::from([(q.clone(), variable("t"))]);
    let horizontal = HashMap::from([(t, RationalFunction::one())]);
    let vertical = HashMap::from([(q, RationalFunction::one())]);
    for degree in 0..=5 {
        for partition in integer_partitions(degree).unwrap() {
            let polynomial = macdonald_p(&partition).unwrap();
            let conjugate: Vec<_> = (1..=partition.first().copied().unwrap_or(0))
                .map(|column| partition.iter().take_while(|&&row| row >= column).count())
                .collect();
            for (line, basis, index) in [
                (&diagonal, SymmetricBasis::Schur, partition.as_slice()),
                (&horizontal, SymmetricBasis::Monomial, partition.as_slice()),
                (&vertical, SymmetricBasis::Elementary, conjugate.as_slice()),
            ] {
                let actual = polynomial
                    .terms()
                    .filter_map(|(term, coefficient)| {
                        let value = coefficient.substitute(line).unwrap();
                        (!value.is_zero()).then(|| (term.to_vec(), value))
                    })
                    .collect::<BTreeMap<_, _>>();
                let monomials = classical(basis, index);
                let expected = monomials
                    .terms()
                    .map(|(term, value)| {
                        (
                            term.to_vec(),
                            RationalFunction::from_rational(value.clone()),
                        )
                    })
                    .collect();
                assert_eq!(actual, expected, "{partition:?} in {basis:?}");
            }
        }
    }
}

#[test]
fn macdonald_specializes_after_cancellation_and_does_not_choose_a_path() {
    let one = BigRational::one();
    let zero = BigRational::zero();
    let polynomial = macdonald_p(&[2, 1]).unwrap();
    assert_eq!(
        polynomial.evaluate(&zero, &zero).unwrap(),
        classical(SymmetricBasis::Schur, &[2, 1])
    );
    let hall = hall_littlewood_p(&[2, 1]).unwrap();
    let t = ratio(2, 3);
    assert_eq!(
        polynomial.evaluate(&zero, &t).unwrap(),
        hall.evaluate(&one, &t).unwrap()
    );

    let polynomial = macdonald_p(&[2]).unwrap();
    assert_eq!(
        polynomial.evaluate(&one, &one),
        Err(MacdonaldError::UndefinedSpecialization(vec![1, 1]))
    );
    assert_eq!(
        polynomial.evaluate(&ratio(2, 1), &ratio(1, 2)),
        Err(MacdonaldError::UndefinedSpecialization(vec![1, 1]))
    );
    let invalid = BigRational::new_raw(BigInt::one(), BigInt::zero());
    assert_eq!(
        polynomial.evaluate(&zero, &invalid),
        Err(MacdonaldError::InvalidParameter("t"))
    );
}

#[test]
fn macdonald_polynomials_are_orthogonal_for_the_exact_power_sum_scalar_product() {
    let q = ratio(1, 3);
    let t = ratio(2, 5);
    let vectors = integer_partitions(4)
        .unwrap()
        .iter()
        .map(|partition| {
            macdonald_p(partition)
                .unwrap()
                .evaluate(&q, &t)
                .unwrap()
                .convert(SymmetricBasis::PowerSum)
                .unwrap()
        })
        .collect::<Vec<_>>();
    for (i, vector) in vectors.iter().enumerate() {
        for (j, other) in vectors[..=i].iter().enumerate() {
            let product = vector
                .terms()
                .map(|(partition, value)| {
                    let mut weight = BigRational::one();
                    let mut multiplicity = 0;
                    let mut previous = 0;
                    for &part in partition {
                        multiplicity = if previous == part {
                            multiplicity + 1
                        } else {
                            1
                        };
                        previous = part;
                        let exponent = i32::try_from(part).unwrap();
                        weight *= BigRational::from_integer(BigInt::from(part * multiplicity))
                            * ((BigRational::one() - q.pow(exponent))
                                / (BigRational::one() - t.pow(exponent)));
                    }
                    weight * value * other.coefficient(partition)
                })
                .sum::<BigRational>();
            assert_eq!(product.is_zero(), i != j, "indices {i} and {j}");
        }
    }
}

#[test]
fn macdonald_monic_support_is_bounded_by_dominance_and_degree() {
    assert_eq!(macdonald_p(&[4, 1, 1]).unwrap().coefficient(&[3, 3]), None);
    let column = [1; MAX_MACDONALD_DEGREE];
    let monic = macdonald_p(&column).unwrap();
    assert_eq!(monic.terms().len(), 1);
    assert_eq!(monic.coefficient(&column), Some(&RationalFunction::one()));
    assert_eq!(
        macdonald_p(&[]).unwrap().coefficient(&[]),
        Some(&RationalFunction::one())
    );
    for invalid in [&[1, 2][..], &[0], &[2, 0]] {
        assert_eq!(macdonald_p(invalid), Err(MacdonaldError::InvalidPartition));
    }
    for too_large in [&[MAX_MACDONALD_DEGREE + 1][..], &[usize::MAX, usize::MAX]] {
        assert_eq!(
            macdonald_p(too_large),
            Err(MacdonaldError::DegreeLimitExceeded)
        );
    }
}

#[test]
fn macdonald_top_degree_one_row_matches_the_q_binomial_formula() {
    let q = ratio(1, 3);
    let t = ratio(2, 5);
    let degree = MAX_MACDONALD_DEGREE;
    let one = BigRational::one();
    let mut factors = vec![one.clone()];
    for index in 0..degree {
        let exponent = i32::try_from(index).unwrap();
        // (t;q)_r / (q;q)_r is the coefficient of z^r in the
        // one-variable generating factor (t z;q)_∞ / (z;q)_∞.
        factors
            .push(&factors[index] * (&one - &t * q.pow(exponent)) / (&one - q.pow(exponent + 1)));
    }
    let polynomial = macdonald_p(&[degree]).unwrap().evaluate(&q, &t).unwrap();
    for partition in integer_partitions(degree).unwrap() {
        let expected = partition
            .iter()
            .fold(one.clone(), |acc, &part| acc * &factors[part])
            / &factors[degree];
        assert_eq!(
            polynomial.coefficient(&partition),
            expected,
            "{partition:?}"
        );
    }
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn classical(basis: SymmetricBasis, partition: &[usize]) -> SymmetricFunction {
    SymmetricFunction::basis_element(basis, partition)
        .unwrap()
        .convert(SymmetricBasis::Monomial)
        .unwrap()
}
