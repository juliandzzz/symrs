use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{Mzv, MzvError, MzvGenerator, MzvMonomial, MzvPolynomial};
use MzvGenerator::{Z2, Z3, Z5, Z7, Z9, Z35, Z37};

#[test]
fn admissibility_and_reduction_boundaries() {
    assert_eq!(Mzv::new([2, 0, 3]), Err(MzvError::ZeroIndex));
    assert_eq!(Mzv::new([3, 1]), Err(MzvError::Divergent));
    assert_eq!(Mzv::new([u32::MAX, 2]), Err(MzvError::WeightOverflow));
    assert_eq!(
        mzv([u32::MAX]).stuffle(&mzv([2])),
        Err(MzvError::WeightOverflow)
    );
    assert_eq!(mzv([]).reduce(), Ok(MzvPolynomial::one()));
    assert_eq!(
        mzv([1, 1, 7]).reduce(),
        Err(MzvError::UnsupportedReduction {
            weight: 9,
            depth: 3
        }),
    );
    assert_eq!(
        mzv([5, 6]).reduce(),
        Err(MzvError::UnsupportedReduction {
            weight: 11,
            depth: 2
        }),
    );
}

#[test]
fn zeta_two_squared_has_distinct_shuffle_and_stuffle_expansions() {
    let z2 = mzv([2]);
    assert_eq!(
        z2.shuffle(&z2).unwrap(),
        BTreeMap::from([(mzv([1, 3]), 4.into()), (mzv([2, 2]), 2.into())]),
    );
    assert_eq!(
        z2.stuffle(&z2).unwrap(),
        BTreeMap::from([(mzv([2, 2]), 2.into()), (mzv([4]), 1.into())]),
    );
    assert_eq!(
        z2.double_shuffle(&z2).unwrap(),
        BTreeMap::from([(mzv([1, 3]), 4.into()), (mzv([4]), (-1).into())]),
    );
    assert!(z2.double_shuffle(&mzv([])).unwrap().is_empty());
}

#[test]
fn shuffle_counts_use_unbounded_integers() {
    let z35 = mzv([35]);
    let multiplicities: BigInt = z35.shuffle(&z35).unwrap().into_values().sum();
    assert_eq!(
        multiplicities,
        BigInt::from(112_186_277_816_662_845_432_u128)
    );
}

#[test]
fn classical_reductions_use_ascending_indices() {
    assert_eq!(mzv([1, 2]).reduce().unwrap(), MzvPolynomial::generator(Z3));
    assert_eq!(mzv([1, 3]).reduce().unwrap(), term([Z2, Z2], 1, 10));
    assert_eq!(mzv([2, 2]).reduce().unwrap(), term([Z2, Z2], 3, 10));

    // Euler: descending ζ(3,2) = 3 ζ(2)ζ(3) − 11 ζ(5)/2.
    let mut expected = term([Z2, Z3], 3, 1);
    expected.add_term(MzvMonomial::from_factors([Z5]), rational(-11, 2));
    assert_eq!(mzv([2, 3]).reduce().unwrap(), expected);
    assert_eq!(mzv([3, 5]).reduce().unwrap(), MzvPolynomial::generator(Z35));
    assert_eq!(mzv([3, 7]).reduce().unwrap(), MzvPolynomial::generator(Z37));
}

#[test]
fn even_zeta_uses_eulers_formula_beyond_the_reduction_table() {
    assert_eq!(mzv([6]).reduce().unwrap(), term([Z2; 3], 8, 35));
    assert_eq!(mzv([8]).reduce().unwrap(), term([Z2; 4], 24, 175));
    assert_eq!(mzv([10]).reduce().unwrap(), term([Z2; 5], 32, 385));
    assert_eq!(
        mzv([12]).reduce().unwrap(),
        term([Z2; 6], 691 * 46_656, 638_512_875),
    );
    assert_eq!(
        MzvPolynomial::even_zeta(0),
        Err(MzvError::InvalidEvenWeight(0))
    );
    assert_eq!(
        MzvPolynomial::even_zeta(9),
        Err(MzvError::InvalidEvenWeight(9))
    );
}

#[test]
fn every_supported_low_weight_value_agrees_with_an_independent_period_sum() {
    let scale = BigInt::from(10).pow(75);
    let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(45));
    let mut halves = BTreeMap::new();
    let generators = [
        (Z2, [2].as_slice()),
        (Z3, [3].as_slice()),
        (Z5, [5].as_slice()),
        (Z7, [7].as_slice()),
        (Z9, [9].as_slice()),
        (Z35, [3, 5].as_slice()),
        (Z37, [3, 7].as_slice()),
    ]
    .map(|(generator, indices)| (generator, period(indices, &scale, &mut halves)));

    let mut check = |indices: &[u32]| {
        let value = mzv(indices.to_vec());
        let polynomial = value.reduce().unwrap();
        let mut reduced = BigRational::zero();
        for (monomial, coefficient) in polynomial.terms() {
            assert_eq!(monomial.weight(), u64::from(value.weight()));
            let term = generators
                .iter()
                .fold(coefficient.clone(), |acc, (generator, value)| {
                    acc * value.pow(i32::try_from(monomial.exponent(*generator)).unwrap())
                });
            reduced += term;
        }
        let direct = period(indices, &scale, &mut halves);
        assert!(
            (reduced - direct).abs() < tolerance,
            "wrong reduction of {indices:?}"
        );
    };

    for weight in 2..=8 {
        visit_admissible(weight, &mut Vec::new(), &mut check);
    }
    for weight in 9..=10 {
        check(&[weight]);
        for first in 1..weight - 1 {
            check(&[first, weight - first]);
        }
    }
}

fn mzv(indices: impl Into<Vec<u32>>) -> Mzv {
    Mzv::new(indices).unwrap()
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn term<const N: usize>(generators: [MzvGenerator; N], p: i64, q: i64) -> MzvPolynomial {
    let mut result = MzvPolynomial::zero();
    result.add_term(MzvMonomial::from_factors(generators), rational(p, q));
    result
}

fn visit_admissible(weight: u32, prefix: &mut Vec<u32>, check: &mut impl FnMut(&[u32])) {
    prefix.push(weight);
    check(prefix);
    prefix.pop();
    for first in 1..weight - 1 {
        prefix.push(first);
        visit_admissible(weight - first, prefix, check);
        prefix.pop();
    }
}

fn period(
    indices: &[u32],
    scale: &BigInt,
    halves: &mut BTreeMap<Vec<bool>, BigInt>,
) -> BigRational {
    let mut word = Vec::new();
    for &index in indices {
        word.push(true);
        word.extend((1..index).map(|_| false));
    }
    // Split the path at 1/2. Reflect the upper half to turn both factors
    // into power series with the exponentially decaying factor 2⁻ⁿ.
    let mut sum = BigInt::zero();
    for cut in 0..=word.len() {
        let (prefix, suffix) = word.split_at(cut);
        let reflected: Vec<_> = suffix.iter().rev().map(|&bit| !bit).collect();
        let low = halves
            .entry(prefix.to_vec())
            .or_insert_with_key(|w| half_period(w, scale))
            .clone();
        let high = halves
            .entry(reflected)
            .or_insert_with_key(|w| half_period(w, scale));
        sum += low * &*high;
    }
    BigRational::new(sum, scale * scale)
}

fn half_period(word: &[bool], scale: &BigInt) -> BigInt {
    if word.is_empty() {
        return scale.clone();
    }
    let mut indices = Vec::new();
    let mut exponent = 0;
    for &bit in word {
        if bit && exponent > 0 {
            indices.push(exponent);
            exponent = 0;
        }
        exponent += 1;
    }
    let mut partials = vec![BigInt::zero(); indices.len() + 1];
    partials[0] = scale.clone();
    let mut sum = BigInt::zero();
    // The omitted tail is bounded by Σ_(n>256) n^8 / 2^n; fixed-point
    // truncation at 75 decimal places also leaves margin for 45-place checks.
    for n in 1..=256_usize {
        let denominator = BigInt::from(n);
        sum += (&partials[indices.len()] / denominator.pow(exponent)) >> n;
        for j in (0..indices.len()).rev() {
            let increment = &partials[j] / denominator.pow(indices[j]);
            partials[j + 1] += increment;
        }
    }
    sum
}
