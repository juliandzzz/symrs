//! Invariance of number field presentations and binary forms.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;
use symrs_ant::diophantine::{ThueLimits, solve_thue, solve_thue_with_limits};
use symrs_ant::galois::galois_group;
use symrs_ant::number_field::{
    NumberField,
    class_group::class_group,
    units::{unit_group, unit_rank},
};
use symrs_ant::{AntError, Result};

fn affine(f: &[i64], a: i64, b: i64) -> Vec<BigInt> {
    let mut p = Vec::new();
    for &c in f.iter().rev() {
        let mut next = vec![BigInt::zero(); p.len() + 1];
        next[0] = c.into();
        for (i, t) in p.iter().enumerate() {
            next[i] += t * b;
            next[i + 1] += t * a;
        }
        p = next;
    }
    p
}

#[test]
fn field_invariants_and_units_follow_the_presented_generator() -> Result<()> {
    for (f, disc, signature, order) in [
        (&[-2, 0, 0, 1][..], -108, (1, 1), 6),
        (&[1; 5], 125, (0, 2), 4),
        (&[-1, -1, 0, 0, 0, 1], 2869, (1, 2), 120),
        (&[1; 7], -16807, (0, 3), 6),
    ] {
        let degree = f.len() - 1;
        for (a, b) in [(1, 0), (1, -2), (2, 0), (3, 7), (-5, 19), (17, -100_003)] {
            let input = affine(f, a, b);
            let p: Vec<_> = input
                .iter()
                .cloned()
                .map(BigRational::from_integer)
                .collect();
            let field = NumberField::from_rationals(p.clone())?;
            assert_eq!(field.degree(), degree);
            assert_eq!(*field.discriminant(), BigInt::from(disc));
            assert_eq!(field.signature(), signature);
            let norm = BigRational::new(input[0].clone(), input[degree].clone());
            assert_eq!(
                field.generator().norm()?,
                if degree % 2 == 0 { norm } else { -norm }
            );
            assert_eq!(class_group(&field)?.class_number(), BigInt::one());
            assert_eq!(unit_rank(&field), signature.0 + signature.1 - 1);
            let coeffs = [b - i64::from(degree == 3), a];
            let unit =
                field.element(coeffs.map(|x| BigRational::from_integer(x.into())).to_vec())?;
            assert!(unit.norm()?.abs().is_one());
            assert_eq!(
                field.integral_element(&field.integral_coordinates(&unit)?)?,
                unit
            );
            if degree == 3 {
                let group = unit_group(&field)?;
                assert_eq!(group.rank(), 1);
                let fundamental = &group.fundamental_units()[0];
                assert_eq!(fundamental.mul(&unit)?, field.one());
            }
            let group = galois_group(&UniPolynomial::from_coefficients(p))?;
            assert_eq!(group.order(), order);
            assert_eq!(group.is_solvable(), degree != 5);
        }
    }
    Ok(())
}

fn pairs(expected: &[(i64, i64)]) -> Vec<(BigInt, BigInt)> {
    expected
        .iter()
        .map(|&(x, y)| (x.into(), y.into()))
        .collect()
}

#[test]
fn cubic_unimodular_shears_preserve_all_solutions() -> Result<()> {
    let f = [-2, 0, 0, 1];
    for s in [1, -3, 7, 10_000] {
        let sheared = affine(&f, 1, -s);
        let mut expected = pairs(&[(-1 - s, -1), (1, 0)]);
        expected.sort_unstable();
        assert_eq!(solve_thue(&sheared, &1.into())?, expected);
    }
    // (u,v) = (2x + 3y, 3x + 5y), det = 1.
    let form = [-223, -396, -234, -46].map(BigInt::from);
    assert_eq!(solve_thue(&form, &1.into())?, pairs(&[(-2, 1), (5, -3)]));
    Ok(())
}

#[test]
fn definite_forms_need_no_units_or_norm_representatives() -> Result<()> {
    let limits = ThueLimits::unbounded()
        .with_max_unit_candidates(0)
        .with_max_norm_candidates(0);
    for (f, m, expected) in [
        ([1, 0, 0, 0, 1], 1, &[(-1, 0), (0, -1), (0, 1), (1, 0)][..]),
        ([3, 0, 2, 0, 1], 27, &[(-2, -1), (-2, 1), (2, -1), (2, 1)]),
        ([3, 0, 2, 0, 1], 6, &[(-1, -1), (-1, 1), (1, -1), (1, 1)]),
        ([-5, 0, 4, 0, -1], -2, &[(-1, -1), (-1, 1), (1, -1), (1, 1)]),
    ] {
        for s in [0, 1, -3, 7, 1_000_000] {
            let form = affine(&f, 1, -s);
            let mut actual = solve_thue_with_limits(&form, &m.into(), limits)?;
            for (x, y) in &mut actual {
                *x -= &*y * s;
            }
            actual.sort_unstable();
            assert_eq!(actual, pairs(expected));
        }
    }
    assert!(matches!(
        solve_thue(&[1, 0, 2, 0, 1].map(BigInt::from), &0.into()),
        Err(AntError::InvalidInput(_))
    ));
    Ok(())
}

#[test]
fn definite_certificates_respect_cancellation_and_candidate_limits() -> Result<()> {
    let f = [1, 0, 0, 0, 1].map(BigInt::from);
    assert!(solve_thue(&f, &(-1).into())?.is_empty());
    assert_eq!(solve_thue(&f, &0.into())?, pairs(&[(0, 0)]));
    let limits = ThueLimits::unbounded().with_max_solution_candidates(0);
    assert!(matches!(
        solve_thue_with_limits(&f, &1.into(), limits),
        Err(AntError::ResourceLimit(_))
    ));
    let cancelled =
        symrs_core::with_timeout(std::time::Duration::ZERO, || solve_thue(&f, &1.into()));
    assert!(matches!(cancelled, Err(AntError::Cancelled(_))));
    Ok(())
}

#[test]
fn real_quartics_use_both_real_roots_and_the_conjugate_pair() -> Result<()> {
    for s in [0, 1, -3, 7] {
        let form = affine(&[-2, 0, 0, 0, 1], 1, -s);
        assert_eq!(solve_thue(&form, &1.into())?, pairs(&[(-1, 0), (1, 0)]));
        let swapped = affine(&[1, 0, 0, 0, -2], 1, -s);
        let mut expected = pairs(&[(-s, -1), (s, 1)]);
        expected.sort_unstable();
        assert_eq!(solve_thue(&swapped, &1.into())?, expected);
    }
    Ok(())
}
