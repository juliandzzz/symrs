use num_rational::BigRational;

use super::*;
use crate::padic::{PadicField, PadicLimits, PadicValuation};

#[test]
fn integer_powers_recover_precision_from_the_shared_input() {
    let field = PadicField::new(5).unwrap();
    let input = field.residue_ball(&2.into(), -2, 4).unwrap();
    let expected = BigRational::new(BigInt::from(25_u32).pow(5), 32.into());
    let result = input.pow(-5, 6).unwrap();
    assert_eq!(result, field.approximate_rational(&expected, 5).unwrap());
    assert_eq!(result.precision(), Some(15));
    let zero_ball = field.residue_ball(&0.into(), -2, 0).unwrap();
    assert_eq!(
        zero_ball.pow(3, 5).unwrap().valuation(),
        PadicValuation::AtLeast(-6)
    );
    assert!(matches!(
        zero_ball.pow(-1, 5),
        Err(AntError::InvalidInput(_))
    ));
    assert_eq!(
        zero_ball.pow(0, 7).unwrap(),
        field.residue_ball(&1.into(), 0, 7).unwrap()
    );
    let dyadic = PadicField::new(2).unwrap();
    let odd = dyadic.residue_ball(&1.into(), 0, 1).unwrap();
    assert_eq!(
        odd.pow(2, 6).unwrap(),
        dyadic.residue_ball(&1.into(), 0, 3).unwrap()
    );
    assert_eq!(
        odd.pow(-2, 0).unwrap().valuation(),
        PadicValuation::AtLeast(0)
    );
}

#[test]
fn square_root_uses_a_certified_branch_with_prime_dependent_precision() {
    let field = PadicField::new(5).unwrap();
    let square = field.residue_ball(&4.into(), -2, 6).unwrap();
    assert_eq!(
        square.sqrt().unwrap(),
        field.residue_ball(&2.into(), -1, 6).unwrap()
    );
    let dyadic = PadicField::new(2).unwrap();
    let square = dyadic.residue_ball(&9.into(), 0, 8).unwrap();
    let root = square.sqrt().unwrap();
    assert_eq!(root, dyadic.residue_ball(&(-3).into(), 0, 7).unwrap());
    assert_eq!(root.pow(2, 8).unwrap(), square);
    let exact_zero = dyadic
        .approximate_rational(&BigRational::zero(), 8)
        .unwrap();
    assert_eq!(
        exact_zero.sqrt().unwrap().valuation(),
        PadicValuation::Infinity
    );
}

#[test]
fn square_root_separates_uncertainty_from_certified_nonsquares() {
    let dyadic = PadicField::new(2).unwrap();
    let unresolved_unit = dyadic.residue_ball(&1.into(), 0, 2).unwrap();
    let unresolved_zero = dyadic.residue_ball(&0.into(), 0, 10).unwrap();
    let nonsquare = dyadic.residue_ball(&5.into(), 0, 3).unwrap();
    assert_eq!(
        unresolved_unit.sqrt(),
        Err(AntError::InvalidInput(
            "2-adic square root requires three unit digits"
        ))
    );
    assert_eq!(
        unresolved_zero.sqrt(),
        Err(AntError::InvalidInput(
            "insufficient precision to decide p-adic square root"
        ))
    );
    assert_eq!(
        nonsquare.sqrt(),
        Err(AntError::InvalidInput(
            "2-adic square-root unit must be 1 modulo 8"
        ))
    );
    let field = PadicField::new(5).unwrap();
    for (unit, offset) in [(2, 0), (1, -3)] {
        assert!(matches!(
            field.residue_ball(&unit.into(), offset, 6).unwrap().sqrt(),
            Err(AntError::InvalidInput(_))
        ));
    }
}

#[test]
fn exponential_and_logarithm_match_direct_residues() {
    let field = PadicField::new(5).unwrap();
    let five = field.residue_ball(&1.into(), 1, 3).unwrap();
    assert_eq!(
        five.exp(4).unwrap(),
        field.residue_ball(&456.into(), 0, 4).unwrap()
    );
    let six = field.residue_ball(&6.into(), 0, 4).unwrap();
    assert_eq!(
        six.log().unwrap(),
        field.residue_ball(&555.into(), 0, 4).unwrap()
    );
    let dyadic = PadicField::new(2).unwrap();
    let four = dyadic.residue_ball(&1.into(), 2, 4).unwrap();
    assert_eq!(
        four.exp(6).unwrap(),
        dyadic.residue_ball(&13.into(), 0, 6).unwrap()
    );
    let expected = dyadic.residue_ball(&(-4).into(), 0, 6).unwrap();
    for signed_unit in [5, -5] {
        assert_eq!(
            dyadic
                .residue_ball(&signed_unit.into(), 0, 6)
                .unwrap()
                .log()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn constant_results_preserve_requested_precision() {
    let field = PadicField::with_limits(5, PadicLimits::default().with_max_digits(4097)).unwrap();
    let zero = field.approximate_rational(&BigRational::zero(), 0).unwrap();
    let expected = field.residue_ball(&1.into(), 0, 4097).unwrap();
    assert_eq!(zero.pow(0, 4097).unwrap(), expected);
    assert_eq!(zero.exp(4097).unwrap(), expected);
    assert_eq!(
        zero.pow(0, u32::MAX).unwrap().precision(),
        Some(i64::from(u32::MAX))
    );
}

#[test]
fn series_propagate_cancellation() {
    let field = PadicField::new(5).unwrap();
    let five = field.residue_ball(&1.into(), 1, 8).unwrap();
    let six = field.residue_ball(&6.into(), 0, 8).unwrap();
    symrs_core::with_timeout(std::time::Duration::ZERO, || {
        let cancelled = AntError::Cancelled(symrs_core::Cancelled::timeout());
        assert_eq!(five.exp(8), Err(cancelled.clone()));
        assert_eq!(six.log(), Err(cancelled));
    });
}

#[test]
fn series_respect_convergence_and_do_not_create_precision() {
    let field = PadicField::new(3).unwrap();
    let x = field.residue_ball(&7.into(), 1, 7).unwrap();
    assert_eq!(x.exp(8).unwrap().log().unwrap(), x);
    assert!(matches!(x.exp(9), Err(AntError::InvalidInput(_))));
    assert!(matches!(x.exp(4097), Err(AntError::InvalidInput(_))));
    assert!(matches!(x.log(), Err(AntError::InvalidInput(_))));
    let identity = field.residue_ball(&1.into(), 0, 6).unwrap();
    assert_eq!(
        identity.log().unwrap().valuation(),
        PadicValuation::AtLeast(6)
    );
    let zero = field.approximate_rational(&BigRational::zero(), 0).unwrap();
    assert_eq!(zero.exp(6).unwrap(), identity);
    let dyadic = PadicField::new(2).unwrap();
    let odd = dyadic.residue_ball(&1.into(), 0, 1).unwrap();
    assert_eq!(odd.log().unwrap().valuation(), PadicValuation::AtLeast(2));
    let unknown_whether_in_domain = dyadic.residue_ball(&0.into(), 0, 1).unwrap();
    assert!(matches!(
        unknown_whether_in_domain.exp(1),
        Err(AntError::InvalidInput(_))
    ));
    let in_domain = dyadic.residue_ball(&0.into(), 0, 2).unwrap();
    assert_eq!(
        in_domain.exp(2).unwrap(),
        dyadic.residue_ball(&1.into(), 0, 2).unwrap()
    );
}
