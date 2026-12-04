use symrs_core::ExprError;

use super::*;

#[test]
fn certifies_rational_identities_in_opaque_atoms_without_dropping_guards() -> Result<(), ExprError>
{
    let x = Expr::symbol("x");
    let exp = Expr::apply("exp", [x]);
    let binomial = &exp + 1;
    let expected = 1 - integer(1).div(&binomial)?;
    let source = exp.div(&binomial)? - &expected;
    let reduced = normalize(&source);
    assert!(reduced.is_zero(), "{reduced}");
    assert_eq!(reduced.domain_conditions(), source.domain_conditions());
    assert!(!is_zero(&(source + 1)));
    Ok(())
}

#[test]
fn generated_atoms_do_not_alias_user_symbols() -> Result<(), ExprError> {
    let exp = Expr::apply("exp", [Expr::symbol("x")]);
    let user = Expr::symbol("@continuum.atom:0");
    let source = (&exp - user).div(&(&exp + 1))?;
    assert!(!is_zero(&source));
    Ok(())
}

#[test]
fn certifies_a_symbolically_weighted_pythagorean_identity() -> Result<(), ExprError> {
    let theta = Expr::symbol("theta");
    let weight = Expr::symbol("k") * Expr::symbol("amplitude").pow_i64(2)?;
    let sin = Expr::apply("sin", [theta.clone()]);
    let cos = Expr::apply("cos", [theta]);
    assert!(is_zero(
        &(-&weight + &weight * sin.pow_i64(2)? + &weight * cos.pow_i64(2)?)
    ));
    Ok(())
}
