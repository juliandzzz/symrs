use num_rational::BigRational;
use symrs_core::{Expr, Symbol};

use super::{AsymptoticsError, Result, integrals, jet, rational};

#[test]
fn stirling_coefficients_follow_from_the_logarithmic_saddle() -> Result<()> {
    let x = Symbol::new("x");
    let value = Expr::from(&x);
    // Γ(λ + 1) = λ^(λ + 1) ∫₀∞ exp(λ (log(x) - x)) dx.
    let phase = Expr::apply("log", [value.clone()]) - value;
    let one = Expr::integer(1);
    let expansion = integrals::laplace_interior(&one, &phase, &x, &one, 2)?;
    assert_eq!(
        expansion.leading_power,
        BigRational::new((-1).into(), 2.into())
    );
    assert_eq!(
        expansion.exponential_rate.as_rational(),
        Expr::integer(-1).as_rational()
    );
    for (coefficient, expected) in
        expansion
            .coefficients
            .iter()
            .zip([one, rational(1, 12), rational(1, 288)])
    {
        assert_eq!(coefficient.as_rational(), expected.as_rational());
    }
    Ok(())
}

#[test]
fn taylor_jet_does_not_ignore_a_source_domain_hole() -> Result<()> {
    let x = Symbol::new("x");
    let value = Expr::from(&x);
    let ratio = value.clone() * Expr::pow(value, -1)?;
    assert!(matches!(
        jet(&ratio, &x, &Expr::integer(0), 0),
        Err(AsymptoticsError::InvalidInput(_))
    ));
    Ok(())
}
