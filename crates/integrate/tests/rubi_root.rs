use symrs::{RationalFunction, math::parse_mathematica};
use symrs_core::{Expr, Symbol};
use symrs_integrate::{IntegrateLimits, IntegrateOptions, integrate_rubi_ir};

#[test]
fn authored_root_rules_translate_quartics_at_the_certified_rational_root() {
    const SOURCE: &str =
        "1 Algebraic functions/1.3 Polynomial products/1.3.2 u (a+b x+c x^2+d x^3+e x^4)^p.m";
    let x = Symbol::new("x");
    let options = IntegrateOptions::default()
        .with_limits(IntegrateLimits::default().with_match_states(500_000))
        .with_trace(true);

    // The shifts are 1 and 1/2. Certify the unit-Jacobian change of variable
    // at the first recursive step, independently of the downstream primitive.
    for (line, integrand, translated) in [
        (42, "1/(1-2 x+4 x^2-3 x^3+x^4)", "1/(1+x+x^2+x^3+x^4)"),
        (
            50,
            "1/(-1+4 x-8 x^3+3 x^4)",
            "1/(3/16-x/2-15 x^2/2-2 x^3+3 x^4)",
        ),
    ] {
        let integrand = parse_mathematica(integrand).unwrap();
        let result = integrate_rubi_ir(&integrand, &x, options);
        let mut steps = result.trace().unwrap().steps();
        let root_step = steps.next().expect("Root rule application");
        assert_eq!(root_step.rule_id(), format!("{SOURCE}:{line}"));
        assert_eq!(root_step.depth(), 0);

        let recursive = steps
            .next()
            .expect("recursive integration after translation");
        assert_eq!(recursive.depth(), 1);
        let expected = parse_mathematica(translated).unwrap();
        let difference = Expr::add([
            recursive.input().clone(),
            Expr::mul([Expr::integer(-1), expected]),
        ]);
        let residual = RationalFunction::from_expr_algebraic(&difference).unwrap();
        assert!(
            residual.numerator().is_zero(),
            "{SOURCE}:{line}: {difference}"
        );
    }
}
