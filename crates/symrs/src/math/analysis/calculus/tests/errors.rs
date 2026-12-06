use super::*;

#[test]
fn unknown_functions_and_invalid_arities_return_typed_errors() {
    let x = Expr::symbol("x");
    let function = Expr::apply("tan", [x.clone()]);

    let tangent_derivative =
        differentiate(&function, &Symbol::new("x")).expect("active tangent derivative");
    assert!(
        tangent_derivative
            .domain_conditions()
            .contains(&DomainCondition::NonZero(Expr::apply("cos", [x.clone()]),))
    );

    // Active trig names are lowercase. Rubi's inert pattern markers use a
    // separate inert_ prefix and are intentionally not calculus heads.
    assert!(differentiate(&Expr::apply("cot", [x.clone()]), &Symbol::new("x")).is_ok());
    assert_eq!(
        differentiate(&Expr::apply("arctan", [x.clone()]), &Symbol::new("x")),
        Err(DifferentiationError::UnsupportedFunction {
            function: "arctan".to_owned(),
        })
    );

    let too_many = Expr::apply("sin", [x.clone(), x.clone()]);
    assert_eq!(
        differentiate(&too_many, &Symbol::new("x")),
        Err(DifferentiationError::UnsupportedFunctionArity {
            function: "sin".to_owned(),
            expected: 1,
            actual: 2,
        })
    );

    let too_few = Expr::apply("log", std::iter::empty::<Expr>());
    assert_eq!(
        differentiate(&too_few, &Symbol::new("x")),
        Err(DifferentiationError::UnsupportedFunctionArity {
            function: "log".to_owned(),
            expected: 1,
            actual: 0,
        })
    );

    let malformed_inverse = Expr::apply("ArcTanh", [x.clone(), x]);
    assert_eq!(
        differentiate(&malformed_inverse, &Symbol::new("x")),
        Err(DifferentiationError::UnsupportedFunctionArity {
            function: "ArcTanh".to_owned(),
            expected: 1,
            actual: 2,
        })
    );
}
