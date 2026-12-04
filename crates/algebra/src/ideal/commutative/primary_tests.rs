use super::*;
use crate::Expr;

#[test]
fn preserves_embedded_prime() {
    let x = var("x");
    let y = var("y");
    let input = ideal([pow(&x, 2), mul(&x, &y)], &[&x, &y]);
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    assert_component(
        &components,
        &ideal([x.clone()], &[&x, &y]),
        &ideal([x.clone()], &[&x, &y]),
    );
    assert_component(
        &components,
        &ideal([pow(&x, 2), y.clone()], &[&x, &y]),
        &ideal([x.clone(), y.clone()], &[&x, &y]),
    );
    assert_intersection(&input, &components);
}

#[test]
fn separates_intersecting_lines_without_embedded_components() {
    let x = var("x");
    let y = var("y");
    let ring = [&x, &y];
    let input = ideal([mul(&x, &y)], &ring);
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    for coordinate in ring {
        let prime = ideal([coordinate.clone()], &ring);
        assert_component(&components, &prime, &prime);
    }
    assert_intersection(&input, &components);
    assert!(matches!(
        zero_dimensional_primary_decomposition(&input),
        Err(CommutativeAlgebraError::NotZeroDimensional)
    ));
}

#[test]
fn separates_mixed_number_fields_and_preserves_nilpotents() {
    let x = var("x");
    let y = var("y");
    let ring = [&x, &y];
    let quadratic_x = minus(pow(&x, 2), Expr::integer(2));
    let quadratic_y = minus(pow(&y, 2), Expr::integer(3));
    let linear = minus(y.clone(), Expr::integer(1));
    let input = ideal(
        [quadratic_x.clone(), mul(&pow(&quadratic_y, 2), &linear)],
        &ring,
    );
    let components = zero_dimensional_primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    let first = ideal([quadratic_x.clone(), linear], &ring);
    assert_component(&components, &first, &first);
    assert_component(
        &components,
        &ideal([quadratic_x.clone(), pow(&quadratic_y, 2)], &ring),
        &ideal([quadratic_x, quadratic_y], &ring),
    );
    assert_intersection(&input, &components);
}

#[test]
fn retries_nonseparating_forms_even_when_coordinate_factors_are_irreducible() {
    let x = var("x");
    let y = var("y");
    let ring = [&x, &y];
    let quadratic_x = minus(pow(&x, 2), Expr::integer(2));
    let input = ideal(
        [quadratic_x.clone(), minus(pow(&y, 2), Expr::integer(2))],
        &ring,
    );
    assert!(matches!(
        zero_dimensional_primary_decomposition_with_limits(
            &input,
            PrimaryDecompositionLimits::default().with_max_separator_attempts(2),
        ),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary separator attempts",
            limit: 2
        })
    ));
    let components = zero_dimensional_primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    for relation in [
        minus(y.clone(), x.clone()),
        Expr::add([y.clone(), x.clone()]),
    ] {
        let prime = ideal([quadratic_x.clone(), relation], &ring);
        assert_component(&components, &prime, &prime);
    }
    assert_intersection(&input, &components);
}

#[test]
fn separates_function_fields_in_a_positive_dimensional_fiber() {
    let parameter = var("a");
    let x = var("x");
    let y = var("y");
    let ring = [&parameter, &x, &y];
    let quadratic_x = minus(pow(&x, 2), parameter.clone());
    let input = ideal(
        [quadratic_x.clone(), minus(pow(&y, 2), parameter.clone())],
        &ring,
    );
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    for relation in [
        minus(y.clone(), x.clone()),
        Expr::add([y.clone(), x.clone()]),
    ] {
        let prime = ideal([quadratic_x.clone(), relation], &ring);
        assert_component(&components, &prime, &prime);
    }
    assert_intersection(&input, &components);
}

#[test]
fn contracts_nonmonic_factors_without_spurious_vertical_support() {
    let parameter = var("a");
    let x = var("x");
    let ring = [&parameter, &x];
    let affine = minus(mul(&parameter, &x), Expr::integer(1));
    let linear = minus(x.clone(), parameter.clone());
    let input = ideal([mul(&pow(&affine, 2), &linear)], &ring);
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    let line = ideal([linear], &ring);
    assert_component(&components, &line, &line);
    assert_component(
        &components,
        &ideal([pow(&affine, 2)], &ring),
        &ideal([affine], &ring),
    );
    assert_intersection(&input, &components);
}

#[test]
fn certifies_saturation_exponent_before_splitting() {
    let parameter = var("a");
    let x = var("x");
    let y = var("y");
    let ring = [&parameter, &x, &y];
    let equation = minus(mul(&parameter, &x), y.clone());
    let input = ideal([equation.clone(), mul(&parameter, &y), pow(&y, 2)], &ring);
    assert!(matches!(
        primary_decomposition_with_limits(
            &input,
            PrimaryDecompositionLimits::default().with_max_saturation_exponent(1)
        ),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary saturation exponent",
            limit: 1
        })
    ));
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    let first = ideal([x.clone(), y.clone()], &ring);
    assert_component(&components, &first, &first);
    assert_component(
        &components,
        &ideal([pow(&parameter, 2), equation], &ring),
        &ideal([parameter.clone(), y.clone()], &ring),
    );
    assert_intersection(&input, &components);
}

#[test]
fn handles_zero_and_unit_ideals_and_reports_work_exhaustion() {
    let x = var("x");
    let ring = [&x];
    let unit = ideal([Expr::integer(1)], &ring);
    assert!(primary_decomposition(&unit).unwrap().is_empty());
    assert!(
        zero_dimensional_primary_decomposition(&unit)
            .unwrap()
            .is_empty()
    );
    let zero = ideal([], &ring);
    let components = primary_decomposition(&zero).unwrap();
    assert_eq!(components.len(), 1);
    assert_component(&components, &zero, &zero);
    assert!(matches!(
        zero_dimensional_primary_decomposition(&zero),
        Err(CommutativeAlgebraError::NotZeroDimensional)
    ));
    let input = ideal([pow(&x, 3)], &ring);
    assert!(matches!(
        primary_decomposition_with_limits(
            &input,
            PrimaryDecompositionLimits::default().with_max_localizations(0)
        ),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary localization stages",
            limit: 0
        })
    ));
    assert!(matches!(
        primary_decomposition_with_limits(
            &ideal([minus(pow(&x, 2), Expr::integer(2))], &ring),
            PrimaryDecompositionLimits::default().with_factorization_limits(
                MultivariateFactorizationLimits {
                    max_input_terms: 0,
                    ..Default::default()
                }
            )
        ),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary factorization input terms",
            limit: 0
        })
    ));
}

#[test]
fn removes_redundant_primary_ideals_from_vertical_splits() {
    let a = var("a");
    let x = var("x");
    let y = var("y");
    let ring = [&a, &x, &y];
    let input = ideal([mul(&a, &x), mul(&x, &y)], &ring);
    let components = primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    for prime in [
        ideal([x.clone()], &ring),
        ideal([a.clone(), y.clone()], &ring),
    ] {
        assert_component(&components, &prime, &prime);
    }
    assert_intersection(&input, &components);
}

#[test]
fn preserves_caller_symbols_across_internal_charts() {
    let x = var("\0caller");
    let y = var("symrs::primary::separator");
    let ring = [&x, &y];
    let input = ideal([minus(pow(&x, 2), Expr::integer(1)), y.clone()], &ring);
    let components = zero_dimensional_primary_decomposition(&input).unwrap();
    assert_eq!(components.len(), 2);
    for root in [-1, 1] {
        let prime = ideal([minus(x.clone(), Expr::integer(root)), y.clone()], &ring);
        assert_component(&components, &prime, &prime);
    }
}

fn assert_component(
    components: &[PrimaryComponent<PolynomialIdeal>],
    ideal: &PolynomialIdeal,
    radical: &PolynomialIdeal,
) {
    assert!(
        components
            .iter()
            .any(|component| component.primary().equals(ideal).unwrap()
                && component.associated_prime().equals(radical).unwrap())
    );
}

fn assert_intersection(input: &PolynomialIdeal, components: &[PrimaryComponent<PolynomialIdeal>]) {
    let mut intersection = components[0].primary().clone();
    for component in &components[1..] {
        intersection = intersection.intersection(component.primary()).unwrap();
    }
    assert!(intersection.equals(input).unwrap());
}

fn ideal(generators: impl IntoIterator<Item = Expr>, coordinates: &[&Expr]) -> PolynomialIdeal {
    let generators = generators
        .into_iter()
        .map(|g| Polynomial::from_expr(&g).unwrap());
    let variables = coordinates
        .iter()
        .map(|expr| Polynomial::from_expr(expr).unwrap().variables()[0].clone());
    PolynomialIdeal::new(generators, variables).unwrap()
}

fn var(name: &str) -> Expr {
    Expr::symbol(name)
}

fn pow(x: &Expr, n: u32) -> Expr {
    Expr::pow(x.clone(), n).unwrap()
}

fn mul(x: &Expr, y: &Expr) -> Expr {
    Expr::mul([x.clone(), y.clone()])
}

fn minus(x: Expr, y: Expr) -> Expr {
    Expr::add([x, Expr::mul([Expr::integer(-1), y])])
}
