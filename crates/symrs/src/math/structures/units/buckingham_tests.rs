use super::*;
use symrs_core::DomainCondition;

const LENGTH: Dimension = Dimension::new([1, 0, 0, 0, 0, 0, 0]);
const SPEED: Dimension = Dimension::new([1, 0, -1, 0, 0, 0, 0]);
const VISCOSITY: Dimension = Dimension::new([-1, 1, -1, 0, 0, 0, 0]);

#[test]
fn empty_and_independent_inputs_have_no_groups() {
    assert!(buckingham_pi(&[]).unwrap().is_empty());
    let variables = [(Expr::symbol("v"), SPEED), (Expr::symbol("L"), LENGTH)];
    assert!(buckingham_pi(&variables).unwrap().is_empty());
}

#[test]
fn dimensionless_coordinates_are_independent_and_zero_powers_are_skipped() {
    let variables = [Expr::integer(0), Expr::symbol("angle")]
        .map(|variable| (variable, Dimension::dimensionless()));
    let groups = buckingham_pi(&variables).unwrap();
    assert_eq!(groups.len(), 2);
    for (index, (variable, _)) in variables.iter().enumerate() {
        let mut unit = vec![BigInt::zero(); 2];
        unit[index] = BigInt::one();
        assert!(
            groups
                .iter()
                .any(|g| g.exponents == unit && &g.expression == variable)
        );
    }
}

#[test]
fn rational_custom_equations_give_the_whole_integer_kernel() {
    let axis = Dimension::custom("A");
    let third = axis
        .checked_pow(&BigRational::new(1.into(), 3.into()))
        .unwrap();
    let variables = [
        (Expr::symbol("x"), third.checked_scale(2).unwrap()),
        (Expr::symbol("y"), third),
        (Expr::symbol("z"), third),
        (Expr::symbol("t"), Dimension::custom("B")),
    ];
    let groups = buckingham_pi(&variables).unwrap();
    assert_eq!(groups.len(), 2);
    for group in &groups {
        let v = &group.exponents;
        assert_eq!(&v[0] * 2_i32 + &v[1] + &v[2], BigInt::zero());
        assert!(v[3].is_zero());
    }
    // Projection onto (x,y) is an isomorphism: z = -2x-y. Clearing the two
    // fractional nullspace vectors independently would give determinant ±2.
    let a = &groups[0].exponents;
    let b = &groups[1].exponents;
    assert!((&a[0] * &b[1] - &a[1] * &b[0]).abs().is_one());
}

#[test]
fn basis_reduction_recovers_short_relation_between_large_powers() {
    let variables = [
        (Expr::symbol("x"), LENGTH),
        (Expr::symbol("y"), LENGTH.checked_scale(500).unwrap()),
        (Expr::symbol("z"), LENGTH.checked_scale(501).unwrap()),
    ];
    let groups = buckingham_pi(&variables).unwrap();
    assert_eq!(groups.len(), 2);
    assert!(
        groups
            .iter()
            .any(|g| g.exponents == [1, 1, -1].map(BigInt::from))
    );
}

#[test]
fn one_free_coordinate_retains_exponents_beyond_machine_size() {
    let denominator = (BigInt::one() << 160_usize) + BigInt::one();
    let root = LENGTH
        .checked_pow(&BigRational::new(BigInt::one(), denominator.clone()))
        .unwrap();
    let variables = [(Expr::symbol("x"), LENGTH), (Expr::symbol("y"), root)];
    let groups = buckingham_pi(&variables).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].exponents, [BigInt::one(), -denominator]);
}

#[test]
fn rescaling_each_dimension_preserves_the_group_across_many_custom_axes() {
    for count in [4, 16, 64] {
        let mut variables = Vec::new();
        let mut product = Dimension::dimensionless();
        for index in 1..=count {
            let base = Dimension::custom(format!("axis{index}"));
            let unit = base
                .checked_pow(&BigRational::new(1.into(), index.into()))
                .unwrap();
            product = product.checked_add(unit).unwrap();
            variables.push((Expr::symbol(format!("x{index}")), unit));
        }
        variables.push((Expr::symbol("product"), product));
        let groups = buckingham_pi(&variables).unwrap();
        let mut expected = vec![BigInt::one(); count];
        expected.push(-BigInt::one());
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].exponents, expected);
    }
}

#[test]
fn negative_powers_keep_guards_and_reject_zero_denominators() {
    let mut variables = [(Expr::symbol("v"), SPEED), (Expr::symbol("c"), SPEED)];
    let groups = buckingham_pi(&variables).unwrap();
    assert!(
        groups[0]
            .expression
            .domain_conditions()
            .contains(&DomainCondition::NonZero(Expr::symbol("c")))
    );
    variables[1].0 = Expr::integer(0);
    assert_eq!(
        buckingham_pi(&variables),
        Err(AnalysisError::Expression(
            symrs_core::ExprError::UndefinedZeroPower
        ))
    );
}

#[test]
fn expired_deadline_interrupts_analysis() {
    let variables = [(Expr::symbol("x"), LENGTH)];
    let result = symrs_core::with_timeout(std::time::Duration::ZERO, || buckingham_pi(&variables));
    assert!(matches!(result, Err(AnalysisError::Cancelled(reason)) if reason.is_timeout()));
}

#[test]
fn recovers_reynolds_mach_prandtl_squared_froude_and_strouhal() {
    let density = Dimension::new([-3, 1, 0, 0, 0, 0, 0]);
    let specific_heat = Dimension::new([2, 0, -2, 0, -1, 0, 0]);
    let conductivity = Dimension::new([1, 1, -3, 0, -1, 0, 0]);
    let gravity = Dimension::new([1, 0, -2, 0, 0, 0, 0]);
    let frequency = Dimension::new([0, 0, -1, 0, 0, 0, 0]);

    assert_group(
        [
            ("rho", density),
            ("v", SPEED),
            ("L", LENGTH),
            ("mu", VISCOSITY),
        ],
        [1, 1, 1, -1],
    );
    assert_group([("v", SPEED), ("c", SPEED)], [1, -1]);
    assert_group(
        [
            ("mu", VISCOSITY),
            ("cp", specific_heat),
            ("k", conductivity),
        ],
        [1, 1, -1],
    );
    assert_group([("v", SPEED), ("g", gravity), ("L", LENGTH)], [2, -1, -1]);
    assert_group([("f", frequency), ("L", LENGTH), ("v", SPEED)], [1, 1, -1]);
}

fn assert_group<const N: usize>(variables: [(&str, Dimension); N], powers: [i32; N]) {
    let inputs = variables.map(|(name, dimension)| (Expr::symbol(name), dimension));
    let groups = buckingham_pi(&inputs).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].exponents, powers.map(BigInt::from));
    let product = Expr::mul(
        variables
            .into_iter()
            .zip(powers)
            .map(|((name, _), power)| Expr::pow(Expr::symbol(name), power).unwrap()),
    );
    assert_eq!(groups[0].expression, product);
}
