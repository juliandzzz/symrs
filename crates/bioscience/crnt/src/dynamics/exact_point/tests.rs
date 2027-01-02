use super::*;
use crate::network::Reaction;

#[test]
fn complex_balance_scales_across_independent_radicals_in_one_residual() {
    for count in [8, 24, 64] {
        let mut point = BTreeMap::new();
        let mut reactions = Vec::new();
        for index in 1..=count {
            let x = format!("X{index}");
            let k = format!("k{index}");
            reactions.push(Reaction::parse(&format!("0 -> {x}"), Expr::symbol(&k)).unwrap());
            reactions.push(Reaction::parse(&format!("{x} -> 0"), Expr::integer(2)).unwrap());
            point.insert(Symbol::new(x), Expr::apply("sqrt", [Expr::integer(index)]));
            point.insert(
                Symbol::new(k),
                Expr::apply("sqrt", [Expr::integer(4 * index)]),
            );
        }
        let network = ReactionNetwork::new(reactions).unwrap();
        assert!(network.is_complex_balanced_exact(&point).unwrap());
        point.insert(Symbol::new("k1"), Expr::apply("sqrt", [Expr::integer(5)]));
        assert!(!network.is_complex_balanced_exact(&point).unwrap());
    }
}

#[test]
fn complex_balance_accepts_wide_exact_products_and_large_rationals() {
    let network = ReactionNetwork::new([
        Reaction::parse("0 -> 2X", Expr::symbol("k")).unwrap(),
        Reaction::parse("2X -> 0", Expr::integer(1)).unwrap(),
    ])
    .unwrap();
    for end in [64_u32, 1024, 4096] {
        let root = Expr::mul((1..end).map(|i| {
            let ratio = BigRational::new((i + 1).into(), i.into());
            Expr::apply("sqrt", [Expr::from_normalized_rational(ratio)])
        }));
        let point = BTreeMap::from([
            (Symbol::new("X"), root),
            (Symbol::new("k"), Expr::integer(end)),
        ]);
        assert!(network.is_complex_balanced_exact(&point).unwrap());
        let x = Pow::pow(BigRational::from_integer(3.into()), end);
        let point = BTreeMap::from([(Symbol::new("k"), &x * &x), (Symbol::new("X"), x)]);
        assert!(network.is_complex_balanced(&point).unwrap());
        assert!(matches!(
            network.is_complex_balanced_with_limits(&point, 32),
            Err(CrntError::PointValueLimit { .. })
        ));
    }
}
