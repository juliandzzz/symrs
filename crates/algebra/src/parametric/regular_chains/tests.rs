use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::Zero;

use super::{
    RegularChain, RegularChainError, regular_gcd, triangularize, triangularize_with_inequations,
};
use crate::{Expr, Polynomial, PolynomialIdeal, Symbol};

#[test]
fn twisted_cubic_in_an_order_distinct_from_the_ambient_ring() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let variables = ["z", "y", "x", "unused"].map(Symbol::new);
    let input = [&x * &y - &z, &x * &x - &y, &y * &y - &x * &z].map(p);
    let chains = certified(&input, &variables);
    assert_eq!(chains.len(), 1);
    let chain = &chains[0];
    assert!(chain.inequations().is_empty());
    let main: Vec<_> = chain
        .equations()
        .iter()
        .map(|p| chain.main_variable(p).unwrap().name())
        .collect();
    assert_eq!(main, ["y", "z"]);
    let unused_axis = p(&x + &z) - p(z);
    assert_eq!(chain.main_variable(&unused_axis), Some(&variables[2]));
    assert_eq!(chain.main_variable(&Polynomial::one()), None);
}

#[test]
fn cylinders_keep_both_singular_intersections() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let variables = ["x", "z", "y"].map(Symbol::new);
    let input = [&x * &x + &y * &y - 25, &z * &z + &y * &y - 25].map(p);
    let chains = certified(&input, &variables);
    assert_eq!(chains.len(), 2);
    for point in [[3, -3, 4], [-4, -4, 3], [0, 0, 5], [0, 0, -5]] {
        let chain = at(&chains, &variables, point);
        assert_eq!(chain.equations().len(), if point[0] == 0 { 3 } else { 2 });
    }
    let open = at(&chains, &variables, [3, 3, 4]);
    assert!(open.inequations().contains(&p(2 * x)));
    assert!(open.inequations().contains(&p(2 * z)));
    assert!(open.inequations().contains(&p(&y * &y - 25)));
}

#[test]
fn affine_plane_and_line_have_different_dimensions_and_no_double_counted_origin() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let variables = ["z", "y", "x"].map(Symbol::new);
    let chains = certified(&[p(&x * y), p(x * z)], &variables);
    assert_eq!(chains.len(), 2);
    assert_eq!(at(&chains, &variables, [0, 0, 0]).equations().len(), 1);
    assert_eq!(at(&chains, &variables, [0, 0, 12]).equations().len(), 2);
    assert_eq!(at(&chains, &variables, [2, 1, 0]).equations().len(), 1);
}

#[test]
fn zero_divisor_initial_splits_the_lower_chain_before_lifting() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    let variables = ["x", "a", "b"].map(Symbol::new);
    let input = [&a * x + b, &a * (&a - 1)].map(p);
    let chains = certified(&input, &variables);
    let open = at(&chains, &variables, [-3, 1, 3]);
    assert!(open.inequations().contains(&p(a.clone())));
    assert!(open.equations().contains(&p(a - 1)));
    let closed = at(&chains, &variables, [37, 0, 0]);
    assert!(
        closed
            .equations()
            .iter()
            .all(|e| closed.main_variable(e) != Some(&variables[0]))
    );
}

#[test]
fn multiple_roots_can_coalesce_and_then_be_excluded_by_a_pole() {
    let [x, a] = ["x", "a"].map(Expr::symbol);
    let variables = ["x", "a"].map(Symbol::new);
    let input = [(&x - &a).pow_i64(2).unwrap() * (&x + 1), &a * &a - 1].map(p);
    let chains = certified(&input, &variables);
    let singular = at(&chains, &variables, [-1, -1]);
    assert!(
        singular
            .equations()
            .iter()
            .all(|e| e.terms().all(|(m, _)| m.iter().all(|&d| d <= 1)))
    );
    let pole = p(&x + 1);
    let filtered =
        triangularize_with_inequations(&input, std::slice::from_ref(&pole), &variables).unwrap();
    assert_eq!(filtered.len(), 1);
    let only = at(&filtered, &variables, [1, 1]);
    assert!(only.inequations().contains(&pole));
    assert!(
        ideal(only.equations(), &variables)
            .equals(&ideal(&[p(x - 1), p(a - 1)], &variables))
            .unwrap()
    );
}

#[test]
fn guards_reject_an_identically_zero_free_fibre_and_inconsistent_constraints() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    let variables = ["x", "a", "b"].map(Symbol::new);
    let q = p(&a * &x + &b);
    let guards = [q.clone(), p(&x - 1)];
    let chains = triangularize_with_inequations(&[], &guards, &variables).unwrap();
    for point in [[2, 0, 1], [4, 1, 2]] {
        at(&chains, &variables, point);
    }
    for point in [[2, 0, 0], [1, 1, 1], [2, 1, -2]] {
        assert!(chains.iter().all(|c| !accepts(c, &variables, point)));
    }
    assert!(
        triangularize_with_inequations(&[q], &guards, &variables)
            .unwrap()
            .is_empty()
    );
    assert!(
        triangularize_with_inequations(&[p(a), p(b)], &guards, &variables)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn initial_and_separant_keep_rational_units_and_reduction_uses_the_chain_order() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let order = ["x", "y"].map(Symbol::new);
    let input = [&x * &x + &y, &y + 3].map(p);
    let chains = triangularize(&input, &order).unwrap();
    let chain = &chains[0];
    let half = Expr::rational(1, 2).unwrap();
    let f = p(&half * &y * &x * &x + 2 * &x + &y);
    assert_eq!(chain.initial(&f).unwrap(), p(&half * &y));
    assert_eq!(chain.separant(&f).unwrap(), p(&x * &y + 2));
    assert_eq!(chain.initial(&p(half.clone())).unwrap(), p(half.clone()));
    assert!(chain.separant(&p(half)).unwrap().is_zero());
    let cubic = p(x.pow_i64(3).unwrap() + &y);
    assert_eq!(chain.pseudo_remainder(&cubic).unwrap(), p(3 * &x - 3));
    let scaled = triangularize(&[p(&y * &x + 1)], &order).unwrap();
    assert_eq!(
        scaled[0].pseudo_remainder(&p(&x * &x)).unwrap(),
        Polynomial::one()
    );
}

#[test]
fn regular_gcd_refines_reducible_coefficients_at_every_degree_jump() {
    let [x, a] = ["x", "a"].map(Expr::symbol);
    let variable = Symbol::new("x");
    let parameters = [Symbol::new("a")];
    let left = p(&x * &x * &x - &x);
    let right = p(&x * &x - &a);
    let input = p(&a * (&a - 1) * (&a - 2));
    let chains = triangularize(&[input], &parameters).unwrap();
    let gcds = regular_gcd(&left, &right, &variable, &chains[0]).unwrap();
    assert_eq!(gcds.len(), 3);
    for (point, expected) in [(0, p(x.clone())), (1, right), (2, Polynomial::one())] {
        let matches: Vec<_> = gcds
            .iter()
            .filter(|(base, _)| accepts(base, &parameters, [point]))
            .collect();
        assert_eq!(matches.len(), 1);
        let (base, gcd) = matches[0];
        let ring = [variable.clone(), parameters[0].clone()];
        let base_ideal = ideal(base.equations(), &ring);
        let actual = base_ideal
            .sum(&ideal(std::slice::from_ref(gcd), &ring))
            .unwrap();
        let expected = base_ideal.sum(&ideal(&[expected], &ring)).unwrap();
        assert!(actual.equals(&expected).unwrap());
    }
}

#[test]
fn regular_gcd_preserves_a_zero_zero_fibre() {
    let [x, a] = ["x", "a"].map(Expr::symbol);
    let order = ["x", "a"].map(Symbol::new);
    let chains = triangularize(&[], &order).unwrap();
    let gcds = regular_gcd(&p(&a * &x), &p(&a * &x * &x), &order[0], &chains[0]).unwrap();
    assert_eq!(gcds.len(), 2);
    for (base, gcd) in gcds {
        if accepts(&base, &order[1..], [0]) {
            assert!(gcd.is_zero());
        } else {
            assert_eq!(gcd, p(x.clone()));
        }
    }
}

#[test]
fn sparse_degree_beyond_dense_workspace_and_its_ramified_origin() {
    let [x, a] = ["x", "a"].map(Expr::symbol);
    let order = ["x", "a"].map(Symbol::new);
    let input = p(x.pow_i64(4_000_000_000).unwrap() - &a);
    let chains = triangularize(std::slice::from_ref(&input), &order).unwrap();
    assert_eq!(chains.len(), 2);
    let [open] = at(&chains, &order, [1, 1]).equations() else {
        panic!("expected a single cover equation")
    };
    assert!(open == &input || open == &-input);
    assert_eq!(at(&chains, &order, [0, 0]).equations(), &[p(a), p(x)]);
}

#[test]
fn iterated_double_cover_preserves_only_the_open_and_ramified_strata() {
    const LEVELS: usize = 32;
    let names: Vec<_> = (0..=LEVELS).map(|i| format!("t{i}")).collect();
    let variables: Vec<_> = names.iter().map(Symbol::new).collect();
    let inputs: Vec<_> = names
        .windows(2)
        .map(|pair| p(Expr::symbol(&pair[0]).pow_i64(2).unwrap() - Expr::symbol(&pair[1])))
        .collect();
    let chains = triangularize(&inputs, &variables).unwrap();
    assert_eq!(chains.len(), 2);
    assert_eq!(
        at(&chains, &variables, [1; LEVELS + 1]).equations().len(),
        LEVELS
    );
    assert_eq!(
        at(&chains, &variables, [0; LEVELS + 1]).equations().len(),
        LEVELS + 1
    );
}

#[test]
fn ring_contract_constants_and_cancellation() {
    let x = Symbol::new("x");
    let order = std::slice::from_ref(&x);
    let poly = p(Expr::symbol("x"));
    assert_eq!(triangularize(&[Polynomial::zero()], &[]).unwrap().len(), 1);
    assert!(
        triangularize(&[Polynomial::one()], order)
            .unwrap()
            .is_empty()
    );
    assert!(
        triangularize_with_inequations(&[], &[Polynomial::zero()], order)
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        triangularize(&[], &[x.clone(), x.clone()]),
        Err(RegularChainError::DuplicateVariable(_))
    ));
    assert!(matches!(
        triangularize(std::slice::from_ref(&poly), &[]),
        Err(RegularChainError::MissingVariable(_))
    ));
    let chains = triangularize(std::slice::from_ref(&poly), order).unwrap();
    assert!(matches!(
        regular_gcd(&poly, &poly, &x, &chains[0]),
        Err(RegularChainError::NotIndeterminate(_))
    ));
    let mut invalid = poly;
    invalid.variables.clear();
    assert!(matches!(
        triangularize(&[invalid], order),
        Err(RegularChainError::InvalidPolynomial)
    ));
    let timed = symrs_core::with_timeout(std::time::Duration::ZERO, || triangularize(&[], order));
    assert!(matches!(timed, Err(RegularChainError::Cancelled(_))));
}

fn p(e: Expr) -> Polynomial {
    Polynomial::from_expr(&e).unwrap()
}

fn accepts<const N: usize>(chain: &RegularChain, variables: &[Symbol], point: [i64; N]) -> bool {
    let values: HashMap<_, _> = variables
        .iter()
        .cloned()
        .zip(point.map(BigInt::from))
        .collect();
    let zero = |p: &Polynomial| p.evaluate(&values).unwrap().is_zero();
    chain.equations().iter().all(zero) && chain.inequations().iter().all(|q| !zero(q))
}

fn at<'a, const N: usize>(
    chains: &'a [RegularChain],
    variables: &[Symbol],
    point: [i64; N],
) -> &'a RegularChain {
    let mut hits = chains.iter().filter(|c| accepts(c, variables, point));
    let found = hits.next().expect("missing point");
    assert!(hits.next().is_none(), "overlap at {point:?}");
    found
}

fn ideal(equations: &[Polynomial], variables: &[Symbol]) -> PolynomialIdeal {
    PolynomialIdeal::new(equations.iter().cloned(), variables.iter().cloned()).unwrap()
}

fn product(guards: &[Polynomial]) -> Polynomial {
    guards
        .iter()
        .try_fold(Polynomial::one(), |p, g| p.mul(g))
        .unwrap()
}

// Independent ideal computations check the full constructible sets over the
// algebraic closure, not just a grid of rational witnesses.
fn certified(input: &[Polynomial], variables: &[Symbol]) -> Vec<RegularChain> {
    let chains = triangularize(input, variables).unwrap();
    for (index, chain) in chains.iter().enumerate() {
        let mut prefix = ideal(&[], variables);
        let mut prior = variables.len();
        for equation in chain.equations() {
            let x = chain.main_variable(equation).unwrap();
            let position = variables.iter().position(|v| v == x).unwrap();
            assert!(position < prior);
            prior = position;
            let initial = chain.initial(equation).unwrap();
            let separant = chain.separant(equation).unwrap();
            for guard in [&initial, &separant] {
                if !guard.variables().is_empty() {
                    assert!(chain.inequations().contains(guard));
                }
            }
            assert!(prefix.saturate(&initial).unwrap().equals(&prefix).unwrap());
            let lifted = prefix
                .sum(&ideal(std::slice::from_ref(equation), variables))
                .unwrap();
            prefix = lifted.saturate(&initial).unwrap();
            assert!(prefix.saturate(&separant).unwrap().equals(&prefix).unwrap());
        }
        let guards = product(chain.inequations());
        assert!(!prefix.is_unit_ideal());
        assert!(prefix.saturate(&guards).unwrap().equals(&prefix).unwrap());
        assert!(input.iter().all(|f| prefix.contains(f).unwrap()));
        assert!(
            input
                .iter()
                .all(|f| chain.pseudo_remainder(f).unwrap().is_zero())
        );
        for other in &chains[..index] {
            let common = prefix.sum(&ideal(other.equations(), variables)).unwrap();
            let both = guards.mul(&product(other.inequations())).unwrap();
            assert!(common.saturate(&both).unwrap().is_unit_ideal());
        }
    }
    check_coverage(&ideal(input, variables), &Polynomial::one(), &chains);
    chains
}

// The complement of V(T) intersect D(H) is V(H) union all D(t), t in T.
fn check_coverage(input: &PolynomialIdeal, open: &Polynomial, chains: &[RegularChain]) {
    if input.saturate(open).unwrap().is_unit_ideal() {
        return;
    }
    let (chain, tail) = chains.split_first().expect("uncovered locus");
    for equation in chain.equations() {
        check_coverage(input, &open.mul(equation).unwrap(), tail);
    }
    if !chain.inequations().is_empty() {
        let closed = ideal(&[product(chain.inequations())], input.variables());
        check_coverage(&input.sum(&closed).unwrap(), open, tail);
    }
}
