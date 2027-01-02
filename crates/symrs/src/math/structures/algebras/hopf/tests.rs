use std::convert::Infallible;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_core::{Expr, Symbol};

use super::bseries::{BSeries, RungeKuttaTableau};
use super::core::{GradedConnectedHopf, HopfBudget, HopfElement};
use super::decorated::{
    DecoratedConnesKreimer, DecoratedForest, DecoratedTree, RotaBaxterTarget, birkhoff_decompose,
};
use super::rooted_trees::{
    ConnesKreimer, Forest, RootedTree, enumerate_forests, enumerate_rooted_trees,
    grossman_larson_product,
};
use super::shuffle::{ShuffleAlgebra, TensorAlgebra, Word};
use super::{HopfError, HopfLimits};

#[test]
fn cancellation_precedes_hopf_exhaustion_and_preserves_steps() {
    let mut budget = HopfBudget::new(HopfLimits::unbounded().with_max_steps(1));
    let result = symrs_core::with_timeout(std::time::Duration::ZERO, || budget.spend(2));
    assert_eq!(
        result,
        Err(HopfError::Cancelled(crate::Cancelled::timeout()))
    );
    budget.step().unwrap();
    assert_eq!(budget.step(), Err(HopfError::LimitExceeded("steps")));
}

#[test]
fn rooted_tree_and_forest_enumeration_is_canonical() {
    let limits = HopfLimits::default();
    let trees = enumerate_rooted_trees(8, limits).unwrap();
    assert_eq!(
        trees.iter().map(Vec::len).collect::<Vec<_>>(),
        [0, 1, 1, 2, 4, 9, 20, 48, 115]
    );
    let forests = enumerate_forests(7, limits).unwrap();
    for (degree, bucket) in forests.iter().enumerate() {
        assert!(bucket.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(bucket.iter().all(|forest| forest.order() == degree));
        let grown: std::collections::BTreeSet<_> = bucket
            .iter()
            .map(|forest| RootedTree::new(forest.trees().iter().cloned()))
            .collect();
        assert_eq!(grown.into_iter().collect::<Vec<_>>(), trees[degree + 1]);
    }
    let leaf = RootedTree::leaf();
    let chain = RootedTree::new([leaf.clone()]);
    let fork = RootedTree::new([leaf.clone(), leaf.clone()]);
    let asymmetric = RootedTree::new([leaf.clone(), chain.clone()]);
    assert_eq!(asymmetric, RootedTree::new([chain, leaf]));
    assert_eq!(asymmetric.tree_factorial(), 8.into());
    assert_eq!(fork.tree_factorial(), 3.into());
    assert_eq!(fork.symmetry_factor(), 2.into());
    assert_eq!(
        Forest::new([fork.clone(), fork]).symmetry_factor(),
        8.into()
    );
    assert_eq!(
        enumerate_rooted_trees(5, limits.with_max_terms(3)),
        Err(HopfError::LimitExceeded("terms"))
    );
}

#[test]
fn connes_kreimer_cuts_antipode_and_hopf_axioms() {
    let limits = HopfLimits::default();
    let hopf = ConnesKreimer::new();
    let leaf = RootedTree::leaf();
    let chain = RootedTree::new([leaf.clone()]);
    let fork = RootedTree::new([leaf.clone(), leaf.clone()]);
    let cuts = fork.admissible_cuts(limits).unwrap();
    assert_eq!(cuts.len(), 2);
    assert_eq!(
        cuts.coefficient(&(
            Forest::singleton(leaf.clone()),
            Forest::singleton(chain.clone())
        )),
        q(2, 1)
    );
    assert_eq!(
        cuts.coefficient(&(
            Forest::new([leaf.clone(), leaf.clone()]),
            Forest::singleton(leaf.clone())
        )),
        q(1, 1)
    );
    let antipode = hopf
        .antipode(&HopfElement::basis(Forest::singleton(fork.clone())), limits)
        .unwrap();
    assert_eq!(
        antipode,
        HopfElement::from_iter([
            (Forest::singleton(fork), q(-1, 1)),
            (Forest::new([chain, leaf.clone()]), q(2, 1)),
            (Forest::new([leaf.clone(), leaf.clone(), leaf]), q(-1, 1)),
        ])
    );

    let forests = enumerate_forests(4, limits).unwrap();
    for forest in forests.iter().flatten() {
        assert!(hopf.verify_coassociativity(forest, limits).unwrap());
        assert!(hopf.verify_antipode_axiom(forest, limits).unwrap());
    }
    for left in forests.iter().flatten() {
        for right in forests.iter().take(5 - left.order()).flatten() {
            assert!(
                hopf.verify_bialgebra_homomorphism(left, right, limits)
                    .unwrap()
            );
        }
    }
    let value = HopfElement::basis(forests[4][0].clone());
    let identity = |forest: &Forest, _: &mut HopfBudget| Ok(HopfElement::basis(forest.clone()));
    let inverse = |forest: &Forest, budget: &mut HopfBudget| hopf.antipode_on_basis(forest, budget);
    assert!(
        hopf.convolution(identity, inverse, &value, limits)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        hopf.antipode(&value, limits.with_max_steps(1)),
        Err(HopfError::LimitExceeded("steps"))
    );
}

#[test]
fn grossman_larson_grafting_is_dual_to_cuts() {
    let limits = HopfLimits::default();
    let forests = enumerate_forests(4, limits).unwrap();
    let hopf = ConnesKreimer::new();
    for z in forests.iter().flatten() {
        let delta = hopf
            .coproduct_basis(z, &mut HopfBudget::new(limits))
            .unwrap();
        for i in 0..=z.order() {
            for left in &forests[i] {
                for right in &forests[z.order() - i] {
                    let grafts = grossman_larson_product(left, right, limits).unwrap();
                    let cut_weight = delta.coefficient(&(left.clone(), right.clone()));
                    assert_eq!(
                        grafts.coefficient(z) * BigRational::from_integer(z.symmetry_factor()),
                        cut_weight
                            * BigRational::from_integer(
                                left.symmetry_factor() * right.symmetry_factor()
                            ),
                    );
                }
            }
        }
    }
}

#[test]
fn shuffle_and_tensor_hopf_algebras_use_dual_coproducts() {
    let limits = HopfLimits::default();
    let shuffle = ShuffleAlgebra::new(2);
    let tensor = TensorAlgebra::new(2);
    let x = Word::new(vec![0]);
    let xx = Word::new(vec![0, 0]);
    let y = Word::new(vec![1]);
    let xy = Word::new(vec![0, 1]);
    let yx = Word::new(vec![1, 0]);
    let xxy = Word::new(vec![0, 0, 1]);
    let mut budget = HopfBudget::new(limits);
    assert_eq!(
        shuffle
            .multiply_basis(&x, &x, &mut budget)
            .unwrap()
            .coefficient(&xx),
        q(2, 1)
    );
    assert_eq!(
        tensor
            .reduced_coproduct_basis(&xx, &mut budget)
            .unwrap()
            .coefficient(&(x.clone(), x.clone())),
        q(2, 1)
    );
    let reverse_split = (y.clone(), x.clone());
    assert!(
        shuffle
            .reduced_coproduct_basis(&xy, &mut budget)
            .unwrap()
            .coefficient(&reverse_split)
            .is_zero()
    );
    assert_eq!(
        tensor
            .reduced_coproduct_basis(&xy, &mut budget)
            .unwrap()
            .coefficient(&reverse_split),
        q(1, 1)
    );
    assert_eq!(
        shuffle.antipode_on_basis(&xy, &mut budget).unwrap(),
        HopfElement::basis(yx)
    );
    assert_word_hopf_axioms(&shuffle, &xxy, &x, &y, limits);
    assert_word_hopf_axioms(&tensor, &xxy, &x, &y, limits);
    assert!(
        tensor
            .antipode_on_basis(&Word::new(vec![2]), &mut budget)
            .is_err()
    );
}

#[test]
fn chen_identity_shuffle_and_log_signature_match_exact_coefficients() {
    let tensor = TensorAlgebra::new(2);
    let limits = HopfLimits::default();
    let one = BigRational::one();
    let zero = BigRational::zero();
    let x = tensor
        .segment_signature(&[one.clone(), zero.clone()], 3, limits)
        .unwrap();
    let y = tensor
        .segment_signature(&[zero.clone(), one.clone()], 3, limits)
        .unwrap();
    let xx = tensor
        .segment_signature(&[q(2, 1), zero], 3, limits)
        .unwrap();
    assert!(tensor.verify_chen_identity(&x, &x, &xx, 3, limits).unwrap());
    let mut xy = tensor.chen_product(&x, &y, 3, limits).unwrap();
    assert!(tensor.is_group_like(&xy, 3, limits).unwrap());
    assert!(!tensor.verify_chen_identity(&y, &x, &xy, 2, limits).unwrap());

    let log = tensor.log_signature(&xy, 3, limits).unwrap();
    assert_eq!(log.coefficient(&Word::new(vec![0, 1])), q(1, 2));
    assert_eq!(log.coefficient(&Word::new(vec![1, 0])), q(-1, 2));
    assert_eq!(log.coefficient(&Word::new(vec![0, 0, 1])), q(1, 12));
    assert_eq!(tensor.dynkin_projection(&log, 3, limits).unwrap(), log);

    xy.add_term(Word::new(vec![0, 1]), one);
    assert!(tensor.is_group_like(&xy, 1, limits).unwrap());
    assert!(!tensor.is_group_like(&xy, 2, limits).unwrap());
    assert!(!tensor.verify_chen_identity(&x, &y, &xy, 2, limits).unwrap());
}

#[test]
fn runge_kutta_fourth_order_conditions_and_midpoint_geometry() {
    let limits = HopfLimits::default();
    let (z, h, one) = (Expr::integer(0), er(1, 2), Expr::integer(1));
    let classic = RungeKuttaTableau::new(
        &[
            vec![z.clone(), z.clone(), z.clone(), z.clone()],
            vec![h.clone(), z.clone(), z.clone(), z.clone()],
            vec![z.clone(), h.clone(), z.clone(), z.clone()],
            vec![z.clone(), z.clone(), one.clone(), z],
        ],
        &[er(1, 6), er(1, 3), er(1, 3), er(1, 6)],
        limits,
    )
    .unwrap();
    let method = classic.b_series(5, limits).unwrap();
    let residuals = method.order_conditions(limits).unwrap();
    assert!(!residuals.is_empty());
    assert!(residuals.keys().all(|tree| tree.order() == 5));
    assert_eq!(
        classic.b_series(4, limits).unwrap(),
        BSeries::exact_flow(4, limits).unwrap()
    );

    let midpoint = RungeKuttaTableau::new(&[vec![h]], &[one], limits).unwrap();
    assert!(midpoint.symplectic_conditions(limits).unwrap().is_empty());
    let series = midpoint.b_series(6, limits).unwrap();
    assert!(series.symplectic_conditions(limits).unwrap().is_empty());
    assert!(series.reversibility_conditions(limits).unwrap().is_empty());
    let inverse = series.inverse(limits).unwrap();
    assert_eq!(inverse, series.reverse_step());
    let identity = BSeries::identity(6, limits).unwrap();
    assert_eq!(series.compose(&inverse, limits).unwrap(), identity);
    assert_eq!(inverse.compose(&series, limits).unwrap(), identity);
}

#[test]
fn gauss_legendre_order_four_in_exact_quadratic_field() {
    let limits = HopfLimits::default();
    // The positive root q of q² = 1/12 gives the standard Gauss nodes 1/2 ± q.
    let h = er(1, 2);
    let quarter = er(1, 4);
    let s = Expr::symbol("q");
    let minus_s = Expr::mul([Expr::integer(-1), s.clone()]);
    let tableau = RungeKuttaTableau::from_tableau(
        &[
            vec![
                quarter.clone(),
                Expr::add([quarter.clone(), minus_s.clone()]),
            ],
            vec![Expr::add([quarter.clone(), s.clone()]), quarter],
        ],
        &[h.clone(), h.clone()],
        &[Expr::add([h.clone(), minus_s]), Expr::add([h, s])],
        limits,
    )
    .unwrap();
    assert!(tableau.symplectic_conditions(limits).unwrap().is_empty());
    let series = tableau.b_series(4, limits).unwrap();
    assert!(series.symplectic_conditions(limits).unwrap().is_empty());
    let residuals = series.order_conditions(limits).unwrap();
    assert!(!residuals.is_empty(), "q is still a free symbol");
    let minimal = UniPolynomial::from_coefficients([q(-1, 12), q(0, 1), q(1, 1)]);
    let var = Symbol::new("q");
    for residual in residuals.values() {
        let polynomial =
            UniPolynomial::from_polynomial(&residual.to_polynomial().unwrap(), &var, 4).unwrap();
        assert!(polynomial.div_rem(&minimal).unwrap().1.is_zero());
    }
}

#[test]
fn bseries_composition_orientation_and_modified_vector_field() {
    let limits = HopfLimits::default();
    let leaf = RootedTree::leaf();
    let chain = RootedTree::new([leaf.clone()]);
    let fork = RootedTree::new([leaf.clone(), leaf.clone()]);
    let euler = BSeries::from_coefficients(3, [(leaf.clone(), Expr::integer(1))], limits).unwrap();
    let exact = BSeries::exact_flow(3, limits).unwrap();
    let generator = euler.modified_equation(limits).unwrap();
    assert_eq!(generator[&leaf].as_rational(), Some(q(1, 1)));
    assert_eq!(generator[&chain].as_rational(), Some(q(-1, 2)));
    assert_eq!(
        generator[&RootedTree::new([chain])].as_rational(),
        Some(q(1, 3))
    );
    assert_eq!(generator[&fork].as_rational(), Some(q(1, 6)));
    assert_eq!(exact.modified_equation(limits).unwrap().len(), 1);
    assert_eq!(
        exact
            .compose(&euler, limits)
            .unwrap()
            .coefficient(&fork)
            .unwrap()
            .as_rational(),
        Some(q(7, 3))
    );
    assert_eq!(
        euler
            .compose(&exact, limits)
            .unwrap()
            .coefficient(&fork)
            .unwrap()
            .as_rational(),
        Some(q(4, 3))
    );
}

#[test]
fn decorated_cuts_and_bogoliubov_pole_subtraction() {
    let limits = HopfLimits::default();
    let x = DecoratedTree::with_labels("X", []);
    let y = DecoratedTree::with_labels("Y", []);
    let child = DecoratedTree::with_labels("X", [("kernel", y.clone())]);
    let graph = DecoratedTree::with_labels("root", [("outer", child.clone())]);
    let kept = DecoratedTree::with_labels("root", [("outer", x.clone())]);
    assert_eq!(
        graph.admissible_cuts(limits).unwrap().coefficient(&(
            DecoratedForest::singleton(y.clone()),
            DecoratedForest::singleton(kept),
        )),
        q(1, 1)
    );
    let hopf = DecoratedConnesKreimer::new();
    assert!(
        hopf.verify_coassociativity(&DecoratedForest::singleton(graph), limits)
            .unwrap()
    );
    let graph = HopfElement::basis(DecoratedForest::singleton(child.clone()));
    let mut calls = std::collections::BTreeSet::new();
    let result = birkhoff_decompose(
        &hopf,
        &graph,
        &PolePart,
        |basis| {
            assert!(calls.insert(basis.clone()));
            let value = match basis.trees() {
                [tree] if tree == &x => laurent([(-1, 2), (0, 3)]),
                [tree] if tree == &y => laurent([(-1, 5), (0, 7)]),
                [tree] if tree == &child => laurent([(-2, 11), (-1, 13), (0, 17)]),
                invalid => panic!("unexpected basis request: {invalid:?}"),
            };
            Ok(value)
        },
        limits,
    )
    .unwrap();
    assert_eq!(calls.len(), 3);
    assert_eq!(result.preparation, laurent([(-2, 1), (-1, -2), (0, 17)]));
    assert_eq!(result.counterterm, laurent([(-2, -1), (-1, 2)]));
    assert_eq!(result.renormalized, laurent([(0, 17)]));
    let unit = birkhoff_decompose(
        &hopf,
        &HopfElement::basis(hopf.unit()),
        &PolePart,
        |_| panic!("the bare character must not be evaluated at the unit"),
        limits,
    )
    .unwrap();
    assert!(unit.preparation.is_empty());
    assert_eq!(unit.counterterm, HopfElement::basis(0));
    assert_eq!(unit.renormalized, HopfElement::basis(0));
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn er(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn assert_word_hopf_axioms(
    hopf: &impl GradedConnectedHopf<Basis = Word>,
    word: &Word,
    x: &Word,
    y: &Word,
    limits: HopfLimits,
) {
    assert!(hopf.verify_coassociativity(word, limits).unwrap());
    assert!(hopf.verify_antipode_axiom(word, limits).unwrap());
    assert!(hopf.verify_bialgebra_homomorphism(x, y, limits).unwrap());
}

type Laurent = HopfElement<i32>;

fn laurent(terms: impl IntoIterator<Item = (i32, i64)>) -> Laurent {
    terms
        .into_iter()
        .map(|(power, coefficient)| (power, q(coefficient, 1)))
        .collect()
}

struct PolePart;

impl RotaBaxterTarget for PolePart {
    type Value = Laurent;
    type Error = Infallible;

    fn zero(&self) -> Result<Laurent, Infallible> {
        Ok(Laurent::new())
    }

    fn one(&self) -> Result<Laurent, Infallible> {
        Ok(Laurent::basis(0))
    }

    fn add(&self, left: &Laurent, right: &Laurent) -> Result<Laurent, Infallible> {
        Ok(left
            .terms()
            .chain(right.terms())
            .map(|(&power, coefficient)| (power, coefficient.clone()))
            .collect())
    }

    fn multiply(&self, left: &Laurent, right: &Laurent) -> Result<Laurent, Infallible> {
        Ok(left
            .terms()
            .flat_map(|(i, a)| right.terms().map(move |(j, b)| (i + j, a * b)))
            .collect())
    }

    fn scale(&self, value: &Laurent, coefficient: &BigRational) -> Result<Laurent, Infallible> {
        Ok(value
            .terms()
            .map(|(&power, term)| (power, term * coefficient))
            .collect())
    }

    fn project(&self, value: &Laurent) -> Result<Laurent, Infallible> {
        Ok(value
            .terms()
            .take_while(|&(&power, _)| power < 0)
            .map(|(&power, term)| (power, term.clone()))
            .collect())
    }
}
