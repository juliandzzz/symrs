use std::collections::{BTreeSet, HashMap};

use symrs_algebra::RationalFunction;
use symrs_core::{Expr, ExprView, substitute};
use symrs_hep::{Dimension, Dimensions, DiracChain, DiracSum, DiracTerm, TensorExpr};

pub(crate) fn symbolic_dimensions() -> Dimensions {
    Dimensions::symbolic()
}

pub(crate) fn symbolic_d() -> Dimension {
    Dimension::symbolic("d")
}

pub(crate) fn rational_eq(left: &Expr, right: &Expr) -> bool {
    let left = RationalFunction::from_expr_algebraic(left).expect("left side is rational");
    let right = RationalFunction::from_expr_algebraic(right).expect("right side is rational");
    left.sub(&right).expect("rational subtraction").is_zero()
}

pub(crate) fn assert_rational_eq(left: &Expr, right: &Expr) {
    assert!(
        rational_eq(left, right),
        "expected algebraic equality: {left} != {right}"
    );
}

pub(crate) fn abstract_dots(expression: &Expr) -> Expr {
    let mut dots = BTreeSet::new();
    expression.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view()
            && function.name() == "dot"
            && args.len() == 2
        {
            dots.insert(node.clone());
        }
    });
    let mut replacements: HashMap<Expr, Expr> = HashMap::new();
    for (position, node) in dots.into_iter().enumerate() {
        replacements.insert(node, Expr::symbol(format!("q{position}")));
    }
    substitute(expression, &replacements).expect("dot substitution")
}

pub(crate) fn contraction_sum(coefficient: Expr, chain: DiracChain) -> DiracSum {
    DiracSum::from_term(DiracTerm::new(coefficient, TensorExpr::one(), chain))
}
