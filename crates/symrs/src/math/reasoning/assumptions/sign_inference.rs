use num_rational::BigRational;
use std::collections::HashSet;

use crate::expr::{Expr, ExprView};
use crate::math::numeric_predicates::{
    PredicateDecision, exact_sign_mask as exact_algebraic_sign_mask, integer_power_sign_mask,
    is_real_expression, multiply_sign_masks, rational_power_sign_mask, sum_sign_masks,
};

use super::equality::{disequality_pair, intersects};
use super::{
    ALL_SIGNS, Assumptions, MAX_SIGN_INFERENCE_DEPTH, NEGATIVE, NONNEGATIVE, NONPOSITIVE, NONZERO,
    POSITIVE, Predicate, ZERO,
};

impl Assumptions {
    pub(super) fn decide_sign(&self, expression: &Expr, accepted_signs: u8) -> PredicateDecision {
        let signs = self.sign_mask(&self.equality_class(expression));
        if signs == 0 {
            PredicateDecision::Unknown
        } else if signs & !accepted_signs == 0 {
            PredicateDecision::True
        } else if signs & accepted_signs == 0 {
            PredicateDecision::False
        } else {
            PredicateDecision::Unknown
        }
    }

    pub(super) fn sign_mask(&self, class: &[Expr]) -> u8 {
        let mut visiting = class.iter().cloned().collect::<HashSet<_>>();
        self.sign_mask_in_class(class, &mut visiting, 0, true)
    }

    fn sign_mask_for_expression(
        &self,
        expression: &Expr,
        visiting: &mut HashSet<Expr>,
        depth: usize,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH {
            return ALL_SIGNS;
        }
        let class = self.equality_class(expression);
        if class.iter().any(|member| visiting.contains(member)) {
            return self.sign_mask_in_class(&class, visiting, depth, false);
        }
        let inserted = class
            .iter()
            .filter(|member| visiting.insert((*member).clone()))
            .cloned()
            .collect::<Vec<_>>();
        let signs = self.sign_mask_in_class(&class, visiting, depth + 1, true);
        for member in inserted {
            visiting.remove(&member);
        }
        signs
    }

    fn sign_mask_in_class(
        &self,
        class: &[Expr],
        visiting: &mut HashSet<Expr>,
        depth: usize,
        infer_structure: bool,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH {
            return ALL_SIGNS;
        }
        let zero_class = self.equality_class(&Expr::integer(0));
        let mut signs = ALL_SIGNS;
        if intersects(class, &zero_class) {
            signs &= ZERO;
        }
        for (predicate, truth) in &self.facts {
            match predicate {
                Predicate::Positive(expression)
                | Predicate::NonNegative(expression)
                | Predicate::Negative(expression)
                | Predicate::NonPositive(expression)
                    if class.iter().any(|member| member == expression) =>
                {
                    signs &= sign_constraint(predicate, *truth);
                }
                _ => {}
            }
            if let Some((first, second)) = disequality_pair(predicate, *truth) {
                let first_class = self.equality_class(first);
                let second_class = self.equality_class(second);
                if (intersects(class, &first_class) && intersects(&zero_class, &second_class))
                    || (intersects(class, &second_class) && intersects(&zero_class, &first_class))
                {
                    signs &= NONZERO;
                }
            }
        }
        for member in class {
            signs &= exact_algebraic_sign_mask(member);
            if infer_structure {
                signs &= self.structural_sign_mask(member, visiting, depth + 1);
                signs &= self.trigonometric_interval_sign_mask(member);
            }
        }
        signs
    }

    fn structural_sign_mask(
        &self,
        expression: &Expr,
        visiting: &mut HashSet<Expr>,
        depth: usize,
    ) -> u8 {
        if depth > MAX_SIGN_INFERENCE_DEPTH || !is_real_expression(expression) {
            return ALL_SIGNS;
        }
        match expression.view() {
            ExprView::Add(terms) => sum_sign_masks(
                terms
                    .iter()
                    .map(|term| self.sign_mask_for_expression(term, visiting, depth + 1)),
            ),
            ExprView::Mul(factors) => factors.iter().fold(POSITIVE, |signs, factor| {
                multiply_sign_masks(
                    signs,
                    self.sign_mask_for_expression(factor, visiting, depth + 1),
                )
            }),
            ExprView::Pow { base, exponent } => integer_power_sign_mask(
                self.sign_mask_for_expression(base, visiting, depth + 1),
                exponent,
            ),
            ExprView::RationalPow { base, exponent } => rational_power_sign_mask(
                self.sign_mask_for_expression(base, visiting, depth + 1),
                exponent,
            ),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sinh" | "Sinh" | "tanh" | "Tanh", [argument]) => {
                    self.sign_mask_for_expression(argument, visiting, depth + 1)
                }
                ("sqrt" | "Sqrt", [argument]) => {
                    let base_signs = self.sign_mask_for_expression(argument, visiting, depth + 1);
                    if is_nonnegative_signs(base_signs) {
                        rational_power_sign_mask(base_signs, &BigRational::new(1.into(), 2.into()))
                    } else {
                        ALL_SIGNS
                    }
                }
                ("principal_power" | "real_power", [base, exponent]) => {
                    if let Some(exp) = exponent.as_rational() {
                        let base_signs = self.sign_mask_for_expression(base, visiting, depth + 1);
                        if is_nonnegative_signs(base_signs) {
                            rational_power_sign_mask(base_signs, exp)
                        } else {
                            ALL_SIGNS
                        }
                    } else {
                        ALL_SIGNS
                    }
                }
                _ => ALL_SIGNS,
            },
            ExprView::Rational(_) | ExprView::Symbol(_) => ALL_SIGNS,
        }
    }

    fn trigonometric_interval_sign_mask(&self, expression: &Expr) -> u8 {
        if !is_real_expression(expression) {
            return ALL_SIGNS;
        }
        let ExprView::Function { function, args } = expression.view() else {
            return ALL_SIGNS;
        };
        let [argument] = args else {
            return ALL_SIGNS;
        };
        let name = function.name();
        if !["sin", "Sin", "cos", "Cos", "tan", "Tan"].contains(&name) {
            return ALL_SIGNS;
        }

        let pi = Expr::apply("Pi", []);
        let half_pi = Expr::mul([
            Expr::rational(1, 2).expect("one half is rational"),
            pi.clone(),
        ]);
        let three_half_pi = Expr::mul([
            Expr::rational(3, 2).expect("three halves is rational"),
            pi.clone(),
        ]);
        let negative_argument = Expr::mul([Expr::integer(-1), argument.clone()]);
        let pi_minus_argument =
            Expr::add([pi.clone(), Expr::mul([Expr::integer(-1), argument.clone()])]);
        let pi_plus_argument = Expr::add([pi.clone(), argument.clone()]);
        let half_pi_minus_argument = Expr::add([
            half_pi.clone(),
            Expr::mul([Expr::integer(-1), argument.clone()]),
        ]);
        let half_pi_plus_argument = Expr::add([half_pi.clone(), argument.clone()]);
        let argument_minus_half_pi = Expr::add([
            argument.clone(),
            Expr::mul([Expr::integer(-1), half_pi.clone()]),
        ]);
        let three_half_pi_minus_argument = Expr::add([
            three_half_pi,
            Expr::mul([Expr::integer(-1), argument.clone()]),
        ]);

        let argument_signs = self.direct_fact_sign_mask(argument);
        let negative_argument_signs = self.direct_fact_sign_mask(&negative_argument);
        let mut signs = ALL_SIGNS;
        match name {
            "sin" | "Sin" => {
                let upper = self.direct_fact_sign_mask(&pi_minus_argument);
                if is_nonnegative_signs(argument_signs) && is_nonnegative_signs(upper) {
                    signs &= if argument_signs == POSITIVE && upper == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let upper = self.direct_fact_sign_mask(&pi_plus_argument);
                if is_nonnegative_signs(negative_argument_signs) && is_nonnegative_signs(upper) {
                    signs &= if negative_argument_signs == POSITIVE && upper == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            "cos" | "Cos" => {
                let left = self.direct_fact_sign_mask(&half_pi_minus_argument);
                let right = self.direct_fact_sign_mask(&half_pi_plus_argument);
                if is_nonnegative_signs(left) && is_nonnegative_signs(right) {
                    signs &= if left == POSITIVE && right == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let left = self.direct_fact_sign_mask(&argument_minus_half_pi);
                let right = self.direct_fact_sign_mask(&three_half_pi_minus_argument);
                if is_nonnegative_signs(left) && is_nonnegative_signs(right) {
                    signs &= if left == POSITIVE && right == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            "tan" | "Tan" => {
                let upper = self.direct_fact_sign_mask(&half_pi_minus_argument);
                if is_nonnegative_signs(argument_signs) && upper == POSITIVE {
                    signs &= if argument_signs == POSITIVE {
                        POSITIVE
                    } else {
                        NONNEGATIVE
                    };
                }
                let upper = self.direct_fact_sign_mask(&half_pi_plus_argument);
                if is_nonnegative_signs(negative_argument_signs) && upper == POSITIVE {
                    signs &= if negative_argument_signs == POSITIVE {
                        NEGATIVE
                    } else {
                        NEGATIVE | ZERO
                    };
                }
            }
            _ => {}
        }
        signs
    }

    fn direct_fact_sign_mask(&self, expression: &Expr) -> u8 {
        let class = self.equality_class(expression);
        self.sign_mask_in_class(&class, &mut HashSet::new(), 0, false)
    }
}

fn sign_constraint(predicate: &Predicate, truth: bool) -> u8 {
    match (predicate, truth) {
        (Predicate::Positive(_), true) | (Predicate::NonPositive(_), false) => POSITIVE,
        (Predicate::Positive(_), false) | (Predicate::NonPositive(_), true) => NONPOSITIVE,
        (Predicate::NonNegative(_), true) | (Predicate::Negative(_), false) => NONNEGATIVE,
        (Predicate::NonNegative(_), false) | (Predicate::Negative(_), true) => NEGATIVE,
        _ => ALL_SIGNS,
    }
}

fn is_nonnegative_signs(signs: u8) -> bool {
    signs != 0 && signs & !NONNEGATIVE == 0
}
