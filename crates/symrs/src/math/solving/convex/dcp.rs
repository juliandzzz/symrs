//! Compositional disciplined-convex-programming certificates.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

use super::{ConvexError, ConvexLimits};
use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Curvature {
    Constant,
    Affine,
    Convex,
    Concave,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Monotonicity {
    Constant,
    Nondecreasing,
    Nonincreasing,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sign {
    Zero,
    Nonnegative,
    Nonpositive,
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DcpAnalysis {
    pub curvature: Curvature,
    pub sign: Sign,
    /// One direction per declared coordinate, with the other coordinates fixed.
    pub monotonicity: Vec<Monotonicity>,
}

/// Certifies curvature and coordinatewise monotonicity by DCP composition.
/// `Unknown` indicates a failed certificate, not a proof of nonconvexity.
/// Logarithms and rational powers are interpreted on their real domains.
pub fn analyze_dcp(
    expression: &Expr,
    variables: &[Symbol],
    limits: ConvexLimits,
) -> Result<DcpAnalysis, ConvexError> {
    limits.coordinates(variables.len(), variables.iter().cloned())?;
    limits.expression(expression, variables)?;
    let mut intrinsic = BTreeSet::new();
    let result = super::fold_expression(expression, |node, children| {
        analyze(node, variables, &mut intrinsic, children)
    })?;
    if expression
        .subexprs()
        .flat_map(Expr::domain_conditions)
        .any(|guard| !intrinsic.contains(guard))
    {
        return Ok(DcpAnalysis::constant_direction(
            Curvature::Unknown,
            Sign::Unknown,
            variables.len(),
            Monotonicity::Unknown,
        ));
    }
    Ok(result)
}

fn analyze(
    expression: &Expr,
    variables: &[Symbol],
    intrinsic: &mut BTreeSet<DomainCondition>,
    mut children: std::vec::Drain<'_, DcpAnalysis>,
) -> Result<DcpAnalysis, ConvexError> {
    use {Curvature as C, Monotonicity as M, Sign as S};
    Ok(match expression.view() {
        ExprView::Rational(r) => DcpAnalysis::constant_direction(
            C::Constant,
            if r.is_zero() {
                S::Zero
            } else if r.is_positive() {
                S::Nonnegative
            } else {
                S::Nonpositive
            },
            variables.len(),
            M::Constant,
        ),
        ExprView::Symbol(symbol) => DcpAnalysis {
            curvature: C::Affine,
            sign: S::Unknown,
            monotonicity: variables
                .iter()
                .map(|v| {
                    if v == symbol {
                        M::Nondecreasing
                    } else {
                        M::Constant
                    }
                })
                .collect(),
        },
        ExprView::Add(_) => children.fold(
            DcpAnalysis::constant_direction(C::Constant, S::Zero, variables.len(), M::Constant),
            DcpAnalysis::add,
        ),
        ExprView::Mul(factors) => {
            let mut coefficient = BigRational::one();
            let mut nonlinear = None;
            for (factor, analysis) in factors.iter().zip(children) {
                if let Some(q) = factor.as_rational() {
                    coefficient *= q;
                } else if nonlinear.is_some() {
                    return Ok(DcpAnalysis::constant_direction(
                        C::Unknown,
                        S::Unknown,
                        variables.len(),
                        M::Unknown,
                    ));
                } else {
                    nonlinear = Some(analysis);
                }
            }
            let Some(result) = nonlinear else {
                let sign = if coefficient.is_zero() {
                    S::Zero
                } else if coefficient.is_positive() {
                    S::Nonnegative
                } else {
                    S::Nonpositive
                };
                return Ok(DcpAnalysis::constant_direction(
                    C::Constant,
                    sign,
                    variables.len(),
                    M::Constant,
                ));
            };
            if coefficient.is_negative() {
                result.negated()
            } else {
                result
            }
        }
        ExprView::Pow { exponent, .. } => {
            let input = children.next().expect("power has a base");
            power(input, &BigRational::from_integer(exponent.clone()))
        }
        ExprView::RationalPow { base, exponent } => {
            intrinsic.extend(
                Expr::pow_rational(base.without_conditions(), exponent.clone())?
                    .domain_conditions()
                    .iter()
                    .cloned(),
            );
            let input = children.next().expect("power has a base");
            power(input, exponent)
        }
        ExprView::Function {
            function,
            args: [argument],
        } => {
            let input = children.next().expect("unary function has an argument");
            match function.name() {
                "exp" | "Exp" => input.compose(C::Convex, M::Nondecreasing, S::Nonnegative),
                "log" | "Log" => {
                    intrinsic.insert(DomainCondition::predicate(
                        REAL_POSITIVE_DOMAIN_PREDICATE,
                        [argument.without_conditions()],
                    ));
                    input.compose(C::Concave, M::Nondecreasing, S::Unknown)
                }
                "abs" | "Abs" => {
                    let direction = input.sign.magnitude_direction();
                    input.compose(C::Convex, direction, S::Nonnegative)
                }
                "sqrt" | "Sqrt" => input.compose(C::Concave, M::Nondecreasing, S::Nonnegative),
                _ => DcpAnalysis::constant_direction(
                    C::Unknown,
                    S::Unknown,
                    variables.len(),
                    M::Unknown,
                ),
            }
        }
        _ => DcpAnalysis::constant_direction(C::Unknown, S::Unknown, variables.len(), M::Unknown),
    })
}

fn power(input: DcpAnalysis, exponent: &BigRational) -> DcpAnalysis {
    use {Curvature as C, Monotonicity as M, Sign as S};
    if exponent.is_positive() {
        if (exponent.denom() % 2u8).is_zero() {
            let curvature = if exponent > &BigRational::one() {
                C::Convex
            } else {
                C::Concave
            };
            return input.compose(curvature, M::Nondecreasing, S::Nonnegative);
        }
        if exponent > &BigRational::one() && (exponent.numer() % 2u8).is_zero() {
            let direction = input.sign.magnitude_direction();
            return input.compose(C::Convex, direction, S::Nonnegative);
        }
        if exponent > &BigRational::one() && input.sign == S::Nonnegative {
            return input.compose(C::Convex, M::Nondecreasing, S::Nonnegative);
        }
        if exponent < &BigRational::one() && input.sign == S::Nonnegative {
            return input.compose(C::Concave, M::Nondecreasing, S::Nonnegative);
        }
    }
    DcpAnalysis::constant_direction(C::Unknown, S::Unknown, input.monotonicity.len(), M::Unknown)
}

impl DcpAnalysis {
    fn constant_direction(
        curvature: Curvature,
        sign: Sign,
        length: usize,
        direction: Monotonicity,
    ) -> Self {
        Self {
            curvature,
            sign,
            monotonicity: vec![direction; length],
        }
    }

    fn add(self, rhs: Self) -> Self {
        use {Curvature as C, Monotonicity as M, Sign as S};
        let curvature = match (self.curvature, rhs.curvature) {
            (C::Constant, curvature) | (curvature, C::Constant) => curvature,
            (C::Affine, curvature) | (curvature, C::Affine) => curvature,
            (a, b) if a == b => a,
            _ => C::Unknown,
        };
        let sign = match (self.sign, rhs.sign) {
            (S::Zero, sign) | (sign, S::Zero) => sign,
            (a, b) if a == b => a,
            _ => S::Unknown,
        };
        let monotonicity = self
            .monotonicity
            .into_iter()
            .zip(rhs.monotonicity)
            .map(|(a, b)| match (a, b) {
                (M::Constant, direction) | (direction, M::Constant) => direction,
                (a, b) if a == b => a,
                _ => M::Unknown,
            })
            .collect();
        Self {
            curvature,
            sign,
            monotonicity,
        }
    }

    fn negated(self) -> Self {
        use {Curvature as C, Sign as S};
        Self {
            curvature: match self.curvature {
                C::Convex => C::Concave,
                C::Concave => C::Convex,
                other => other,
            },
            sign: match self.sign {
                S::Nonnegative => S::Nonpositive,
                S::Nonpositive => S::Nonnegative,
                other => other,
            },
            monotonicity: self
                .monotonicity
                .into_iter()
                .map(Monotonicity::reversed)
                .collect(),
        }
    }

    fn compose(self, outer: Curvature, direction: Monotonicity, sign: Sign) -> Self {
        use {Curvature as C, Monotonicity as M};
        let curvature = match (outer, direction, self.curvature) {
            (_, _, C::Constant) => C::Constant,
            (outer, _, C::Affine) => outer,
            (C::Convex, M::Nondecreasing, C::Convex)
            | (C::Convex, M::Nonincreasing, C::Concave) => C::Convex,
            (C::Concave, M::Nondecreasing, C::Concave)
            | (C::Concave, M::Nonincreasing, C::Convex) => C::Concave,
            _ => C::Unknown,
        };
        let monotonicity = self
            .monotonicity
            .into_iter()
            .map(|input| match (direction, input) {
                (_, M::Constant) | (M::Constant, _) => M::Constant,
                (M::Nondecreasing, input) => input,
                (M::Nonincreasing, input) => input.reversed(),
                _ => M::Unknown,
            })
            .collect();
        Self {
            curvature,
            sign,
            monotonicity,
        }
    }
}

impl Monotonicity {
    fn reversed(self) -> Self {
        match self {
            Self::Nondecreasing => Self::Nonincreasing,
            Self::Nonincreasing => Self::Nondecreasing,
            other => other,
        }
    }
}

impl Sign {
    fn magnitude_direction(self) -> Monotonicity {
        match self {
            Self::Zero => Monotonicity::Constant,
            Self::Nonnegative => Monotonicity::Nondecreasing,
            Self::Nonpositive => Monotonicity::Nonincreasing,
            Self::Unknown => Monotonicity::Unknown,
        }
    }
}
