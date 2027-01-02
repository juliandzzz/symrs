//! Moment equations for abstract polynomial Markov jump processes.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::{Polynomial, PolynomialError};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, free_symbols};
use thiserror::Error;

use super::{ClosureError, binomial, subindices, zero_high_cumulant};

const MAX_DIMENSION: u32 = 32;
const MAX_PROPENSITY_NODES: u32 = 256;
const MAX_PROPENSITY_DEGREE: u32 = 32;
const MAX_PROPENSITY_TERMS: u32 = 256;
const MAX_ROW_PRODUCTS: u32 = 4_096;

/// Failure to construct a polynomial process or derive its moment RHS.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum CmeError {
    #[error("duplicate state coordinate {state:?}")]
    DuplicateState { state: Symbol },
    #[error("jump {channel} has dimension {actual}, expected {expected}")]
    JumpDimension {
        channel: usize,
        actual: usize,
        expected: usize,
    },
    #[error("moment powers have dimension {actual}, expected {expected}")]
    MomentDimension { actual: usize, expected: usize },
    #[error("jump {channel} has a domain restriction depending on state {state:?}")]
    StateDependentGuard { channel: usize, state: Symbol },
    #[error("jump {channel} propensity: {source}")]
    Propensity {
        channel: usize,
        #[source]
        source: PolynomialError,
    },
    #[error("{resource} exceeds the limit of {limit}")]
    Limit { resource: &'static str, limit: u32 },
    #[error("generator monomial exponent does not fit in u32")]
    ExponentOverflow,
    #[error(transparent)]
    Closure(#[from] ClosureError),
}

/// Integer jumps with propensities polynomial over the rationals in the state
/// coordinates and any external parameter symbols.
///
/// On the nonnegative integer lattice, the caller must ensure every propensity
/// is real and nonnegative and vanishes wherever its jump would exit the lattice.
/// The constructor checks algebraic representation and shape, not these process
/// assumptions. Parameter-only domain restrictions are kept on the RHS.
#[derive(Clone, Debug)]
pub struct PolynomialJumpProcess {
    dimension: usize,
    jumps: Vec<ProjectedJump>,
    parameter_conditions: Vec<DomainCondition>,
}

impl PolynomialJumpProcess {
    /// Projects `(displacement, propensity)` pairs, with displacement coordinates
    /// in the given state order. Symbols outside `states` are parameters.
    ///
    /// # Errors
    /// Duplicate states, mismatched jump dimensions, state-dependent domain
    /// conditions, nonpolynomial values or a projection beyond the work limits
    /// are rejected. The bounds are 32 state coordinates, 256 syntax nodes and
    /// degree 32 per propensity, and 256 terms in its conservative expansion
    /// bound.
    pub fn new(states: &[Symbol], jumps: &[(Vec<BigInt>, Expr)]) -> Result<Self, CmeError> {
        let positions = state_positions(states)?;
        let mut projected = Vec::new();
        let mut parameter_conditions = Vec::new();
        for (channel, (displacement, propensity)) in jumps.iter().enumerate() {
            if displacement.len() != states.len() {
                return Err(CmeError::JumpDimension {
                    channel,
                    actual: displacement.len(),
                    expected: states.len(),
                });
            }
            check_conditions(propensity, &positions, channel)?;
            let terms = project_propensity(propensity, &positions, channel)?;
            parameter_conditions.extend(propensity.domain_conditions().iter().cloned());
            if !terms.is_empty() && displacement.iter().any(|change| !change.is_zero()) {
                projected.push(ProjectedJump {
                    displacement: displacement.clone(),
                    terms,
                });
            }
        }
        Ok(Self {
            dimension: states.len(),
            jumps: projected,
            parameter_conditions,
        })
    }

    /// Estimates the time derivative of the raw moment with the given powers
    /// under the zero-high-cumulant ansatz of `retained_order` (two for Gaussian).
    ///
    /// First forms the exact jump-generator action on the monomial, then takes
    /// a formal expectation assuming the required moments and the generator
    /// identity exist. Higher moments are replaced by the closure ansatz, not
    /// exact identities for the original process. The lookup is in state order
    /// and is only called for nonzero retained multiindices.
    ///
    /// # Errors
    /// Wrong moment dimension, generator exponent overflow, exceeded work limits,
    /// or missing retained moments.
    /// At most 4,096 generator term products are formed before cancellation.
    pub fn closed_moment_rhs(
        &self,
        powers: &[u32],
        retained_order: u32,
        mut raw_moment: impl FnMut(&[u32]) -> Option<Expr>,
    ) -> Result<Expr, CmeError> {
        if powers.len() != self.dimension {
            return Err(CmeError::MomentDimension {
                actual: powers.len(),
                expected: self.dimension,
            });
        }
        let row = self.generator_row(powers)?;
        let mut supplied: BTreeMap<Vec<u32>, Expr> = BTreeMap::new();
        let mut lookup = |index: &[u32]| {
            if let Some(value) = supplied.get(index) {
                return Some(value.clone());
            }
            raw_moment(index).inspect(|value| {
                supplied.insert(index.to_vec(), value.clone());
            })
        };
        let mut contributions = Vec::new();
        for (index, coefficients) in row {
            let coefficient = Expr::add(coefficients);
            if coefficient.is_zero() {
                continue;
            }
            let moment = zero_high_cumulant(&index, retained_order, &mut lookup)?;
            contributions.push(Expr::mul([coefficient, moment.estimate().clone()]));
        }
        Ok(Expr::add(contributions).with_conditions(self.parameter_conditions.iter().cloned()))
    }

    fn generator_row(&self, powers: &[u32]) -> Result<BTreeMap<Vec<u32>, Vec<Expr>>, CmeError> {
        let mut row = BTreeMap::<_, Vec<_>>::new();
        let mut remaining = u64::from(MAX_ROW_PRODUCTS);
        for channel in &self.jumps {
            let bounds = powers
                .iter()
                .zip(&channel.displacement)
                .map(|(&power, jump)| if jump.is_zero() { 0 } else { power })
                .collect::<Vec<_>>();
            charge_row_products(&bounds, channel.terms.len(), &mut remaining)?;
            for drop in subindices(&bounds, bounds.iter().sum()).skip(1) {
                let factor = translation_coefficient(powers, &channel.displacement, &drop);
                for term in &channel.terms {
                    let index = powers
                        .iter()
                        .zip(&drop)
                        .zip(&term.powers)
                        .map(|((&power, &drop), &offset)| {
                            (power - drop)
                                .checked_add(offset)
                                .ok_or(CmeError::ExponentOverflow)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    row.entry(index)
                        .or_default()
                        .push(Expr::mul([factor.clone(), term.coefficient.clone()]));
                }
            }
        }
        Ok(row)
    }
}

#[derive(Clone, Debug)]
struct ProjectedJump {
    displacement: Vec<BigInt>,
    terms: Vec<PropensityTerm>,
}

#[derive(Clone, Debug)]
struct PropensityTerm {
    powers: Vec<u32>,
    coefficient: Expr,
}

fn state_positions(states: &[Symbol]) -> Result<BTreeMap<Symbol, usize>, CmeError> {
    if states.len() > MAX_DIMENSION as usize {
        return Err(CmeError::Limit {
            resource: "state dimension",
            limit: MAX_DIMENSION,
        });
    }
    let mut positions = BTreeMap::new();
    for (index, state) in states.iter().enumerate() {
        if positions.insert(state.clone(), index).is_some() {
            return Err(CmeError::DuplicateState {
                state: state.clone(),
            });
        }
    }
    Ok(positions)
}

fn check_conditions(
    propensity: &Expr,
    positions: &BTreeMap<Symbol, usize>,
    channel: usize,
) -> Result<(), CmeError> {
    for condition in propensity.domain_conditions() {
        let operands = match condition {
            DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
            DomainCondition::Predicate { args, .. } => args.as_ref(),
        };
        if let Some(state) = operands
            .iter()
            .flat_map(free_symbols)
            .find(|symbol| positions.contains_key(symbol))
        {
            return Err(CmeError::StateDependentGuard { channel, state });
        }
    }
    Ok(())
}

fn project_propensity(
    propensity: &Expr,
    positions: &BTreeMap<Symbol, usize>,
    channel: usize,
) -> Result<Vec<PropensityTerm>, CmeError> {
    let mut remaining = MAX_PROPENSITY_NODES;
    projection_bound(propensity, channel, &mut remaining)?;
    // State guards have been rejected; the caller retains parameter guards
    // independently, even when the polynomial value projects to zero.
    let polynomial = Polynomial::from_expr(&propensity.without_conditions())
        .map_err(|source| CmeError::Propensity { channel, source })?;
    Ok(polynomial
        .terms()
        .map(|(exponents, coefficient)| {
            let mut powers = vec![0; positions.len()];
            let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
            for (symbol, &exponent) in polynomial.variables().iter().zip(exponents) {
                if exponent == 0 {
                    continue;
                }
                if let Some(&state) = positions.get(symbol) {
                    powers[state] = exponent;
                } else {
                    factors.push(
                        Expr::pow(Expr::symbol(symbol.name()), exponent)
                            .expect("a positive integer power of a symbol is defined"),
                    );
                }
            }
            PropensityTerm {
                powers,
                coefficient: Expr::mul(factors),
            }
        })
        .collect())
}

// Bound the unfolded tree, degree and distributive monomial count *before*
// the plain polynomial conversion, which performs unbounded expansion.
fn projection_bound(
    value: &Expr,
    channel: usize,
    remaining: &mut u32,
) -> Result<(u32, u32), CmeError> {
    *remaining = remaining.checked_sub(1).ok_or(CmeError::Limit {
        resource: "propensity expression nodes",
        limit: MAX_PROPENSITY_NODES,
    })?;
    let unsupported = |form: &str| CmeError::Propensity {
        channel,
        source: PolynomialError::UnsupportedExpression(form.to_owned()),
    };
    let degree_limit = CmeError::Limit {
        resource: "propensity degree",
        limit: MAX_PROPENSITY_DEGREE,
    };
    let (degree, terms) = match value.view() {
        ExprView::Rational(_) => (0, 1),
        ExprView::Symbol(_) => (1, 1),
        ExprView::Add(children) => {
            let mut degree = 0u32;
            let mut terms = 0u32;
            for child in children {
                let (d, t) = projection_bound(child, channel, remaining)?;
                degree = degree.max(d);
                terms = terms.saturating_add(t);
            }
            (degree, terms)
        }
        ExprView::Mul(children) => {
            let mut degree = 0u32;
            let mut terms = 1u32;
            for child in children {
                let (d, t) = projection_bound(child, channel, remaining)?;
                degree = degree.saturating_add(d);
                terms = terms.saturating_mul(t);
            }
            (degree, terms)
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() {
                return Err(unsupported("negative integer power"));
            }
            let power = exponent
                .to_u32()
                .filter(|&power| power <= MAX_PROPENSITY_DEGREE)
                .ok_or_else(|| degree_limit.clone())?;
            let (d, t) = projection_bound(base, channel, remaining)?;
            let terms = binomial(t + power - 1, power).to_u32().unwrap_or(u32::MAX);
            (d.saturating_mul(power), terms)
        }
        ExprView::Function { .. } | ExprView::RationalPow { .. } => {
            return Err(unsupported("function or noninteger power"));
        }
    };
    if degree > MAX_PROPENSITY_DEGREE {
        return Err(degree_limit);
    }
    if terms > MAX_PROPENSITY_TERMS {
        return Err(CmeError::Limit {
            resource: "propensity expansion terms",
            limit: MAX_PROPENSITY_TERMS,
        });
    }
    Ok((degree, terms))
}

fn charge_row_products(bounds: &[u32], terms: usize, remaining: &mut u64) -> Result<(), CmeError> {
    let limit = CmeError::Limit {
        resource: "generator term products",
        limit: MAX_ROW_PRODUCTS,
    };
    let choices = bounds.iter().try_fold(1u64, |choices, &power| {
        let choices = choices.saturating_mul(u64::from(power) + 1);
        if choices - 1 > *remaining {
            Err(limit.clone())
        } else {
            Ok(choices)
        }
    })?;
    *remaining = remaining
        .checked_sub((choices - 1) * terms as u64)
        .ok_or(limit)?;
    Ok(())
}

// The all-zero drop is omitted by the caller: it is exactly the original
// monomial and cancels in (x + jump)^powers - x^powers.
fn translation_coefficient(powers: &[u32], displacement: &[BigInt], drop: &[u32]) -> Expr {
    let value = powers
        .iter()
        .zip(displacement)
        .zip(drop)
        .filter(|&(_, &drop)| drop > 0)
        .map(|((&power, jump), &drop)| binomial(power, drop) * jump.pow(drop))
        .product::<BigInt>();
    Expr::integer(value)
}

#[cfg(test)]
mod tests {
    use symrs_core::expand;

    use super::*;

    #[test]
    fn closes_asymmetric_bimolecular_cross_moment_in_declared_state_order() {
        let states = [Symbol::new("z"), Symbol::new("a")];
        let (x, y, rate) = (Expr::symbol("z"), Expr::symbol("a"), Expr::symbol("k"));
        let condition = DomainCondition::NonZero(rate.clone());
        let propensity = Expr::mul([rate.clone(), x, y]).with_domain_condition(condition.clone());
        let process = PolynomialJumpProcess::new(
            &states,
            &[(vec![BigInt::from(-1), BigInt::from(2)], propensity)],
        )
        .unwrap();
        let mut lookups = BTreeMap::new();
        let actual = process
            .closed_moment_rhs(&[1, 1], 2, |powers| {
                assert!((1..=2).contains(&powers.iter().sum::<u32>()));
                assert!(lookups.insert(powers.to_vec(), ()).is_none());
                Some(moment(powers))
            })
            .unwrap();

        let (a, b) = (moment(&[1, 0]), moment(&[0, 1]));
        let (xx, xy, yy) = (moment(&[2, 0]), moment(&[1, 1]), moment(&[0, 2]));
        let m21 = gaussian_cubic(&a, &b, xx, &xy);
        let m12 = gaussian_cubic(&b, &a, yy, &xy);
        // (X - 1)(Y + 2) - XY = 2X - Y - 2, multiplied by kXY.
        let expected = Expr::mul([
            rate,
            Expr::add([term(2, [m21]), term(-1, [m12]), term(-2, [xy])]),
        ])
        .with_domain_condition(condition);
        assert_eq!(expand(&actual).unwrap(), expand(&expected).unwrap());
        assert_eq!(lookups.len(), 5);
    }

    #[test]
    fn exact_integer_increment_and_normalized_constant_moment() {
        let step = BigInt::from(10u32).pow(40);
        let process = PolynomialJumpProcess::new(
            &[Symbol::new("x")],
            &[(vec![step.clone()], Expr::integer(1))],
        )
        .unwrap();
        let actual = process
            .closed_moment_rhs(&[2], 1, |powers| {
                assert_eq!(powers, [1]);
                Some(moment(powers))
            })
            .unwrap();
        let expected = Expr::add([
            Expr::integer(step.pow(2)),
            Expr::mul([Expr::integer(2 * step), moment(&[1])]),
        ]);
        assert_eq!(actual, expected);
        assert_eq!(
            process
                .closed_moment_rhs(&[0], 0, |_| unreachable!())
                .unwrap(),
            Expr::integer(0),
        );
    }

    #[test]
    fn canceled_generator_rows_keep_parameter_guards_and_require_no_moments() {
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let condition = DomainCondition::NonZero(a.clone());
        let combined = Expr::mul([Expr::add([a.clone(), b.clone()]), x.clone()])
            .with_domain_condition(condition.clone());
        let process = PolynomialJumpProcess::new(
            &[Symbol::new("x")],
            &[
                (vec![1.into()], combined),
                (vec![(-1).into()], Expr::mul([a, x.clone()])),
                (vec![(-1).into()], Expr::mul([b, x])),
            ],
        )
        .unwrap();
        let guarded_zero = Expr::integer(0).with_domain_condition(condition);
        for powers in [[0], [1]] {
            assert_eq!(
                process
                    .closed_moment_rhs(&powers, 1, |_| unreachable!())
                    .unwrap(),
                guarded_zero,
            );
        }
    }

    #[test]
    fn rejects_duplicate_states_and_mismatched_dimensions() {
        let x = Symbol::new("x");
        assert_eq!(
            PolynomialJumpProcess::new(&[x.clone(), x.clone()], &[]).unwrap_err(),
            CmeError::DuplicateState { state: x.clone() },
        );
        assert_eq!(
            PolynomialJumpProcess::new(std::slice::from_ref(&x), &[(vec![], Expr::integer(1))])
                .unwrap_err(),
            CmeError::JumpDimension {
                channel: 0,
                actual: 0,
                expected: 1,
            },
        );
        let process = PolynomialJumpProcess::new(&[x], &[]).unwrap();
        assert_eq!(
            process.closed_moment_rhs(&[], 2, |_| unreachable!()),
            Err(CmeError::MomentDimension {
                actual: 0,
                expected: 1,
            }),
        );
    }

    #[test]
    fn rejects_nonpolynomial_values_and_nested_guards_referencing_state() {
        let x = Expr::symbol("x");
        let states = [Symbol::new("x")];
        assert!(matches!(
            PolynomialJumpProcess::new(&states, &[(vec![1.into()], Expr::apply("f", [x.clone()]))]),
            Err(CmeError::Propensity {
                channel: 0,
                source: PolynomialError::UnsupportedExpression(_),
            }),
        ));
        let nested_guard = Expr::symbol("p").with_domain_condition(DomainCondition::NonZero(x));
        let guard = DomainCondition::predicate("abstract.guard", [nested_guard]);
        let guarded_zero = Expr::integer(0).with_domain_condition(guard);
        assert_eq!(
            PolynomialJumpProcess::new(&states, &[(vec![1.into()], guarded_zero)]).unwrap_err(),
            CmeError::StateDependentGuard {
                channel: 0,
                state: states[0].clone(),
            },
        );
    }

    #[test]
    fn bounds_expansion_and_preserves_closure_errors() {
        let states = [Symbol::new("x")];
        let wide_base = Expr::add([
            Expr::symbol("x"),
            Expr::symbol("a"),
            Expr::symbol("b"),
            Expr::integer(1),
        ]);
        let large = Expr::pow(wide_base, 32).unwrap();
        assert_eq!(
            PolynomialJumpProcess::new(&states, &[(vec![1.into()], large)]).unwrap_err(),
            CmeError::Limit {
                resource: "propensity expansion terms",
                limit: 256,
            },
        );
        let process =
            PolynomialJumpProcess::new(&states, &[(vec![1.into()], Expr::integer(1))]).unwrap();
        assert_eq!(
            process.closed_moment_rhs(&[4097], 1, |_| unreachable!()),
            Err(CmeError::Limit {
                resource: "generator term products",
                limit: 4096,
            }),
        );
        assert_eq!(
            process.closed_moment_rhs(&[2], 1, |_| None),
            Err(CmeError::Closure(ClosureError::MissingMoment {
                powers: vec![1],
            })),
        );
    }

    #[test]
    fn rejects_generator_exponent_overflow_in_an_unshifted_coordinate() {
        let states = [Symbol::new("x"), Symbol::new("y")];
        let process =
            PolynomialJumpProcess::new(&states, &[(vec![1.into(), 0.into()], Expr::symbol("y"))])
                .unwrap();
        assert_eq!(
            process.closed_moment_rhs(&[1, u32::MAX], 2, |_| unreachable!()),
            Err(CmeError::ExponentOverflow),
        );
    }

    fn moment(powers: &[u32]) -> Expr {
        Expr::apply("abstract_moment", powers.iter().copied().map(Expr::integer))
    }

    fn gaussian_cubic(repeated: &Expr, other: &Expr, second: Expr, mixed: &Expr) -> Expr {
        Expr::add([
            term(1, [second, other.clone()]),
            term(2, [mixed.clone(), repeated.clone()]),
            term(-2, [Expr::pow(repeated.clone(), 2).unwrap(), other.clone()]),
        ])
    }

    fn term<const N: usize>(coefficient: i32, factors: [Expr; N]) -> Expr {
        Expr::mul(std::iter::once(Expr::integer(coefficient)).chain(factors))
    }
}
