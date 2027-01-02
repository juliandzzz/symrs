//! Momentum-dot reduction to Mandelstam invariants for tree amplitudes.
//!
//! Internal propagators are introduced with fresh momentum symbols qL0, qR0,
//! ...; their flow as a linear combination of physical external momenta is
//! recorded while the diagram pair is assembled. This module rewrites dot(q, x)
//! and dot(x, y) for external physical momenta into s, t, u and on-shell
//! masses for four-point processes, and leaves unrelated dots symbolic.

use std::collections::{BTreeMap, HashMap};

use symrs_core::{Expr, ExprView, substitute};

use crate::model::Process;

use super::AmplitudeError;

type Flow = Vec<(usize, i32)>;

#[derive(Clone, Debug)]
enum Atom {
    Leg(usize),
    Flow(Flow),
}

/// Rewrites every recognized dot product in an amplitude expression.
pub(crate) fn reduce_expression(
    process: &Process,
    expression: &Expr,
    flows: &BTreeMap<String, Flow>,
) -> Result<Expr, AmplitudeError> {
    let context = Context::new(process, flows)?;
    rewrite(expression, &context)
}

/// Substitutes the oriented propagator momentum symbol k by q_name.
pub(crate) fn substitute_propagator_momentum(
    denominator: &Expr,
    q_name: &str,
) -> Result<Expr, AmplitudeError> {
    let replacements = HashMap::from([(Expr::symbol("k"), Expr::symbol(q_name))]);
    Ok(substitute(denominator, &replacements)?)
}

struct Context {
    masses_squared: Vec<Expr>,
    signs: Vec<i32>,
    leg_count: usize,
    flows: BTreeMap<String, Flow>,
}

impl Context {
    fn new(process: &Process, flows: &BTreeMap<String, Flow>) -> Result<Self, AmplitudeError> {
        let model = process.model();
        let names: Vec<&String> = process
            .incoming()
            .iter()
            .chain(process.outgoing())
            .collect();
        let mut masses_squared = Vec::with_capacity(names.len());
        let mut signs = Vec::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            let particle = model
                .particle(name)
                .ok_or_else(|| AmplitudeError::UnknownParticle {
                    leg: index,
                    particle: (*name).clone(),
                })?;
            masses_squared.push(Expr::pow(particle.mass.clone(), 2)?);
            signs.push(if index < process.incoming().len() {
                1
            } else {
                -1
            });
        }
        Ok(Self {
            masses_squared,
            signs,
            leg_count: names.len(),
            flows: flows.clone(),
        })
    }

    fn atom(&self, expression: &Expr) -> Option<Atom> {
        let symbol = expression.as_symbol()?;
        let name = symbol.name();
        if let Some(rest) = name.strip_prefix('k')
            && let Ok(leg) = rest.parse::<usize>()
            && leg < self.leg_count
        {
            return Some(Atom::Leg(leg));
        }
        self.flows.get(name).cloned().map(Atom::Flow)
    }

    fn dot(&self, left: &Expr, right: &Expr) -> Result<Option<Expr>, AmplitudeError> {
        let (Some(left), Some(right)) = (self.atom(left), self.atom(right)) else {
            return Ok(None);
        };
        Ok(Some(match (left, right) {
            (Atom::Leg(a), Atom::Leg(b)) => self.leg_dot(a, b)?,
            (Atom::Flow(flow), Atom::Leg(b)) => {
                let mut terms = Vec::with_capacity(flow.len());
                for (leg, coefficient) in flow {
                    terms.push(Expr::mul([
                        Expr::integer(coefficient),
                        self.leg_dot(leg, b)?,
                    ]));
                }
                Expr::add(terms)
            }
            (Atom::Leg(a), Atom::Flow(flow)) => {
                let mut terms = Vec::with_capacity(flow.len());
                for (leg, coefficient) in flow {
                    terms.push(Expr::mul([
                        Expr::integer(coefficient),
                        self.leg_dot(a, leg)?,
                    ]));
                }
                Expr::add(terms)
            }
            (Atom::Flow(first), Atom::Flow(second)) => {
                let mut terms = Vec::new();
                for (a, ca) in &first {
                    for (b, cb) in &second {
                        terms.push(Expr::mul([Expr::integer(ca * cb), self.leg_dot(*a, *b)?]));
                    }
                }
                Expr::add(terms)
            }
        }))
    }

    fn leg_dot(&self, left: usize, right: usize) -> Result<Expr, AmplitudeError> {
        if left == right {
            return Ok(self.masses_squared[left].clone());
        }
        if self.leg_count != 4 {
            return Ok(Expr::apply(
                "dot",
                [
                    Expr::symbol(format!("k{left}")),
                    Expr::symbol(format!("k{right}")),
                ],
            ));
        }
        let (a, b) = (left.min(right), left.max(right));
        let invariant = match (a, b) {
            (0, 1) | (2, 3) => Expr::symbol("s"),
            (0, 2) | (1, 3) => Expr::symbol("t"),
            (0, 3) | (1, 2) => Expr::symbol("u"),
            _ => {
                return Err(AmplitudeError::InconsistentDiagram(format!(
                    "no Mandelstam invariant for legs {left} and {right}"
                )));
            }
        };
        let masses = Expr::add([
            self.masses_squared[left].clone(),
            self.masses_squared[right].clone(),
        ]);
        let half = Expr::mul([
            Expr::rational(1, 2)?,
            Expr::add([invariant, Expr::mul([Expr::integer(-1), masses])]),
        ]);
        let sign = self.signs[left] * self.signs[right];
        Ok(Expr::mul([Expr::integer(sign), half]))
    }
}

fn rewrite(expression: &Expr, context: &Context) -> Result<Expr, AmplitudeError> {
    match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expression.clone()),
        ExprView::Add(terms) => {
            let terms = terms
                .iter()
                .map(|term| rewrite(term, context))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::add(terms))
        }
        ExprView::Mul(factors) => {
            let factors = factors
                .iter()
                .map(|factor| rewrite(factor, context))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::mul(factors))
        }
        ExprView::Pow { base, exponent } => {
            Ok(Expr::pow(rewrite(base, context)?, exponent.clone())?)
        }
        ExprView::RationalPow { base, exponent } => Ok(Expr::pow_rational(
            rewrite(base, context)?,
            exponent.clone(),
        )?),
        ExprView::Function { function, args } => {
            if function.name() == "dot"
                && args.len() == 2
                && let Some(value) = context.dot(&args[0], &args[1])?
            {
                return Ok(value);
            }
            let args = args
                .iter()
                .map(|argument| rewrite(argument, context))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::apply(function.name(), args))
        }
    }
}
