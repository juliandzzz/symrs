//! Nested modal μ-calculus fixed points with lexical binding and positivity checks.
use super::{KripkeStructure, StateSet, TemporalError, fixed_point};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MuFormula {
    Atom(String),
    Var(String),
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Diamond(Box<Self>),
    Box(Box<Self>),
    Mu(String, Box<Self>),
    Nu(String, Box<Self>),
}
pub fn eval_mu_calculus(
    model: &KripkeStructure,
    formula: &MuFormula,
) -> Result<StateSet, TemporalError> {
    validate(formula, false, &mut BTreeMap::new())?;
    Ok(evaluate(model, formula, &mut BTreeMap::new()))
}
fn validate<'a>(
    f: &'a MuFormula,
    negative: bool,
    binding: &mut BTreeMap<&'a str, bool>,
) -> Result<(), TemporalError> {
    use MuFormula as F;
    match f {
        F::Atom(_) => Ok(()),
        F::Var(name) => match binding.get(name.as_str()) {
            None => Err(TemporalError::UnboundVariable(name.clone())),
            Some(sign) if *sign != negative => Err(TemporalError::NegativeVariable(name.clone())),
            Some(_) => Ok(()),
        },
        F::Not(x) => validate(x, !negative, binding),
        F::Diamond(x) | F::Box(x) => validate(x, negative, binding),
        F::And(a, b) | F::Or(a, b) => {
            validate(a, negative, binding)?;
            validate(b, negative, binding)
        }
        F::Mu(name, body) | F::Nu(name, body) => {
            let parent = binding.insert(name, negative);
            let result = validate(body, negative, binding);
            if let Some(value) = parent {
                binding.insert(name, value);
            } else {
                binding.remove(name.as_str());
            }
            result
        }
    }
}
fn evaluate<'a>(
    model: &KripkeStructure,
    f: &'a MuFormula,
    env: &mut BTreeMap<&'a str, StateSet>,
) -> StateSet {
    use MuFormula as F;
    match f {
        F::Atom(name) => model.states_with(name),
        F::Var(name) => env[name.as_str()].clone(),
        F::Not(x) => &model.universe() - &evaluate(model, x, env),
        F::And(a, b) => &evaluate(model, a, env) & &evaluate(model, b, env),
        F::Or(a, b) => &evaluate(model, a, env) | &evaluate(model, b, env),
        F::Diamond(x) | F::Box(x) => {
            model.pre(&evaluate(model, x, env), matches!(f, F::Diamond(_)))
        }
        F::Mu(name, body) | F::Nu(name, body) => {
            let seed = if matches!(f, F::Mu(..)) {
                StateSet::new()
            } else {
                model.universe()
            };
            let outer = env.remove(name.as_str());
            let result = fixed_point(seed, |current| {
                env.insert(name, current.clone());
                evaluate(model, body, env)
            });
            if let Some(value) = outer {
                env.insert(name, value);
            } else {
                env.remove(name.as_str());
            }
            result
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use MuFormula as F;
    #[test]
    fn alternation_expresses_an_existential_infinitely_often_property() {
        let model = super::super::fork_model();
        let hit = F::And(
            Box::new(F::Atom("p".into())),
            Box::new(F::Diamond(Box::new(F::Var("X".into())))),
        );
        let step = F::Diamond(Box::new(F::Var("Y".into())));
        let inner = F::Mu("Y".into(), Box::new(F::Or(Box::new(hit), Box::new(step))));
        assert_eq!(
            eval_mu_calculus(&model, &F::Nu("X".into(), Box::new(inner))).unwrap(),
            StateSet::from([0, 1])
        );
    }
    #[test]
    fn negative_occurrences_are_rejected_but_shadowing_is_lexical() {
        let model = super::super::fork_model();
        let var = Box::new(F::Var("X".into()));
        let bad = F::Mu("X".into(), Box::new(F::Not(var.clone())));
        assert_eq!(
            eval_mu_calculus(&model, &bad),
            Err(TemporalError::NegativeVariable("X".into()))
        );
        let good = F::Nu(
            "X".into(),
            Box::new(F::Not(Box::new(F::Mu("X".into(), var)))),
        );
        assert_eq!(eval_mu_calculus(&model, &good).unwrap(), model.universe());
    }
}
