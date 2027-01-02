//! Exact finite model enumeration with native equality.
use super::{FolError, FolFormula as F, FolTerm as T, refutation_target, spend, syntax::Signature};
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug)]
pub struct ModelLimits {
    max_domain_size: usize,
    max_models: usize,
    max_table_entries: usize,
    max_evaluation_steps: usize,
}
impl Default for ModelLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ModelLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_domain_size: usize::MAX,
            max_models: usize::MAX,
            max_table_entries: usize::MAX,
            max_evaluation_steps: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_domain_size(mut self, max: usize) -> Self {
        self.max_domain_size = max;
        self
    }
    #[must_use]
    pub const fn with_max_models(mut self, max: usize) -> Self {
        self.max_models = max;
        self
    }
    #[must_use]
    pub const fn with_max_table_entries(mut self, max: usize) -> Self {
        self.max_table_entries = max;
        self
    }
    #[must_use]
    pub const fn with_max_evaluation_steps(mut self, max: usize) -> Self {
        self.max_evaluation_steps = max;
        self
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteModel {
    domain: usize,
    functions: BTreeMap<(String, usize), Range<usize>>,
    predicates: BTreeMap<(String, usize), Range<usize>>,
    table: Vec<usize>,
    function_entries: usize,
}
/// Searches domains of size `1..=max_domain_size` in ascending order.
/// An open formula is interpreted by its universal closure.
pub fn find_finite_model(
    formula: &F,
    limits: ModelLimits,
) -> Result<Option<FiniteModel>, FolError> {
    let formula = formula.universal_closure();
    let signature = formula.signature();
    let mut budget = symrs_core::WorkGuard::with_limit(Some(limits.max_models));
    let mut evaluation = symrs_core::WorkGuard::with_limit(Some(limits.max_evaluation_steps));
    for domain in 1..=limits.max_domain_size {
        let mut model = FiniteModel::blank(domain, &signature, limits.max_table_entries)?;
        loop {
            spend(&mut budget, 1, "finite models")?;
            if model.evaluate(&formula, &mut BTreeMap::new(), &mut evaluation)? {
                return Ok(Some(model));
            }
            if !model.increment() {
                break;
            }
        }
    }
    Ok(None)
}
pub fn find_finite_countermodel(
    premises: &[F],
    goal: &F,
    limits: ModelLimits,
) -> Result<Option<FiniteModel>, FolError> {
    find_finite_model(&refutation_target(premises, goal), limits)
}
impl FiniteModel {
    pub const fn domain_size(&self) -> usize {
        self.domain
    }
    pub fn function_value(&self, name: &str, args: &[usize]) -> Option<usize> {
        self.lookup(&self.functions, name, args)
    }
    pub fn predicate_value(&self, name: &str, args: &[usize]) -> Option<bool> {
        self.lookup(&self.predicates, name, args).map(|v| v != 0)
    }
    pub fn satisfies(&self, formula: &F) -> Result<bool, FolError> {
        self.evaluate(
            &formula.universal_closure(),
            &mut BTreeMap::new(),
            &mut symrs_core::WorkGuard::unbounded(),
        )
    }
    fn blank(domain: usize, signature: &Signature, max_entries: usize) -> Result<Self, FolError> {
        let mut offset = 0usize;
        let mut layout = |symbol: &(String, usize)| {
            let arity =
                u32::try_from(symbol.1).map_err(|_| FolError::Limit("model table entries"))?;
            let end = domain
                .checked_pow(arity)
                .and_then(|n| offset.checked_add(n))
                .filter(|&n| n <= max_entries && std::alloc::Layout::array::<usize>(n).is_ok())
                .ok_or(FolError::Limit("model table entries"))?;
            let range = offset..end;
            offset = end;
            Ok((symbol.clone(), range))
        };
        let functions = signature
            .functions
            .iter()
            .map(&mut layout)
            .collect::<Result<BTreeMap<_, _>, FolError>>()?;
        let predicates = signature
            .predicates
            .iter()
            .map(layout)
            .collect::<Result<BTreeMap<_, _>, FolError>>()?;
        let function_entries = predicates
            .values()
            .next()
            .map_or(offset, |first| first.start);
        Ok(Self {
            domain,
            functions,
            predicates,
            table: vec![0; offset],
            function_entries,
        })
    }
    fn increment(&mut self) -> bool {
        for (i, digit) in self.table.iter_mut().enumerate().rev() {
            let radix = if i < self.function_entries {
                self.domain
            } else {
                2
            };
            if *digit != radix - 1 {
                *digit += 1;
                return true;
            }
            *digit = 0;
        }
        false
    }
    fn lookup(
        &self,
        tables: &BTreeMap<(String, usize), Range<usize>>,
        name: &str,
        args: &[usize],
    ) -> Option<usize> {
        let range = tables.get(&(name.into(), args.len()))?;
        let index = args.iter().try_fold(0, |acc, &x| {
            (x < self.domain).then(|| acc * self.domain + x)
        })?;
        Some(self.table[range.start + index])
    }
    fn evaluate<'a>(
        &self,
        f: &'a F,
        env: &mut BTreeMap<&'a str, usize>,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<bool, FolError> {
        spend(budget, 1, "model evaluation steps")?;
        Ok(match f {
            F::Pred(name, args) => {
                let values = self.arguments(args, env, budget)?;
                self.predicate_value(name, &values)
                    .ok_or_else(|| unknown(name, args.len()))?
            }
            F::Eq(a, b) => self.term(a, env, budget)? == self.term(b, env, budget)?,
            F::Not(a) => !self.evaluate(a, env, budget)?,
            F::And(a, b) => self.evaluate(a, env, budget)? && self.evaluate(b, env, budget)?,
            F::Or(a, b) => self.evaluate(a, env, budget)? || self.evaluate(b, env, budget)?,
            F::Implies(a, b) => !self.evaluate(a, env, budget)? || self.evaluate(b, env, budget)?,
            F::Iff(a, b) => self.evaluate(a, env, budget)? == self.evaluate(b, env, budget)?,
            F::ForAll(name, body) | F::Exists(name, body) => {
                self.quantified(name, body, matches!(f, F::ForAll(..)), env, budget)?
            }
        })
    }
    fn quantified<'a>(
        &self,
        name: &'a str,
        body: &'a F,
        universal: bool,
        env: &mut BTreeMap<&'a str, usize>,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<bool, FolError> {
        let previous = env.remove(name);
        let mut result = universal;
        for x in 0..self.domain {
            env.insert(name, x);
            if self.evaluate(body, env, budget)? != universal {
                result = !universal;
                break;
            }
        }
        if let Some(value) = previous {
            env.insert(name, value);
        } else {
            env.remove(name);
        }
        Ok(result)
    }
    fn arguments(
        &self,
        args: &[T],
        env: &BTreeMap<&str, usize>,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<Vec<usize>, FolError> {
        args.iter().map(|t| self.term(t, env, budget)).collect()
    }
    fn term(
        &self,
        t: &T,
        env: &BTreeMap<&str, usize>,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<usize, FolError> {
        spend(budget, 1, "model evaluation steps")?;
        match t {
            T::Var(name) => Ok(env[name.as_str()]),
            T::Func(name, args) => {
                let values = self.arguments(args, env, budget)?;
                self.function_value(name, &values)
                    .ok_or_else(|| unknown(name, args.len()))
            }
        }
    }
}
fn unknown(name: &str, arity: usize) -> FolError {
    FolError::UnknownSymbol {
        name: name.into(),
        arity,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smallest_fixed_point_free_function_is_a_two_cycle() {
        let x = T::Var("x".into());
        let f = F::Not(Box::new(F::Eq(T::Func("f".into(), vec![x.clone()]), x)));
        assert_eq!(
            find_finite_model(&f, ModelLimits::default().with_max_domain_size(1)),
            Ok(None)
        );
        let model = find_finite_model(&f, Default::default()).unwrap().unwrap();
        assert_eq!(model.domain_size(), 2);
        assert_eq!(model.function_value("f", &[0]), Some(1));
        assert_eq!(model.function_value("f", &[1]), Some(0));
        assert!(model.satisfies(&f).unwrap());
    }
    #[test]
    fn quantifier_order_has_a_two_element_countermodel() {
        let x = T::Var("x".into());
        let y = T::Var("y".into());
        let goal = F::Exists(
            "x".into(),
            Box::new(F::ForAll("y".into(), Box::new(F::Eq(x, y)))),
        );
        let model = find_finite_countermodel(&[], &goal, Default::default())
            .unwrap()
            .unwrap();
        assert_eq!(model.domain_size(), 2);
        assert!(!model.satisfies(&goal).unwrap());
        assert_eq!(
            find_finite_countermodel(&[], &goal, ModelLimits::default().with_max_models(1)),
            Err(FolError::Limit("finite models"))
        );
    }
}
