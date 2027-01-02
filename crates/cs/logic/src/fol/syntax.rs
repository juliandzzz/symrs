//! Named first-order terms, formulas and capture-avoiding substitution.
use super::{FolError, spend};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FolTerm {
    Var(String),
    Func(String, Vec<Self>),
}
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FolFormula {
    Pred(String, Vec<FolTerm>),
    Eq(FolTerm, FolTerm),
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Implies(Box<Self>, Box<Self>),
    Iff(Box<Self>, Box<Self>),
    ForAll(String, Box<Self>),
    Exists(String, Box<Self>),
}
pub type FolSubstitution = BTreeMap<String, FolTerm>;

impl FolTerm {
    pub fn constant(name: impl Into<String>) -> Self {
        Self::Func(name.into(), vec![])
    }
    pub fn variables(&self) -> BTreeSet<String> {
        let mut vars = BTreeSet::new();
        self.collect_variables(&mut vars);
        vars
    }
    pub fn substitute(&self, substitution: &FolSubstitution) -> Self {
        match self {
            Self::Var(name) => substitution.get(name).unwrap_or(self).clone(),
            Self::Func(name, args) => Self::Func(
                name.clone(),
                args.iter().map(|t| t.substitute(substitution)).collect(),
            ),
        }
    }
    pub(super) fn collect_variables(&self, vars: &mut BTreeSet<String>) {
        match self {
            Self::Var(name) => {
                vars.insert(name.clone());
            }
            Self::Func(_, args) => {
                for arg in args {
                    arg.collect_variables(vars);
                }
            }
        }
    }
    pub(super) fn collect_functions(&self, functions: &mut BTreeSet<(String, usize)>) {
        if let Self::Func(name, args) = self {
            functions.insert((name.clone(), args.len()));
            for arg in args {
                arg.collect_functions(functions);
            }
        }
    }
}
impl FolFormula {
    pub fn free_variables(&self) -> BTreeSet<String> {
        match self {
            Self::Pred(_, args) => {
                let mut vars = BTreeSet::new();
                for t in args {
                    t.collect_variables(&mut vars);
                }
                vars
            }
            Self::Eq(a, b) => &a.variables() | &b.variables(),
            Self::Not(a) => a.free_variables(),
            Self::And(a, b) | Self::Or(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                &a.free_variables() | &b.free_variables()
            }
            Self::ForAll(name, body) | Self::Exists(name, body) => {
                let mut vars = body.free_variables();
                vars.remove(name);
                vars
            }
        }
    }
    pub fn bound_variables(&self) -> BTreeSet<String> {
        match self {
            Self::Pred(..) | Self::Eq(..) => BTreeSet::new(),
            Self::Not(a) => a.bound_variables(),
            Self::And(a, b) | Self::Or(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                &a.bound_variables() | &b.bound_variables()
            }
            Self::ForAll(name, body) | Self::Exists(name, body) => {
                let mut vars = body.bound_variables();
                vars.insert(name.clone());
                vars
            }
        }
    }
    pub fn universal_closure(&self) -> Self {
        self.free_variables()
            .into_iter()
            .rev()
            .fold(self.clone(), |body, var| Self::ForAll(var, Box::new(body)))
    }
    /// Simultaneous capture-avoiding substitution on free variables only.
    pub fn substitute(&self, substitution: &FolSubstitution) -> Self {
        let mut used = &self.free_variables() | &self.bound_variables();
        for (name, term) in substitution {
            used.insert(name.clone());
            term.collect_variables(&mut used);
        }
        self.substitute_inner(
            &mut substitution.clone(),
            &mut FreshSymbols::new("__bound", used),
            false,
        )
    }
    pub fn standardize_apart(&self) -> Self {
        let names = &self.free_variables() | &self.bound_variables();
        self.substitute_inner(
            &mut BTreeMap::new(),
            &mut FreshSymbols::new("__bound", names),
            true,
        )
    }
    pub fn to_nnf(&self) -> Result<Self, FolError> {
        self.to_nnf_bounded(&mut symrs_core::WorkGuard::unbounded())
    }
    pub fn to_pnf(&self) -> Result<Self, FolError> {
        let (prefix, matrix) = self.prenex_parts(&mut symrs_core::WorkGuard::unbounded())?;
        Ok(quantify(prefix, matrix))
    }
    /// Eliminates existential quantifiers in a fresh signature; preserves satisfiability.
    /// Free variables are treated as outer universals for Skolem dependencies.
    pub fn skolemize(&self) -> Result<Self, FolError> {
        self.skolemize_bounded(&mut symrs_core::WorkGuard::unbounded())
    }
    pub(super) fn to_nnf_bounded(
        &self,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<Self, FolError> {
        nnf(self, false, budget)
    }
    pub(super) fn skolemize_bounded(
        &self,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<Self, FolError> {
        let (prefix, matrix) = self.prenex_parts(budget)?;
        let mut names = FreshSymbols::new(
            "__skolem",
            matrix
                .signature()
                .functions
                .into_iter()
                .map(|(name, _)| name)
                .collect(),
        );
        let mut universals: Vec<_> = self
            .free_variables()
            .into_iter()
            .map(FolTerm::Var)
            .collect();
        let mut substitution = FolSubstitution::new();
        let kept = prefix
            .into_iter()
            .filter_map(|(universal, var)| {
                if universal {
                    universals.push(FolTerm::Var(var.clone()));
                    Some((true, var))
                } else {
                    substitution.insert(var, FolTerm::Func(names.next(), universals.clone()));
                    None
                }
            })
            .collect();
        Ok(quantify(kept, matrix.substitute(&substitution)))
    }
    fn prenex_parts(
        &self,
        budget: &mut symrs_core::WorkGuard,
    ) -> Result<(Vec<(bool, String)>, Self), FolError> {
        let nnf = self.to_nnf_bounded(budget)?.standardize_apart();
        let mut prefix = Vec::new();
        let matrix = extract_prefix(nnf, &mut prefix);
        Ok((prefix, matrix))
    }
    pub(super) fn signature(&self) -> Signature {
        let mut signature = Signature::default();
        self.collect_signature(&mut signature);
        signature
    }
    fn collect_signature(&self, s: &mut Signature) {
        match self {
            Self::Pred(name, args) => {
                s.predicates.insert((name.clone(), args.len()));
                for arg in args {
                    arg.collect_functions(&mut s.functions);
                }
            }
            Self::Eq(a, b) => {
                a.collect_functions(&mut s.functions);
                b.collect_functions(&mut s.functions);
            }
            Self::Not(a) | Self::ForAll(_, a) | Self::Exists(_, a) => a.collect_signature(s),
            Self::And(a, b) | Self::Or(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                a.collect_signature(s);
                b.collect_signature(s);
            }
        }
    }
    fn substitute_inner(
        &self,
        map: &mut FolSubstitution,
        names: &mut FreshSymbols,
        standardize: bool,
    ) -> Self {
        match self {
            Self::Pred(name, args) => Self::Pred(
                name.clone(),
                args.iter().map(|t| t.substitute(map)).collect(),
            ),
            Self::Eq(a, b) => Self::Eq(a.substitute(map), b.substitute(map)),
            Self::Not(a) => Self::Not(Box::new(a.substitute_inner(map, names, standardize))),
            Self::And(a, b) | Self::Or(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                let left = Box::new(a.substitute_inner(map, names, standardize));
                let right = Box::new(b.substitute_inner(map, names, standardize));
                match self {
                    Self::And(..) => Self::And(left, right),
                    Self::Or(..) => Self::Or(left, right),
                    Self::Implies(..) => Self::Implies(left, right),
                    _ => Self::Iff(left, right),
                }
            }
            Self::ForAll(name, body) | Self::Exists(name, body) => {
                let previous = map.remove(name);
                let chosen = if standardize || captures(body, name, map) {
                    let fresh = names.next();
                    map.insert(name.clone(), FolTerm::Var(fresh.clone()));
                    fresh
                } else {
                    name.clone()
                };
                let body = Box::new(body.substitute_inner(map, names, standardize));
                map.remove(name);
                if let Some(value) = previous {
                    map.insert(name.clone(), value);
                }
                if matches!(self, Self::Exists(..)) {
                    Self::Exists(chosen, body)
                } else {
                    Self::ForAll(chosen, body)
                }
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Signature {
    pub(super) functions: BTreeSet<(String, usize)>,
    pub(super) predicates: BTreeSet<(String, usize)>,
}
pub(super) struct FreshSymbols {
    prefix: &'static str,
    used: BTreeSet<String>,
    index: usize,
}
impl FreshSymbols {
    pub(super) fn new(prefix: &'static str, used: BTreeSet<String>) -> Self {
        Self {
            prefix,
            used,
            index: 0,
        }
    }
    pub(super) fn next(&mut self) -> String {
        loop {
            let name = format!("{}{}", self.prefix, self.index);
            self.index += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}
fn captures(body: &FolFormula, binder: &str, map: &FolSubstitution) -> bool {
    !map.is_empty()
        && body.free_variables().iter().any(|name| {
            map.get(name)
                .is_some_and(|t| t.variables().contains(binder))
        })
}
fn nnf(
    formula: &FolFormula,
    negative: bool,
    budget: &mut symrs_core::WorkGuard,
) -> Result<FolFormula, FolError> {
    use FolFormula as F;
    spend(budget, 1, "normal form work")?;
    Ok(match formula {
        F::Pred(..) | F::Eq(..) if negative => F::Not(Box::new(formula.clone())),
        F::Pred(..) | F::Eq(..) => formula.clone(),
        F::Not(a) => nnf(a, !negative, budget)?,
        F::And(a, b) | F::Or(a, b) => {
            let a = nnf_box(a, negative, budget)?;
            let b = nnf_box(b, negative, budget)?;
            if matches!(formula, F::And(..)) != negative {
                F::And(a, b)
            } else {
                F::Or(a, b)
            }
        }
        F::Implies(a, b) => {
            let a = nnf_box(a, !negative, budget)?;
            let b = nnf_box(b, negative, budget)?;
            if negative { F::And(a, b) } else { F::Or(a, b) }
        }
        F::Iff(a, b) => F::Or(
            Box::new(F::And(
                nnf_box(a, negative, budget)?,
                nnf_box(b, false, budget)?,
            )),
            Box::new(F::And(
                nnf_box(a, !negative, budget)?,
                nnf_box(b, true, budget)?,
            )),
        ),
        F::ForAll(v, b) | F::Exists(v, b) => {
            let body = nnf_box(b, negative, budget)?;
            if matches!(formula, F::ForAll(..)) != negative {
                F::ForAll(v.clone(), body)
            } else {
                F::Exists(v.clone(), body)
            }
        }
    })
}
fn nnf_box(
    formula: &FolFormula,
    negative: bool,
    budget: &mut symrs_core::WorkGuard,
) -> Result<Box<FolFormula>, FolError> {
    Ok(Box::new(nnf(formula, negative, budget)?))
}
fn extract_prefix(f: FolFormula, prefix: &mut Vec<(bool, String)>) -> FolFormula {
    match f {
        FolFormula::ForAll(v, b) => {
            prefix.push((true, v));
            extract_prefix(*b, prefix)
        }
        FolFormula::Exists(v, b) => {
            prefix.push((false, v));
            extract_prefix(*b, prefix)
        }
        FolFormula::And(a, b) => FolFormula::And(
            Box::new(extract_prefix(*a, prefix)),
            Box::new(extract_prefix(*b, prefix)),
        ),
        FolFormula::Or(a, b) => FolFormula::Or(
            Box::new(extract_prefix(*a, prefix)),
            Box::new(extract_prefix(*b, prefix)),
        ),
        _ => f,
    }
}
fn quantify(prefix: Vec<(bool, String)>, matrix: FolFormula) -> FolFormula {
    prefix.into_iter().rev().fold(matrix, |body, (all, name)| {
        if all {
            FolFormula::ForAll(name, Box::new(body))
        } else {
            FolFormula::Exists(name, Box::new(body))
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn substitution_preserves_free_variables_and_binder_shadowing() {
        let x = FolTerm::Var("x".into());
        let y = FolTerm::Var("y".into());
        let f = FolFormula::ForAll(
            "y".into(),
            Box::new(FolFormula::And(
                Box::new(FolFormula::Eq(x, y.clone())),
                Box::new(FolFormula::Exists(
                    "y".into(),
                    Box::new(FolFormula::Eq(y.clone(), y.clone())),
                )),
            )),
        );
        let renamed = f.substitute(&BTreeMap::from([("x".into(), y)]));
        assert_eq!(renamed.free_variables(), BTreeSet::from(["y".into()]));
        assert_eq!(f.standardize_apart().bound_variables().len(), 2);
        assert_eq!(
            renamed.universal_closure().free_variables(),
            BTreeSet::new()
        );
    }
    #[test]
    fn normal_forms_propagate_cancellation() {
        let atom = FolFormula::Pred("p".into(), vec![]);
        let expected = FolError::Cancelled(symrs_core::Cancelled::timeout());
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert_eq!(atom.to_nnf(), Err(expected.clone()));
            assert_eq!(atom.to_pnf(), Err(expected.clone()));
            assert_eq!(atom.skolemize(), Err(expected));
        });
    }

    #[test]
    fn skolem_function_has_all_preceding_universal_dependencies() {
        let matrix = FolFormula::Pred(
            "p".into(),
            ["u", "v", "x", "w"]
                .map(|s| FolTerm::Var(s.into()))
                .to_vec(),
        );
        let exists = FolFormula::Exists("w".into(), Box::new(matrix));
        let universal = FolFormula::ForAll("x".into(), Box::new(exists));
        let form = FolFormula::ForAll(
            "u".into(),
            Box::new(FolFormula::ForAll("v".into(), Box::new(universal))),
        );
        let FolFormula::ForAll(u, body) = form.skolemize().unwrap() else {
            panic!("expected universal")
        };
        let FolFormula::ForAll(v, body) = *body else {
            panic!("expected universal")
        };
        let FolFormula::ForAll(x, body) = *body else {
            panic!("expected universal")
        };
        let FolFormula::Pred(_, args) = *body else {
            panic!("expected matrix")
        };
        let FolTerm::Func(_, dependencies) = &args[3] else {
            panic!("expected Skolem term")
        };
        assert_eq!(*dependencies, [u, v, x].map(FolTerm::Var));
    }
    #[test]
    fn pnf_lifts_renamed_quantifiers_past_free_occurrences() {
        let p = |name| FolFormula::Pred("p".into(), vec![FolTerm::Var(name)]);
        let f = FolFormula::Implies(
            Box::new(FolFormula::ForAll("x".into(), Box::new(p("x".into())))),
            Box::new(p("x".into())),
        );
        let FolFormula::Exists(bound, body) = f.to_pnf().unwrap() else {
            panic!("antecedent universal becomes existential")
        };
        assert_ne!(bound, "x");
        assert!(matches!(*body, FolFormula::Or(..)));
        assert!(body.free_variables().contains("x"));
    }
}
