//! Bounded clausal conversion and canonical literal sets.
use super::{FolError, FolFormula, FolSubstitution, FolTerm, spend, syntax::FreshSymbols};
use std::collections::BTreeSet;
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FolAtom {
    Pred(String, Vec<FolTerm>),
    Eq(FolTerm, FolTerm),
}
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FolLiteral {
    positive: bool,
    atom: FolAtom,
}
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FolClause(BTreeSet<FolLiteral>);

/// Converts the universal closure of a formula to clauses over a fresh Skolem signature.
pub fn clausal_form(formula: &FolFormula, max_work: usize) -> Result<Vec<FolClause>, FolError> {
    let mut budget = symrs_core::WorkGuard::with_limit(Some(max_work));
    let skolem = formula.skolemize_bounded(&mut budget)?;
    let mut matrix = &skolem;
    while let FolFormula::ForAll(_, body) = matrix {
        matrix = body;
    }
    Ok(distribute(matrix, &mut budget)?.into_iter().collect())
}
impl FolLiteral {
    pub fn new(positive: bool, atom: FolAtom) -> Self {
        let atom = match atom {
            FolAtom::Eq(a, b) if b < a => FolAtom::Eq(b, a),
            _ => atom,
        };
        Self { positive, atom }
    }
    pub const fn is_positive(&self) -> bool {
        self.positive
    }
    pub fn atom(&self) -> &FolAtom {
        &self.atom
    }
    pub fn complement(&self) -> Self {
        Self::new(!self.positive, self.atom.clone())
    }
    pub(super) fn from_nnf(formula: &FolFormula) -> Option<Self> {
        let (positive, atom) = if let FolFormula::Not(atom) = formula {
            (false, atom.as_ref())
        } else {
            (true, formula)
        };
        let atom = match atom {
            FolFormula::Pred(name, args) => FolAtom::Pred(name.clone(), args.clone()),
            FolFormula::Eq(a, b) => FolAtom::Eq(a.clone(), b.clone()),
            _ => return None,
        };
        Some(Self::new(positive, atom))
    }
    pub(super) fn substitute(&self, sigma: &FolSubstitution) -> Self {
        let atom = match &self.atom {
            FolAtom::Pred(name, args) => FolAtom::Pred(
                name.clone(),
                args.iter().map(|t| t.substitute(sigma)).collect(),
            ),
            FolAtom::Eq(a, b) => FolAtom::Eq(a.substitute(sigma), b.substitute(sigma)),
        };
        Self::new(self.positive, atom)
    }
}
impl FolClause {
    pub fn new(literals: impl IntoIterator<Item = FolLiteral>) -> Self {
        Self(literals.into_iter().collect())
    }
    pub fn literals(&self) -> &BTreeSet<FolLiteral> {
        &self.0
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn variables(&self) -> BTreeSet<String> {
        let mut vars = BTreeSet::new();
        for l in &self.0 {
            for term in l.atom.terms() {
                term.collect_variables(&mut vars);
            }
        }
        vars
    }
    pub fn substitute(&self, sigma: &FolSubstitution) -> Self {
        Self::new(self.0.iter().map(|l| l.substitute(sigma)))
    }
    pub fn is_tautology(&self) -> bool {
        self.0.iter().any(|l| {
            self.0.contains(&l.complement())
                || (l.positive && matches!(&l.atom,FolAtom::Eq(a,b) if a == b))
        })
    }
    pub(super) fn disjoint_from(&self, other: &Self) -> Self {
        let vars = self.variables();
        let mut names = FreshSymbols::new("__right", &vars | &other.variables());
        let sigma = vars
            .into_iter()
            .map(|name| (name, FolTerm::Var(names.next())))
            .collect();
        self.substitute(&sigma)
    }
    pub(super) fn normalize_variables(&self) -> Self {
        let mut sigma = FolSubstitution::new();
        for literal in &self.0 {
            for term in literal.atom.terms() {
                rename_variables(term, &mut sigma);
            }
        }
        self.substitute(&sigma)
    }
}
impl FolAtom {
    pub(super) fn terms(&self) -> Vec<&FolTerm> {
        match self {
            Self::Pred(_, args) => args.iter().collect(),
            Self::Eq(a, b) => vec![a, b],
        }
    }
}
fn rename_variables(term: &FolTerm, sigma: &mut FolSubstitution) {
    match term {
        FolTerm::Var(name) => {
            let index = sigma.len();
            sigma
                .entry(name.clone())
                .or_insert_with(|| FolTerm::Var(format!("v{index:08}")));
        }
        FolTerm::Func(_, args) => {
            for arg in args {
                rename_variables(arg, sigma);
            }
        }
    }
}
fn distribute(
    f: &FolFormula,
    budget: &mut symrs_core::WorkGuard,
) -> Result<BTreeSet<FolClause>, FolError> {
    spend(budget, 1, "CNF work")?;
    Ok(match f {
        FolFormula::And(a, b) => &distribute(a, budget)? | &distribute(b, budget)?,
        FolFormula::Or(a, b) => {
            let left = distribute(a, budget)?;
            let right = distribute(b, budget)?;
            spend(
                budget,
                left.len()
                    .checked_mul(right.len())
                    .ok_or(FolError::Limit("CNF work"))?,
                "CNF work",
            )?;
            let mut clauses = BTreeSet::new();
            for a in &left {
                for b in &right {
                    let merged = FolClause(&a.0 | &b.0);
                    if !merged.is_tautology() {
                        clauses.insert(merged);
                    }
                }
            }
            clauses
        }
        _ => {
            let literal = FolLiteral::from_nnf(f)
                .expect("Skolem matrix has only propositional connectives and literals");
            let clause = FolClause::new([literal]);
            if clause.is_tautology() {
                BTreeSet::new()
            } else {
                BTreeSet::from([clause])
            }
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distribution_preserves_clauses_and_eliminates_tautologies() {
        let p = Box::new(FolFormula::Pred("p".into(), vec![]));
        let q = Box::new(FolFormula::Pred("q".into(), vec![]));
        let f = FolFormula::Or(
            Box::new(FolFormula::And(p.clone(), q)),
            Box::new(FolFormula::Not(p)),
        );
        let clauses = clausal_form(&f, 100).unwrap();
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].literals().len(), 2);
        assert_eq!(
            clausal_form(&f, 1),
            Err(FolError::Limit("normal form work"))
        );
    }
    #[test]
    fn nested_biconditionals_exhaust_the_normalization_budget_before_cnf() {
        let p = FolFormula::Pred("p".into(), vec![]);
        let input = (0..30).fold(p.clone(), |left, _| {
            FolFormula::Iff(Box::new(left), Box::new(p.clone()))
        });
        assert_eq!(
            clausal_form(&input, 1000),
            Err(FolError::Limit("normal form work"))
        );
    }
}
