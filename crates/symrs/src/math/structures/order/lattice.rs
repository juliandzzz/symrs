//! Finite lattices, Birkhoff duality and intuitionistic semantics.
use super::{OrderError, Poset};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lattice {
    poset: Poset,
    meets: Vec<Vec<usize>>,
    joins: Vec<Vec<usize>>,
    bottom: usize,
    top: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BirkhoffRepresentation {
    irreducibles: Vec<usize>,
    ideals: Vec<BTreeSet<usize>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeytingAlgebra {
    lattice: Lattice,
    implications: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HeytingFormula {
    Bottom,
    Top,
    Var(usize),
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Implies(Box<Self>, Box<Self>),
}

impl Lattice {
    pub fn new(poset: Poset) -> Result<Self, OrderError> {
        let bottom = poset.least().ok_or(OrderError::NotLattice)?;
        let top = poset.greatest().ok_or(OrderError::NotLattice)?;
        let mut meets = vec![vec![bottom; poset.len()]; poset.len()];
        let mut joins = vec![vec![top; poset.len()]; poset.len()];
        for x in 0..poset.len() {
            for y in 0..=x {
                let meet = extremal(
                    poset.len(),
                    |z| poset.leq(z, x) && poset.leq(z, y),
                    |candidate, z| poset.leq(z, candidate),
                )
                .ok_or(OrderError::NotLattice)?;
                let join = extremal(
                    poset.len(),
                    |z| poset.leq(x, z) && poset.leq(y, z),
                    |candidate, z| poset.leq(candidate, z),
                )
                .ok_or(OrderError::NotLattice)?;
                meets[x][y] = meet;
                meets[y][x] = meet;
                joins[x][y] = join;
                joins[y][x] = join;
            }
        }
        Ok(Self {
            poset,
            meets,
            joins,
            bottom,
            top,
        })
    }
    pub fn poset(&self) -> &Poset {
        &self.poset
    }
    pub const fn bottom(&self) -> usize {
        self.bottom
    }
    pub const fn top(&self) -> usize {
        self.top
    }
    pub fn meet(&self, x: usize, y: usize) -> Option<usize> {
        self.meets.get(x)?.get(y).copied()
    }
    pub fn join(&self, x: usize, y: usize) -> Option<usize> {
        self.joins.get(x)?.get(y).copied()
    }
    pub fn complements(&self, x: usize) -> Result<Vec<usize>, OrderError> {
        self.poset.relation().check_element(x)?;
        Ok((0..self.poset.len())
            .filter(|&y| self.are_complements(x, y))
            .collect())
    }
    pub fn is_distributive(&self) -> bool {
        self.all_triples(|x, y, z| {
            self.meets[x][self.joins[y][z]] == self.joins[self.meets[x][y]][self.meets[x][z]]
        })
    }
    pub fn is_modular(&self) -> bool {
        self.all_triples(|x, y, z| {
            !self.poset.leq(x, z)
                || self.joins[x][self.meets[y][z]] == self.meets[self.joins[x][y]][z]
        })
    }
    pub fn is_boolean(&self) -> bool {
        self.is_distributive()
            && (0..self.poset.len())
                .all(|x| (0..self.poset.len()).any(|y| self.are_complements(x, y)))
    }
    pub fn join_irreducibles(&self) -> Vec<usize> {
        let mut lower_covers = vec![0; self.poset.len()];
        for (_, y) in self.poset.hasse_edges() {
            lower_covers[y] += 1;
        }
        (0..self.poset.len())
            .filter(|&x| lower_covers[x] == 1)
            .collect()
    }
    pub fn birkhoff_representation(&self) -> Result<BirkhoffRepresentation, OrderError> {
        if !self.is_distributive() {
            return Err(OrderError::NotDistributive);
        }
        let irreducibles = self.join_irreducibles();
        let ideals = (0..self.poset.len())
            .map(|x| {
                irreducibles
                    .iter()
                    .copied()
                    .filter(|&j| self.poset.leq(j, x))
                    .collect()
            })
            .collect();
        Ok(BirkhoffRepresentation {
            irreducibles,
            ideals,
        })
    }
    fn all_triples(&self, predicate: impl Fn(usize, usize, usize) -> bool) -> bool {
        let n = self.poset.len();
        (0..n).all(|x| (0..n).all(|y| (0..n).all(|z| predicate(x, y, z))))
    }
    fn are_complements(&self, x: usize, y: usize) -> bool {
        self.meets[x][y] == self.bottom && self.joins[x][y] == self.top
    }
}

impl BirkhoffRepresentation {
    pub fn irreducibles(&self) -> &[usize] {
        &self.irreducibles
    }
    pub fn ideal(&self, element: usize) -> Option<&BTreeSet<usize>> {
        self.ideals.get(element)
    }
    pub fn element(&self, ideal: &BTreeSet<usize>) -> Option<usize> {
        self.ideals.iter().position(|set| set == ideal)
    }
}

impl HeytingAlgebra {
    pub fn new(lattice: Lattice) -> Result<Self, OrderError> {
        if !lattice.is_distributive() {
            return Err(OrderError::NotDistributive);
        }
        let n = lattice.poset.len();
        let implications = (0..n)
            .map(|a| {
                (0..n)
                    .map(|b| {
                        (0..n)
                            .filter(|&c| lattice.poset.leq(lattice.meets[a][c], b))
                            .fold(lattice.bottom, |acc, c| lattice.joins[acc][c])
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            lattice,
            implications,
        })
    }
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }
    pub fn implies(&self, a: usize, b: usize) -> Option<usize> {
        self.implications.get(a)?.get(b).copied()
    }
    pub fn pseudocomplement(&self, a: usize) -> Option<usize> {
        self.implies(a, self.lattice.bottom)
    }
    pub fn verify_axioms(&self) -> bool {
        self.lattice.all_triples(|a, b, c| {
            self.lattice.poset.leq(self.lattice.meets[a][c], b)
                == self.lattice.poset.leq(c, self.implications[a][b])
        })
    }
    pub fn evaluate(
        &self,
        formula: &HeytingFormula,
        assignment: &BTreeMap<usize, usize>,
    ) -> Result<usize, OrderError> {
        use HeytingFormula as F;
        let eval = |f| self.evaluate(f, assignment);
        Ok(match formula {
            F::Bottom => self.lattice.bottom,
            F::Top => self.lattice.top,
            F::Var(i) => {
                let x = *assignment
                    .get(i)
                    .ok_or(OrderError::UnassignedVariable(*i))?;
                self.lattice.poset.relation().check_element(x)?;
                x
            }
            F::Not(a) => self.implications[eval(a)?][self.lattice.bottom],
            F::And(a, b) => self.lattice.meets[eval(a)?][eval(b)?],
            F::Or(a, b) => self.lattice.joins[eval(a)?][eval(b)?],
            F::Implies(a, b) => self.implications[eval(a)?][eval(b)?],
        })
    }
    pub fn verifies_tautology(&self, formula: &HeytingFormula) -> bool {
        let mut vars = BTreeSet::new();
        formula.variables(&mut vars);
        self.all_assignments(
            formula,
            &vars.into_iter().collect::<Vec<_>>(),
            &mut BTreeMap::new(),
        )
    }
    fn all_assignments(
        &self,
        formula: &HeytingFormula,
        vars: &[usize],
        valuation: &mut BTreeMap<usize, usize>,
    ) -> bool {
        let Some((&var, remaining)) = vars.split_first() else {
            return self.evaluate(formula, valuation) == Ok(self.lattice.top);
        };
        (0..self.lattice.poset.len()).all(|x| {
            valuation.insert(var, x);
            self.all_assignments(formula, remaining, valuation)
        })
    }
}
impl HeytingFormula {
    fn variables(&self, vars: &mut BTreeSet<usize>) {
        match self {
            Self::Var(i) => {
                vars.insert(*i);
            }
            Self::Not(a) => a.variables(vars),
            Self::And(a, b) | Self::Or(a, b) | Self::Implies(a, b) => {
                a.variables(vars);
                b.variables(vars);
            }
            Self::Bottom | Self::Top => {}
        }
    }
}
fn extremal(
    n: usize,
    in_set: impl Fn(usize) -> bool,
    dominates: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    let candidate = (0..n)
        .filter(|&x| in_set(x))
        .reduce(|a, b| if dominates(b, a) { b } else { a })?;
    (0..n)
        .all(|x| !in_set(x) || dominates(candidate, x))
        .then_some(candidate)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn birkhoff_on_product_of_chains() {
        let p =
            Poset::from_edges(6, [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]).unwrap();
        let l = Lattice::new(p).unwrap();
        assert!(l.is_modular());
        assert!(!l.is_boolean());
        let rep = l.birkhoff_representation().unwrap();
        assert_eq!(rep.irreducibles(), [1, 2, 3]);
        for x in 0..6 {
            for y in 0..6 {
                let i = rep.ideal(x).unwrap();
                let j = rep.ideal(y).unwrap();
                assert_eq!(rep.element(&(i | j)), l.join(x, y));
                assert_eq!(rep.element(&(i & j)), l.meet(x, y));
            }
        }
    }
    #[test]
    fn modular_diamond_is_not_distributive() {
        let p = Poset::from_edges(5, [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)]).unwrap();
        let l = Lattice::new(p).unwrap();
        assert!(l.is_modular());
        assert_eq!(l.complements(1).unwrap(), [2, 3]);
        assert_eq!(
            l.birkhoff_representation(),
            Err(OrderError::NotDistributive)
        );
    }
    #[test]
    fn three_element_heyting_chain_refutes_excluded_middle() {
        use HeytingFormula as F;
        let a = HeytingAlgebra::new(
            Lattice::new(Poset::from_edges(3, [(0, 1), (1, 2)]).unwrap()).unwrap(),
        )
        .unwrap();
        let p = Box::new(F::Var(0));
        assert!(a.verify_axioms());
        assert_eq!(a.pseudocomplement(1), Some(0));
        assert_eq!(
            a.evaluate(
                &F::Or(p.clone(), Box::new(F::Not(p.clone()))),
                &BTreeMap::from([(0, 1)])
            )
            .unwrap(),
            1
        );
        assert!(a.verifies_tautology(&F::Implies(
            p.clone(),
            Box::new(F::Not(Box::new(F::Not(p))))
        )));
    }
}
