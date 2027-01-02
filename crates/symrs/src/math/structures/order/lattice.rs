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

    pub fn lfp(&self, map: &[usize]) -> Result<FixedPoint, OrderError> {
        self.iterate_fixed_point(map, self.bottom())
    }
    pub fn gfp(&self, map: &[usize]) -> Result<FixedPoint, OrderError> {
        self.iterate_fixed_point(map, self.top())
    }
    fn iterate_fixed_point(&self, map: &[usize], mut x: usize) -> Result<FixedPoint, OrderError> {
        let order = self.poset();
        check_map(map, order, order)?;
        if !order
            .relation()
            .pairs()
            .all(|(a, b)| order.leq(map[a], map[b]))
        {
            return Err(OrderError::NotMonotone);
        }
        let mut trace = vec![x];
        while map[x] != x {
            x = map[x];
            trace.push(x);
        }
        Ok(FixedPoint { value: x, trace })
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaloisConnection {
    forward: Vec<usize>,
    backward: Vec<usize>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FixedPoint {
    pub value: usize,
    pub trace: Vec<usize>,
}

/// Suggested enumeration budget for [`FormalContext::try_concept_lattice`].
pub const DEFAULT_MAX_CONCEPTS: usize = 512;

// Even a sparse context can materialize all attributes or objects in a single closure.
const MAX_CONTEXT_DIMENSION: usize = 1_000_000;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormalContext {
    object_attributes: Vec<BTreeSet<usize>>,
    attribute_count: usize,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Concept {
    pub extent: BTreeSet<usize>,
    pub intent: BTreeSet<usize>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConceptLattice {
    concepts: Vec<Concept>,
    order: Lattice,
}

impl GaloisConnection {
    pub fn new(
        left: &Poset,
        right: &Poset,
        forward: Vec<usize>,
        backward: Vec<usize>,
    ) -> Result<Self, OrderError> {
        check_map(&forward, left, right)?;
        check_map(&backward, right, left)?;
        for (x, &fx) in forward.iter().enumerate() {
            for (y, &gy) in backward.iter().enumerate() {
                if right.leq(fx, y) != left.leq(x, gy) {
                    return Err(OrderError::NotAdjoint);
                }
            }
        }
        Ok(Self { forward, backward })
    }
    pub fn forward(&self, x: usize) -> Option<usize> {
        self.forward.get(x).copied()
    }
    pub fn backward(&self, y: usize) -> Option<usize> {
        self.backward.get(y).copied()
    }
    pub fn closure(&self, x: usize) -> Option<usize> {
        self.backward(self.forward(x)?)
    }
    pub fn kernel(&self, y: usize) -> Option<usize> {
        self.forward(self.backward(y)?)
    }
}

impl FormalContext {
    /// Each axis is limited to 1,000,000 elements, including when the other is empty.
    pub fn new(
        objects: usize,
        attributes: usize,
        incidence: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, OrderError> {
        if objects.max(attributes) > MAX_CONTEXT_DIMENSION {
            return Err(OrderError::ContextLimit);
        }
        let mut object_attributes = Vec::new();
        object_attributes
            .try_reserve_exact(objects)
            .map_err(|_| OrderError::ContextLimit)?;
        object_attributes.resize_with(objects, BTreeSet::new);
        for (x, a) in incidence {
            let row = object_attributes
                .get_mut(x)
                .ok_or(OrderError::UnknownElement(x))?;
            if a >= attributes {
                return Err(OrderError::UnknownElement(a));
            }
            row.insert(a);
        }
        Ok(Self {
            object_attributes,
            attribute_count: attributes,
        })
    }
    /// Enumerates all concepts without a budget. For untrusted inputs use
    /// [`Self::try_concept_lattice`] instead.
    pub fn concept_lattice(&self) -> ConceptLattice {
        ConceptLattice::from_concepts(self.concepts().collect())
            .expect("concepts ordered by extent inclusion form a complete lattice")
    }
    /// Returns [`OrderError::ConceptLimit`] if enumeration exceeds `max_concepts`,
    /// before building the quadratic relation and lattice tables.
    pub fn try_concept_lattice(&self, max_concepts: usize) -> Result<ConceptLattice, OrderError> {
        if max_concepts == 0 {
            return Err(OrderError::ConceptLimit);
        }
        let concepts: Vec<_> = self.concepts().take(max_concepts).collect();
        // NextClosure ends at the full extent; a proper prefix is not a lattice result.
        if concepts
            .last()
            .is_none_or(|c| c.extent.len() != self.object_attributes.len())
        {
            return Err(OrderError::ConceptLimit);
        }
        ConceptLattice::from_concepts(concepts)
    }
    fn concepts(&self) -> impl Iterator<Item = Concept> {
        std::iter::successors(Some(self.close_extent(&BTreeSet::new())), move |c| {
            self.next_concept(c)
        })
    }
    fn next_concept(&self, current: &Concept) -> Option<Concept> {
        for j in (0..self.object_attributes.len())
            .rev()
            .filter(|j| !current.extent.contains(j))
        {
            let seed = current.extent.range(..j).copied().chain([j]).collect();
            let candidate = self.close_extent(&seed);
            if candidate.extent.range(..j).eq(current.extent.range(..j)) {
                return Some(candidate);
            }
        }
        None
    }
    fn close_extent(&self, seed: &BTreeSet<usize>) -> Concept {
        let intent: BTreeSet<_> = (0..self.attribute_count)
            .filter(|a| seed.iter().all(|&x| self.object_attributes[x].contains(a)))
            .collect();
        let extent = self
            .object_attributes
            .iter()
            .enumerate()
            .filter_map(|(x, attributes)| intent.is_subset(attributes).then_some(x))
            .collect();
        Concept { extent, intent }
    }
}
impl ConceptLattice {
    pub fn concepts(&self) -> &[Concept] {
        &self.concepts
    }
    pub fn lattice(&self) -> &Lattice {
        &self.order
    }
    /// Moves out the order and its concepts in element-ID order.
    pub fn into_parts(self) -> (Lattice, Vec<Concept>) {
        (self.order, self.concepts)
    }
    fn from_concepts(concepts: Vec<Concept>) -> Result<Self, OrderError> {
        let n = concepts.len();
        let pairs = (0..n).flat_map(|x| {
            let concepts = &concepts;
            (0..n).filter_map(move |y| {
                concepts[x]
                    .extent
                    .is_subset(&concepts[y].extent)
                    .then_some((x, y))
            })
        });
        let relation = super::FiniteRelation::new(n, pairs)?;
        let order = Lattice::new(Poset::new(relation)?)?;
        Ok(Self { concepts, order })
    }
}
fn check_map(map: &[usize], domain: &Poset, codomain: &Poset) -> Result<(), OrderError> {
    if map.len() != domain.len() || map.iter().any(|&y| y >= codomain.len()) {
        return Err(OrderError::InvalidMap);
    }
    Ok(())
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

#[cfg(test)]
mod adjunction_tests {
    use super::*;
    #[test]
    fn adjunction_gives_idempotent_closure_and_kernel() {
        let left = Poset::from_edges(4, [(0, 1), (1, 2), (2, 3)]).unwrap();
        let right = Poset::from_edges(3, [(0, 1), (1, 2)]).unwrap();
        let adj = GaloisConnection::new(&left, &right, vec![0, 2, 2, 2], vec![0, 0, 3]).unwrap();
        for x in 0..4 {
            let z = adj.closure(x).unwrap();
            assert!(left.leq(x, z));
            assert_eq!(adj.closure(z), Some(z));
        }
        for y in 0..3 {
            let z = adj.kernel(y).unwrap();
            assert!(right.leq(z, y));
            assert_eq!(adj.kernel(z), Some(z));
        }
        assert_eq!(
            GaloisConnection::new(&left, &right, vec![0, 1, 2, 2], vec![0, 0, 3]),
            Err(OrderError::NotAdjoint)
        );
    }
    #[test]
    fn context_rejects_oversized_axes_even_when_the_other_is_empty() {
        for size in [MAX_CONTEXT_DIMENSION + 1, usize::MAX] {
            assert_eq!(
                FormalContext::new(size, 0, []),
                Err(OrderError::ContextLimit)
            );
            assert_eq!(
                FormalContext::new(0, size, []),
                Err(OrderError::ContextLimit)
            );
        }
    }
    #[test]
    fn empty_context_has_one_concept_even_with_no_incidence() {
        for (objects, attributes) in [(0, 0), (3, 0), (0, 3)] {
            let context = FormalContext::new(objects, attributes, []).unwrap();
            assert_eq!(
                context.try_concept_lattice(0),
                Err(OrderError::ConceptLimit)
            );
            let (order, concepts) = context.try_concept_lattice(1).unwrap().into_parts();
            assert_eq!(order.poset().len(), 1);
            assert_eq!(concepts.len(), 1);
            assert_eq!(concepts[0].extent, (0..objects).collect());
            assert_eq!(concepts[0].intent, (0..attributes).collect());
        }
    }
    #[test]
    fn concept_budget_is_inclusive_and_preserves_concept_ids() {
        let context = FormalContext::new(2, 2, [(0, 1), (1, 0)]).unwrap();
        assert_eq!(
            context.try_concept_lattice(3),
            Err(OrderError::ConceptLimit)
        );
        let expected = context.concept_lattice();
        for limit in [4, usize::MAX] {
            let (order, concepts) = context.try_concept_lattice(limit).unwrap().into_parts();
            assert_eq!(&order, expected.lattice());
            assert_eq!(concepts, expected.concepts());
        }
    }
    #[test]
    fn default_budget_stops_exponential_concept_enumeration() {
        use crate::math::order::DEFAULT_MAX_CONCEPTS;

        let incidence =
            (0..24).flat_map(|x| (0..24).filter_map(move |y| (x != y).then_some((x, y))));
        let context = FormalContext::new(24, 24, incidence).unwrap();
        assert_eq!(DEFAULT_MAX_CONCEPTS, 512);
        assert_eq!(
            context.try_concept_lattice(DEFAULT_MAX_CONCEPTS),
            Err(OrderError::ConceptLimit)
        );
    }
    #[test]
    fn concept_lattice_of_inequality_context_is_boolean() {
        let c = FormalContext::new(
            3,
            3,
            (0..3).flat_map(|x| (0..3).filter_map(move |y| (x != y).then_some((x, y)))),
        )
        .unwrap()
        .concept_lattice();
        assert_eq!(c.concepts().len(), 8);
        assert!(c.lattice().is_boolean());
        for concept in c.concepts() {
            assert_eq!(concept.extent.len() + concept.intent.len(), 3);
        }
    }
    #[test]
    fn tarski_iterations_approach_extreme_fixed_points() {
        let l =
            Lattice::new(Poset::from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)]).unwrap()).unwrap();
        let f = [1, 1, 2, 3, 3];
        assert_eq!(
            l.lfp(&f).unwrap(),
            FixedPoint {
                value: 1,
                trace: vec![0, 1]
            }
        );
        assert_eq!(
            l.gfp(&f).unwrap(),
            FixedPoint {
                value: 3,
                trace: vec![4, 3]
            }
        );
        assert_eq!(l.lfp(&[4, 3, 2, 1, 0]), Err(OrderError::NotMonotone));
    }
}
