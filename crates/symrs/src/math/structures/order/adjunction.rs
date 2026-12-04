//! Finite adjunctions, concept lattices and monotone fixed points.
use super::{Lattice, OrderError, Poset};
use std::collections::BTreeSet;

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

impl Lattice {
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

impl FormalContext {
    pub fn new(
        objects: usize,
        attributes: usize,
        incidence: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, OrderError> {
        let mut object_attributes = vec![BTreeSet::new(); objects];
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
    pub fn concept_lattice(&self) -> ConceptLattice {
        let concepts: Vec<_> =
            std::iter::successors(Some(self.close_extent(&BTreeSet::new())), |c| {
                self.next_concept(c)
            })
            .collect();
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
        let relation = super::FiniteRelation::new(n, pairs).expect("concept IDs are in range");
        let order =
            Lattice::new(Poset::new(relation).expect("extent inclusion is a partial order"))
                .expect("concepts form a complete lattice");
        ConceptLattice { concepts, order }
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
