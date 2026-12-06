//! Binary relations over a fixed finite labeled carrier.
use super::OrderError;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteRelation {
    labels: Vec<String>,
    matrix: Vec<Vec<bool>>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EquivalenceQuotient {
    pub classes: Vec<Vec<usize>>,
    pub class_of: Vec<usize>,
}

impl FiniteRelation {
    pub fn new(
        size: usize,
        pairs: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, OrderError> {
        Self::with_labels((0..size).map(|id| id.to_string()).collect(), pairs)
    }
    pub fn with_labels(
        labels: Vec<String>,
        pairs: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, OrderError> {
        if labels.iter().collect::<BTreeSet<_>>().len() != labels.len() {
            return Err(OrderError::DuplicateLabels);
        }
        let mut relation = Self::from_predicate(labels, |_, _| false);
        for (x, y) in pairs {
            relation.check_element(x)?;
            relation.check_element(y)?;
            relation.matrix[x][y] = true;
        }
        Ok(relation)
    }
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
    pub fn labels(&self) -> &[String] {
        &self.labels
    }
    pub fn contains(&self, x: usize, y: usize) -> bool {
        self.matrix
            .get(x)
            .and_then(|row| row.get(y))
            .copied()
            .unwrap_or(false)
    }
    pub fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.len()).flat_map(move |x| {
            (0..self.len()).filter_map(move |y| self.matrix[x][y].then_some((x, y)))
        })
    }
    /// Returns `self ∘ before`: first follow `before`, then `self`.
    pub fn compose(&self, before: &Self) -> Result<Self, OrderError> {
        if self.labels != before.labels {
            return Err(OrderError::DifferentCarriers);
        }
        Ok(Self::from_predicate(self.labels.clone(), |x, y| {
            (0..self.len()).any(|z| before.matrix[x][z] && self.matrix[z][y])
        }))
    }
    pub fn converse(&self) -> Self {
        Self::from_predicate(self.labels.clone(), |x, y| self.matrix[y][x])
    }
    pub fn reflexive_closure(&self) -> Self {
        Self::from_predicate(self.labels.clone(), |x, y| x == y || self.matrix[x][y])
    }
    pub fn symmetric_closure(&self) -> Self {
        Self::from_predicate(self.labels.clone(), |x, y| {
            self.matrix[x][y] || self.matrix[y][x]
        })
    }
    pub fn transitive_closure(&self) -> Self {
        let mut closure = self.clone();
        for z in 0..self.len() {
            for x in 0..self.len() {
                if closure.matrix[x][z] {
                    for y in 0..self.len() {
                        closure.matrix[x][y] |= closure.matrix[z][y];
                    }
                }
            }
        }
        closure
    }
    pub fn is_reflexive(&self) -> bool {
        (0..self.len()).all(|x| self.matrix[x][x])
    }
    pub fn is_symmetric(&self) -> bool {
        self.pairs().all(|(x, y)| self.matrix[y][x])
    }
    pub fn is_antisymmetric(&self) -> bool {
        self.pairs().all(|(x, y)| x == y || !self.matrix[y][x])
    }
    pub fn is_transitive(&self) -> bool {
        self.pairs()
            .all(|(x, y)| (0..self.len()).all(|z| !self.matrix[y][z] || self.matrix[x][z]))
    }
    pub fn is_equivalence(&self) -> bool {
        self.is_reflexive() && self.is_symmetric() && self.is_transitive()
    }
    pub fn is_partial_order(&self) -> bool {
        self.is_reflexive() && self.is_antisymmetric() && self.is_transitive()
    }
    pub fn is_total_order(&self) -> bool {
        self.is_partial_order()
            && (0..self.len()).all(|x| (0..x).all(|y| self.matrix[x][y] || self.matrix[y][x]))
    }
    pub fn equivalence_quotient(&self) -> Result<EquivalenceQuotient, OrderError> {
        if !self.is_equivalence() {
            return Err(OrderError::NotEquivalence);
        }
        let mut classes = Vec::new();
        let mut class_of = vec![usize::MAX; self.len()];
        for x in 0..self.len() {
            if class_of[x] != usize::MAX {
                continue;
            }
            let class: Vec<_> = (x..self.len()).filter(|&y| self.matrix[x][y]).collect();
            for &y in &class {
                class_of[y] = classes.len();
            }
            classes.push(class);
        }
        Ok(EquivalenceQuotient { classes, class_of })
    }
    pub(super) fn check_element(&self, element: usize) -> Result<(), OrderError> {
        if element >= self.len() {
            return Err(OrderError::UnknownElement(element));
        }
        Ok(())
    }
    fn from_predicate(
        labels: Vec<String>,
        mut predicate: impl FnMut(usize, usize) -> bool,
    ) -> Self {
        let matrix = (0..labels.len())
            .map(|x| (0..labels.len()).map(|y| predicate(x, y)).collect())
            .collect();
        Self { labels, matrix }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relation_algebra_and_equivalence_quotient() {
        let r = FiniteRelation::new(4, [(0, 1), (1, 2)]).unwrap();
        assert_eq!(r.compose(&r).unwrap().pairs().collect::<Vec<_>>(), [(0, 2)]);
        assert_eq!(r.converse().converse(), r);
        assert!(r.transitive_closure().contains(0, 2));
        assert!(!r.transitive_closure().contains(0, 0));
        let q = r
            .symmetric_closure()
            .reflexive_closure()
            .transitive_closure()
            .equivalence_quotient()
            .unwrap();
        assert_eq!(q.classes, [vec![0, 1, 2], vec![3]]);
        assert_eq!(q.class_of, [0, 0, 0, 1]);
    }
}
