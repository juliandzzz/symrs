//! Certified regular abelian sections of a permutation action.

use super::{commute, compose_same_degree, conjugate};
use crate::Cancelled;
use crate::math::permutation_group::Permutation;

/// A commuting, transitive group T acts regularly: a translation fixing the
/// origin fixes every point. Store one edge per point, not a permutation pair.
#[derive(Clone, Debug)]
pub(super) struct RegularOrbit {
    points: Vec<usize>,
    incoming: Vec<Option<usize>>,
    translations: Vec<Permutation>,
    inverses: Vec<Permutation>,
    probes: Vec<usize>,
    complement_len: usize,
}

impl RegularOrbit {
    // A nonidentity translation moves every point of this orbit and fixes
    // its complement. Look for such elements before choosing transporters:
    // two lifts of the same linear action can differ by a translation.
    pub(super) fn discover(
        origin: usize,
        support: &[bool],
        generators: &[Permutation],
    ) -> Result<Option<Self>, Cancelled> {
        let mut orbit = Self::new(origin, support);
        let conjugators = Self::conjugators(generators)?;
        for (seed, _) in &conjugators {
            crate::check_cancelled()?;
            if orbit.try_seed(seed, support, &conjugators)? {
                return Ok(Some(orbit));
            }
        }
        // Reversing a product gives a conjugate; reversing a quotient
        // gives its inverse. Neither adds a new normal closure.
        for (i, (left, inverse)) in conjugators.iter().enumerate() {
            for (right, _) in &conjugators[i..] {
                crate::check_cancelled()?;
                for factor in [*left, inverse] {
                    if orbit.contains(factor.images()[right.images()[origin]]) {
                        continue;
                    }
                    let product = compose_same_degree(factor, right);
                    if orbit.try_seed(&product, support, &conjugators)? {
                        return Ok(Some(orbit));
                    }
                }
            }
        }
        Ok(None)
    }

    // Unlike speculative seeds, every deficit already inserted at a dense
    // level must belong to T before its old representatives can be dropped.
    pub(super) fn normal_closure<'a>(
        origin: usize,
        support: &[bool],
        seeds: impl Iterator<Item = &'a Permutation>,
        generators: &[Permutation],
    ) -> Result<Option<Self>, Cancelled> {
        let mut orbit = Self::new(origin, support);
        for t in seeds {
            if orbit.probes.iter().any(|&p| t.images()[p] != p) || !orbit.centralizes(t) {
                return Ok(None);
            }
            // Each seed is a stabilizer deficit and must enlarge the orbit.
            let image = t.images()[origin];
            if orbit.contains(image) {
                return Ok(None);
            }
            orbit.adjoin(t.clone())?;
        }
        let conjugators = Self::conjugators(generators)?;
        Ok((orbit.extend_by_conjugates(&conjugators)? && orbit.is_transitive()).then_some(orbit))
    }

    fn new(origin: usize, support: &[bool]) -> Self {
        let degree = support.len();
        let complement: Vec<_> = (0..degree).filter(|&p| !support[p]).collect();
        Self {
            points: vec![origin],
            incoming: vec![None; degree],
            translations: Vec::new(),
            inverses: Vec::new(),
            complement_len: complement.len(),
            probes: complement,
        }
    }

    // Use the same canonical order for collecting seeds and closing them.
    // Cache the inverses across trials, including unsuccessful products.
    fn conjugators(
        generators: &[Permutation],
    ) -> Result<Vec<(&Permutation, Permutation)>, Cancelled> {
        let mut ordered: Vec<_> = generators.iter().collect();
        ordered.sort_unstable_by(|a, b| a.images().cmp(b.images()));
        ordered.dedup();
        ordered
            .into_iter()
            .map(|g| {
                crate::check_cancelled()?;
                Ok((g, g.inverse()))
            })
            .collect()
    }

    fn try_seed(
        &mut self,
        seed: &Permutation,
        support: &[bool],
        conjugators: &[(&Permutation, Permutation)],
    ) -> Result<bool, Cancelled> {
        if self.contains(seed.images()[self.points[0]])
            || seed
                .images()
                .iter()
                .enumerate()
                .any(|(p, &q)| (p != q) != support[p])
            || !self.centralizes(seed)
        {
            return Ok(false);
        }
        // A failed normality check must not poison later independent seeds.
        let mut trial = self.clone();
        trial.adjoin(seed.clone())?;
        if !trial.extend_by_conjugates(conjugators)? {
            return Ok(false);
        }
        *self = trial;
        Ok(self.is_transitive())
    }

    fn is_transitive(&self) -> bool {
        self.points.len() == self.incoming.len() - self.complement_len
    }

    fn extend_by_conjugates(
        &mut self,
        conjugators: &[(&Permutation, Permutation)],
    ) -> Result<bool, Cancelled> {
        let origin = self.points[0];
        let mut i = 0;
        while i < self.translations.len() && !self.is_transitive() {
            for (g, inverse) in conjugators {
                crate::check_cancelled()?;
                let t = &self.translations[i];
                let image = g.images()[t.images()[inverse.images()[origin]]];
                if self.contains(image) {
                    continue;
                }
                let conjugated = conjugate(g, t, inverse);
                if !self.centralizes(&conjugated) {
                    return Ok(false);
                }
                self.adjoin(conjugated)?;
            }
            i += 1;
        }
        // Recheck even conjugates skipped during discovery. Once transitive,
        // the centralizer of the abelian action on its support is T itself:
        // a commuting permutation is determined by the image of the origin.
        for (g, inverse) in conjugators {
            for t in &self.translations {
                crate::check_cancelled()?;
                if !self.centralizes(&conjugate(g, t, inverse)) {
                    return Ok(false);
                }
            }
        }
        if self.is_transitive() {
            self.probes.push(origin);
            self.probes
                .extend(self.translations.iter().map(|t| t.images()[origin]));
        }
        Ok(true)
    }

    fn centralizes(&self, permutation: &Permutation) -> bool {
        self.translations.iter().all(|t| commute(t, permutation))
    }

    fn adjoin(&mut self, translation: Permutation) -> Result<(), Cancelled> {
        let previous = self.points.len();
        let index = self.translations.len();
        self.inverses.push(translation.inverse());
        self.translations.push(translation);
        let mut cursor = 0;
        while cursor < self.points.len() {
            crate::check_cancelled()?;
            let start = if cursor < previous { index } else { 0 };
            for i in start..=index {
                let image = self.translations[i].images()[self.points[cursor]];
                if !self.contains(image) {
                    self.incoming[image] = Some(i);
                    self.points.push(image);
                }
            }
            cursor += 1;
        }
        Ok(())
    }

    fn contains(&self, point: usize) -> bool {
        point == self.points[0] || self.incoming[point].is_some()
    }

    pub(super) fn points(&self) -> &[usize] {
        &self.points
    }

    // Promotion of a partially built dense level can reuse existing generators.
    pub(super) fn complete_strong_generators(&self, strong: &mut Vec<Permutation>) {
        for t in &self.translations {
            if !strong.contains(t) {
                strong.push(t.clone());
            }
        }
    }

    #[cfg(test)]
    pub(super) fn stored_pairs(&self) -> usize {
        self.translations.len()
    }

    // Translation u is determined by u(o). Propagate it once over the tree:
    // u(t(x)) = t(u(x)), even if the tree is a single cycle-length path.
    fn translation(&self, image: usize) -> Vec<usize> {
        let mut images: Vec<_> = (0..self.incoming.len()).collect();
        images[self.points[0]] = image;
        for &point in &self.points[1..] {
            let i = self.incoming[point].expect("non-root point has a tree edge");
            let parent = self.inverses[i].images()[point];
            images[point] = self.translations[i].images()[images[parent]];
        }
        images
    }

    pub(super) fn strip(&self, images: &mut [usize], domain: impl Iterator<Item = usize>) -> bool {
        let origin = self.points[0];
        let mut point = images[origin];
        if point == origin {
            return true;
        }
        if !self.contains(point) {
            return false;
        }
        let mut preimage = origin;
        while let Some(i) = self.incoming[point] {
            let inverse = self.inverses[i].images();
            preimage = inverse[preimage];
            point = inverse[point];
        }
        let inverse = self.translation(preimage);
        for p in domain {
            images[p] = inverse[images[p]];
        }
        true
    }

    pub(super) fn multiply(&self, prefix: &Permutation, point: usize) -> Permutation {
        let mut product = self.translation(point);
        for image in &mut product {
            *image = prefix.images()[*image];
        }
        Permutation::new(product).expect("products of translations are bijective")
    }

    pub(super) fn probes(&self) -> impl Iterator<Item = usize> + '_ {
        self.probes.iter().copied()
    }

    // For g normalizing T, g t g^-1 is the unique translation taking g(o)
    // to g(t(o)). Thus these equalities prove g centralizes T on the orbit.
    pub(super) fn is_translation(&self, images: &[usize]) -> bool {
        let origin = self.points[0];
        self.probes[..self.complement_len]
            .iter()
            .all(|&p| images[p] == p)
            && self
                .translations
                .iter()
                .all(|t| images[t.images()[origin]] == t.images()[images[origin]])
    }
}
