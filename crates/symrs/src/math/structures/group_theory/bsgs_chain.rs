//! Append-only transversals and Schreier closure for unsigned permutation actions.

use crate::math::permutation_group::Permutation;

#[derive(Clone, Debug)]
pub(super) struct StabilizerChain {
    base: Vec<usize>,
    levels: Vec<Transversal>,
    strong_generators: Vec<Permutation>,
}

impl StabilizerChain {
    pub(super) fn new(degree: usize, generators: &[Permutation], first: Option<usize>) -> Self {
        let mut chain = Self {
            base: Vec::new(),
            levels: Vec::new(),
            strong_generators: Vec::new(),
        };
        let mut pending = Vec::new();
        if let Some(point) = first {
            chain.base.push(point);
            chain.levels.push(Transversal::new(degree, point));
            pending.push(Vec::new());
        }
        let mut images = vec![0; degree];
        for generator in generators {
            images.copy_from_slice(generator.images());
            if let Some(depth) = chain.sift(0, &mut images) {
                chain.insert_residue(depth, &images, &mut pending);
            }
        }
        chain.complete(&mut pending, &mut images);
        chain
    }

    pub(super) fn base(&self) -> &[usize] {
        &self.base
    }

    pub(super) fn strong_generators(&self) -> &[Permutation] {
        &self.strong_generators
    }

    pub(super) fn contains(&self, permutation: &Permutation) -> bool {
        self.sift(0, &mut permutation.images().to_vec()).is_none()
    }

    pub(super) fn without_first(&self) -> Self {
        let point = self.base[0];
        Self {
            base: self.base[1..].to_vec(),
            levels: self.levels[1..].to_vec(),
            strong_generators: self
                .strong_generators
                .iter()
                .filter(|generator| generator.images()[point] == point)
                .cloned()
                .collect(),
        }
    }

    pub(super) fn orbit_sizes(&self) -> impl Iterator<Item = usize> + '_ {
        self.levels.iter().map(|level| level.representatives.len())
    }

    pub(super) fn enumerate_products(&self, degree: usize, elements: &mut Vec<Permutation>) {
        enumerate(Permutation::identity(degree), &self.levels, elements);
    }

    pub(super) fn random_product(
        &self,
        degree: usize,
        mut next_u64: impl FnMut() -> u64,
    ) -> Permutation {
        self.levels
            .iter()
            .fold(Permutation::identity(degree), |prefix, level| {
                let index = random_index(level.representatives.len(), &mut next_u64);
                compose_same_degree(&prefix, &level.representatives[index].forward)
            })
    }

    // A residue at depth i fixes the first i base points. Depth base.len()
    // denotes a nonidentity residue that needs a new base point.
    fn sift(&self, start: usize, images: &mut [usize]) -> Option<usize> {
        for (depth, (&point, level)) in self.base.iter().zip(&self.levels).enumerate().skip(start) {
            let image = images[point];
            if image == point {
                continue;
            }
            let Some(index) = level.by_point[image] else {
                return Some(depth);
            };
            let inverse = level.representatives[index].inverse.images();
            for image in &mut *images {
                *image = inverse[*image];
            }
        }
        images
            .iter()
            .copied()
            .ne(0..images.len())
            .then_some(self.base.len())
    }

    fn insert_residue(
        &mut self,
        depth: usize,
        images: &[usize],
        pending: &mut Vec<Vec<SchreierCursor>>,
    ) {
        if depth == self.base.len() {
            let point = first_moved_point(images)
                .expect("sifting through the full base found a nonidentity residue");
            self.base.push(point);
            self.levels.push(Transversal::new(images.len(), point));
            pending.push(Vec::new());
        }
        let generator = self.strong_generators.len();
        self.strong_generators
            .push(Permutation::new(images.to_vec()).expect("sifting preserves bijectivity"));
        for (level, cursors) in pending[..=depth].iter_mut().enumerate() {
            cursors.push(SchreierCursor {
                generator,
                checked: 0,
            });
            self.levels[level].extend(self.base[level], &self.strong_generators, cursors);
        }
    }

    // Schreier generators only need to be tested once: representatives do
    // not change, and a failed strip becomes successful on inserting its residue.
    fn complete(&mut self, pending: &mut Vec<Vec<SchreierCursor>>, images: &mut [usize]) {
        let mut end = self.base.len();
        while end != 0 {
            let level = end - 1;
            if let Some(depth) = self.schreier_deficit(level, &mut pending[level], images) {
                self.insert_residue(depth, images, pending);
                end = depth + 1;
            } else {
                end = level;
            }
        }
    }

    fn schreier_deficit(
        &self,
        depth: usize,
        pending: &mut [SchreierCursor],
        images: &mut [usize],
    ) -> Option<usize> {
        let point = self.base[depth];
        let level = &self.levels[depth];
        for cursor in pending {
            let generator = self.strong_generators[cursor.generator].images();
            while cursor.checked < level.representatives.len() {
                let origin = cursor.checked;
                cursor.checked += 1;
                let from = level.representatives[origin].forward.images();
                let image = generator[from[point]];
                if origin == 0 && image == point {
                    continue; // This generator already belongs to the next stabilizer.
                }
                let target = level.by_point[image].expect("orbit is closed under its generators");
                let inverse = level.representatives[target].inverse.images();
                for (out, &from_image) in images.iter_mut().zip(from) {
                    *out = inverse[generator[from_image]];
                }
                if let Some(deficit) = self.sift(depth + 1, images) {
                    return Some(deficit);
                }
            }
        }
        None
    }
}

fn first_moved_point(images: &[usize]) -> Option<usize> {
    images
        .iter()
        .enumerate()
        .position(|(point, &image)| point != image)
}

struct SchreierCursor {
    generator: usize,
    checked: usize,
}

#[derive(Clone, Debug)]
struct Transversal {
    by_point: Vec<Option<usize>>,
    representatives: Vec<Representative>,
}

impl Transversal {
    fn new(degree: usize, point: usize) -> Self {
        let mut by_point = vec![None; degree];
        by_point[point] = Some(0);
        Self {
            by_point,
            representatives: vec![Representative::new(Permutation::identity(degree))],
        }
    }

    fn extend(&mut self, point: usize, generators: &[Permutation], cursors: &[SchreierCursor]) {
        let previous_len = self.representatives.len();
        let new_generator = generators
            .last()
            .expect("an orbit is extended after inserting a generator");
        for origin in 0..previous_len {
            self.discover(point, origin, new_generator);
        }
        let mut origin = previous_len;
        while origin < self.representatives.len() {
            for cursor in cursors {
                self.discover(point, origin, &generators[cursor.generator]);
            }
            origin += 1;
        }
    }

    fn discover(&mut self, point: usize, origin: usize, generator: &Permutation) {
        let from = &self.representatives[origin].forward;
        let image = generator.images()[from.images()[point]];
        if self.by_point[image].is_none() {
            self.by_point[image] = Some(self.representatives.len());
            self.representatives
                .push(Representative::new(compose_same_degree(generator, from)));
        }
    }
}

#[derive(Clone, Debug)]
struct Representative {
    forward: Permutation,
    inverse: Permutation,
}

impl Representative {
    fn new(forward: Permutation) -> Self {
        Self {
            inverse: forward.inverse(),
            forward,
        }
    }
}

fn enumerate(prefix: Permutation, levels: &[Transversal], elements: &mut Vec<Permutation>) {
    if let Some((level, rest)) = levels.split_first() {
        for representative in &level.representatives {
            enumerate(
                compose_same_degree(&prefix, &representative.forward),
                rest,
                elements,
            );
        }
    } else {
        elements.push(prefix);
    }
}

fn random_index(len: usize, next_u64: &mut impl FnMut() -> u64) -> usize {
    let bound = len as u64;
    // Discard the first 2^64 mod bound words so each residue has the same count.
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let word = next_u64();
        if word >= threshold {
            return (word % bound) as usize;
        }
    }
}

pub(in super::super) fn compose_same_degree(
    left: &Permutation,
    right: &Permutation,
) -> Permutation {
    left.compose(right)
        .expect("operands belong to the same action domain")
}
