//! Cyclic lists of darts used while constructing a rotation system.

/// Dart 2e is at DFS arc e's tail, and dart 2e+1 at its head.
pub(super) struct DartRotation {
    first: Vec<Option<usize>>,
    next: Vec<usize>,
    previous: Vec<usize>,
}

impl DartRotation {
    pub(super) fn from_outgoing(outgoing: &[Vec<usize>], arc_count: usize) -> Self {
        let mut rotation = Self {
            first: vec![None; outgoing.len()],
            next: vec![0; 2 * arc_count],
            previous: vec![0; 2 * arc_count],
        };
        for (v, arcs) in outgoing.iter().enumerate() {
            for &id in arcs.iter().rev() {
                rotation.prepend(v, 2 * id);
            }
        }
        rotation
    }

    pub(super) fn prepend(&mut self, vertex: usize, dart: usize) {
        if let Some(first) = self.first[vertex] {
            self.insert_before(first, dart);
        } else {
            self.next[dart] = dart;
            self.previous[dart] = dart;
        }
        self.first[vertex] = Some(dart);
    }

    pub(super) fn insert_before(&mut self, reference: usize, dart: usize) {
        self.insert_after(self.previous[reference], dart);
    }

    pub(super) fn insert_after(&mut self, reference: usize, dart: usize) {
        let next = self.next[reference];
        self.next[reference] = dart;
        self.previous[next] = dart;
        self.next[dart] = next;
        self.previous[dart] = reference;
    }

    pub(super) fn into_neighbors(self, neighbor: impl Fn(usize) -> usize) -> Vec<Vec<usize>> {
        self.first
            .into_iter()
            .map(|first| {
                let mut row = Vec::new();
                if let Some(first) = first {
                    let mut dart = first;
                    loop {
                        row.push(neighbor(dart));
                        dart = self.next[dart];
                        if dart == first {
                            break;
                        }
                    }
                }
                row
            })
            .collect()
    }
}
