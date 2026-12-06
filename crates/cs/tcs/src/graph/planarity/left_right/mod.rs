//! Brandes's Left-Right planarity algorithm, implemented from Algorithms 1–6 in
//! [The Left-Right Planarity Test](https://uni-konstanz.de/algo/publications/b-lrpt-sub.pdf).

use std::cmp::Ordering;

mod rotation;

use rotation::DartRotation;

pub(super) struct LeftRightEmbedding {
    forest: Forest,
    partition: ConflictStack,
}

/// Tests one graph in linear time and retains the data needed to build a rotation.
pub(super) fn analyze(order: usize, edges: &[(usize, usize)]) -> Option<LeftRightEmbedding> {
    if order > 2 && edges.len() > 3 * order - 6 {
        return None;
    }
    let mut forest = Forest::orient(order, edges);
    forest.sort_outgoing(None);
    let partition = ConflictStack::test(&forest)?;
    Some(LeftRightEmbedding { forest, partition })
}

impl LeftRightEmbedding {
    pub(super) fn rotations(self) -> Vec<Vec<usize>> {
        let Self {
            mut forest,
            partition,
        } = self;
        let left = partition.resolve_sides();
        forest.sort_outgoing(Some(&left));
        forest.embed(&left)
    }
}

type ArcId = usize;

#[derive(Clone, Copy)]
struct Arc {
    tail: usize,
    head: usize,
    low: usize,
    second_low: usize,
}

struct Forest {
    arcs: Vec<Arc>,
    roots: Vec<usize>,
    height: Vec<usize>,
    parent: Vec<Option<ArcId>>,
    outgoing: Vec<Vec<ArcId>>,
}

struct Frame {
    vertex: usize,
    next: usize,
}

impl Frame {
    fn new(vertex: usize) -> Self {
        Self { vertex, next: 0 }
    }
}

impl Forest {
    fn orient(order: usize, edges: &[(usize, usize)]) -> Self {
        let mut incident = vec![Vec::new(); order];
        for (index, &(u, v)) in edges.iter().enumerate() {
            incident[u].push((v, index));
            incident[v].push((u, index));
        }
        let mut forest = Self {
            arcs: Vec::with_capacity(edges.len()),
            roots: Vec::new(),
            height: vec![usize::MAX; order],
            parent: vec![None; order],
            outgoing: vec![Vec::new(); order],
        };
        let mut oriented = vec![false; edges.len()];
        let mut stack = Vec::new();
        for root in 0..order {
            if forest.height[root] != usize::MAX {
                continue;
            }
            forest.roots.push(root);
            forest.height[root] = 0;
            stack.push(Frame::new(root));
            while let Some(frame) = stack.last_mut() {
                let tail = frame.vertex;
                if let Some(&(head, index)) = incident[tail].get(frame.next) {
                    frame.next += 1;
                    if oriented[index] {
                        continue;
                    }
                    oriented[index] = true;
                    let id = forest.arcs.len();
                    let height = forest.height[tail];
                    forest.outgoing[tail].push(id);
                    forest.arcs.push(Arc {
                        tail,
                        head,
                        low: forest.height[head].min(height),
                        second_low: height,
                    });
                    if forest.height[head] == usize::MAX {
                        forest.parent[head] = Some(id);
                        forest.height[head] = height + 1;
                        stack.push(Frame::new(head));
                    } else {
                        forest.propagate_lowpoints(id);
                    }
                } else {
                    if let Some(parent) = forest.parent[tail] {
                        forest.propagate_lowpoints(parent);
                    }
                    stack.pop();
                }
            }
        }
        forest
    }

    fn propagate_lowpoints(&mut self, id: ArcId) {
        let arc = self.arcs[id];
        if let Some(parent) = self.parent[arc.tail] {
            let parent = &mut self.arcs[parent];
            match arc.low.cmp(&parent.low) {
                Ordering::Less => {
                    parent.second_low = parent.low.min(arc.second_low);
                    parent.low = arc.low;
                }
                Ordering::Equal => parent.second_low = parent.second_low.min(arc.second_low),
                Ordering::Greater => parent.second_low = parent.second_low.min(arc.low),
            }
        }
    }

    fn is_tree_arc(&self, id: ArcId) -> bool {
        self.parent[self.arcs[id].head] == Some(id)
    }

    fn sort_outgoing(&mut self, left: Option<&[bool]>) {
        // Signed nesting depths reverse the order of the left arcs in the embedding pass.
        let depth = |arc: &Arc| 2 * arc.low + usize::from(arc.second_low < self.height[arc.tail]);
        let max_depth = self.arcs.iter().map(depth).max().unwrap_or(0);
        let offset = if left.is_some() { max_depth } else { 0 };
        let key = |id: ArcId, arc: &Arc| {
            if left.is_some_and(|sides| sides[id]) {
                offset - depth(arc)
            } else {
                offset + depth(arc)
            }
        };
        let mut bucket = vec![0; offset + max_depth + 1];
        for (id, arc) in self.arcs.iter().enumerate() {
            bucket[key(id, arc)] += 1;
        }
        let mut end = 0;
        for count in &mut bucket {
            let start = end;
            end += *count;
            *count = start;
        }
        let mut ordered = vec![0; self.arcs.len()];
        for (id, arc) in self.arcs.iter().enumerate() {
            let next = &mut bucket[key(id, arc)];
            ordered[*next] = id;
            *next += 1;
        }
        for outgoing in &mut self.outgoing {
            outgoing.clear();
        }
        for id in ordered {
            self.outgoing[self.arcs[id].tail].push(id);
        }
    }

    fn embed(&self, left: &[bool]) -> Vec<Vec<usize>> {
        let order = self.outgoing.len();
        let mut rotation = DartRotation::from_outgoing(&self.outgoing, self.arcs.len());
        let mut left_ref = vec![0; order];
        let mut right_ref = vec![0; order];
        let mut walk = Vec::new();
        for &root in &self.roots {
            walk.push(Frame::new(root));
            while let Some(frame) = walk.last_mut() {
                let tail = frame.vertex;
                if let Some(&id) = self.outgoing[tail].get(frame.next) {
                    frame.next += 1;
                    let head = self.arcs[id].head;
                    let reverse = 2 * id + 1;
                    if self.is_tree_arc(id) {
                        rotation.prepend(head, reverse);
                        left_ref[tail] = 2 * id;
                        right_ref[tail] = 2 * id;
                        walk.push(Frame::new(head));
                    } else if left[id] {
                        rotation.insert_before(left_ref[head], reverse);
                        left_ref[head] = reverse;
                    } else {
                        rotation.insert_after(right_ref[head], reverse);
                    }
                } else {
                    walk.pop();
                }
            }
        }
        rotation.into_neighbors(|dart| {
            let arc = self.arcs[dart / 2];
            if dart % 2 == 0 { arc.head } else { arc.tail }
        })
    }
}

/// While active, each interval is linked from `high` to `low` through `reference`.
/// Its edges must be on the same side, opposite to those in its partner interval.
#[derive(Clone, Copy)]
struct Interval {
    low: ArcId,
    high: ArcId,
}

#[derive(Default)]
struct Pair {
    left: Option<Interval>,
    right: Option<Interval>,
}

struct ConflictStack {
    pairs: Vec<Pair>,
    lowest_return: Vec<Option<ArcId>>,
    reference: Vec<Option<ArcId>>,
    left: Vec<bool>,
}

impl ConflictStack {
    fn test(forest: &Forest) -> Option<Self> {
        let mut conflicts = Self {
            pairs: Vec::new(),
            lowest_return: vec![None; forest.arcs.len()],
            reference: vec![None; forest.arcs.len()],
            left: vec![false; forest.arcs.len()],
        };
        let mut walk = Vec::new();
        for &root in &forest.roots {
            walk.push((Frame::new(root), 0));
            while let Some((frame, bottom)) = walk.last_mut() {
                let v = frame.vertex;
                if let Some(&id) = forest.outgoing[v].get(frame.next) {
                    frame.next += 1;
                    let bottom = conflicts.pairs.len();
                    if forest.is_tree_arc(id) {
                        walk.push((Frame::new(forest.arcs[id].head), bottom));
                    } else {
                        conflicts.lowest_return[id] = Some(id);
                        conflicts.pairs.push(Pair {
                            left: None,
                            right: Some(Interval { low: id, high: id }),
                        });
                        conflicts.integrate(forest, id, bottom)?;
                    }
                } else {
                    if let Some(id) = forest.parent[v] {
                        conflicts.trim_at_parent(forest, id);
                        conflicts.integrate(forest, id, *bottom)?;
                    }
                    walk.pop();
                }
            }
        }
        Some(conflicts)
    }

    fn integrate(&mut self, forest: &Forest, id: ArcId, bottom: usize) -> Option<()> {
        let arc = forest.arcs[id];
        if arc.low >= forest.height[arc.tail] {
            return Some(());
        }
        let parent = forest.parent[arc.tail].expect("a return arc must start below a DFS root");
        if forest.outgoing[arc.tail][0] == id {
            self.lowest_return[parent] = self.lowest_return[id];
            return Some(());
        }

        let mut merged = Pair::default();
        while self.pairs.len() > bottom {
            let mut pair = self.pairs.pop().expect("stack above bottom is nonempty");
            if pair.left.is_some() {
                std::mem::swap(&mut pair.left, &mut pair.right);
            }
            if pair.left.is_some() {
                return None;
            }
            let right = pair.right.expect("a conflict pair cannot be empty");
            if forest.arcs[right.low].low > forest.arcs[parent].low {
                self.append(&mut merged.right, Some(right));
            } else {
                self.reference[right.low] = self.lowest_return[parent];
            }
        }

        let conflicts = |interval: Option<Interval>| {
            interval.is_some_and(|i| forest.arcs[i.high].low > arc.low)
        };
        while self
            .pairs
            .last()
            .is_some_and(|p| conflicts(p.left) || conflicts(p.right))
        {
            let mut pair = self.pairs.pop().expect("conflicting top pair exists");
            if conflicts(pair.right) {
                std::mem::swap(&mut pair.left, &mut pair.right);
            }
            if conflicts(pair.right) {
                return None;
            }
            self.append(&mut merged.right, pair.right);
            self.append(&mut merged.left, pair.left);
        }
        if merged.left.is_some() || merged.right.is_some() {
            self.pairs.push(merged);
        }
        Some(())
    }

    fn append(&mut self, upper: &mut Option<Interval>, lower: Option<Interval>) {
        if let Some(lower) = lower {
            if let Some(upper) = upper {
                self.reference[upper.low] = Some(lower.high);
                upper.low = lower.low;
            } else {
                *upper = Some(lower);
            }
        }
    }

    fn trim_at_parent(&mut self, forest: &Forest, id: ArcId) {
        let arc = forest.arcs[id];
        let height = forest.height[arc.tail];
        let lowest = |pair: &Pair| {
            pair.left
                .into_iter()
                .chain(pair.right)
                .map(|i| forest.arcs[i.low].low)
                .min()
                .expect("a conflict pair cannot be empty")
        };
        while self.pairs.last().is_some_and(|p| lowest(p) == height) {
            let pair = self.pairs.pop().expect("pair to finalize exists");
            if let Some(left) = pair.left {
                self.left[left.low] = true;
            }
        }
        if let Some(mut pair) = self.pairs.pop() {
            self.trim_interval(forest, arc.tail, &mut pair.left, pair.right);
            self.trim_interval(forest, arc.tail, &mut pair.right, pair.left);
            self.pairs.push(pair);
        }
        if arc.low < height {
            let pair = self
                .pairs
                .last()
                .expect("a return edge remains on the conflict stack");
            self.reference[id] = Some(
                pair.left
                    .into_iter()
                    .chain(pair.right)
                    .max_by_key(|i| forest.arcs[i.high].low)
                    .expect("a conflict pair cannot be empty")
                    .high,
            );
        }
    }

    fn trim_interval(
        &mut self,
        forest: &Forest,
        parent: usize,
        side: &mut Option<Interval>,
        opposite: Option<Interval>,
    ) {
        if let Some(interval) = side {
            let mut cursor = Some(interval.high);
            while let Some(id) = cursor {
                if forest.arcs[id].head != parent {
                    interval.high = id;
                    return;
                }
                cursor = self.reference[id];
            }
            self.reference[interval.low] = Some(
                opposite
                    .expect("a partly trimmed pair retains its opposite interval")
                    .low,
            );
            self.left[interval.low] = true;
            *side = None;
        }
    }

    fn resolve_sides(self) -> Vec<bool> {
        let Self {
            mut left,
            mut reference,
            ..
        } = self;
        let mut chain = Vec::new();
        for mut id in 0..reference.len() {
            while let Some(next) = reference[id] {
                chain.push(id);
                id = next;
            }
            let mut side = left[id];
            while let Some(id) = chain.pop() {
                side ^= left[id];
                left[id] = side;
                reference[id] = None;
            }
        }
        left
    }
}
