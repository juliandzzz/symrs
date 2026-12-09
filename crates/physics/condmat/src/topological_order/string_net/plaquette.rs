//! Exact loop insertion in a ribbon face, including faces that use both sides of an edge.

use std::collections::BTreeMap;

use symrs::Expr;

use super::graph::{HalfEdge, Orientation, PlaquetteStep, TrivalentGraph};
use crate::topological_order::fusion::{FusionCategory, expr_conj, expr_simplify};

pub(super) struct Plaquette {
    boundary: Vec<usize>,
    sides: Vec<Sides>,
    vertices: Vec<Disk>,
}

impl Plaquette {
    pub(super) fn new(graph: &TrivalentGraph, face: &[PlaquetteStep]) -> Self {
        let mut sides = BTreeMap::<usize, Sides>::new();
        let mut wedges = BTreeMap::<usize, [bool; 3]>::new();
        for (arrival, departure) in face.iter().zip(face.iter().cycle().skip(1)) {
            let next = departure.traversal();
            sides
                .entry(next.edge())
                .or_default()
                .mark(next.orientation());
            let vertex = arrival.vertex();
            let slot = graph.vertices()[vertex]
                .iter()
                .position(|&port| port == next)
                .expect("the validated face departs from its corner vertex");
            wedges.entry(vertex).or_default()[slot] = true;
        }
        let (boundary, sides): (Vec<_>, Vec<_>) = sides.into_iter().unzip();
        let vertices = wedges
            .into_iter()
            .map(|(vertex, wedges)| Disk {
                ports: graph.vertices()[vertex].map(|half| Port {
                    half,
                    bundle: boundary.binary_search(&half.edge()).ok(),
                }),
                wedges,
            })
            .collect();
        Self {
            boundary,
            sides,
            vertices,
        }
    }

    pub(super) fn boundary_edges(&self) -> &[usize] {
        &self.boundary
    }

    /// `input` and `output` are admissible and agree off the boundary.
    pub(super) fn matrix_element(
        &self,
        category: &FusionCategory,
        dimensions: &[Expr],
        input: &[usize],
        output: &[usize],
        loop_label: usize,
    ) -> Expr {
        if loop_label == category.ring().vacuum() {
            return Expr::integer(usize::from(input == output));
        }
        // Opposite to the face walk: B_s B_t then fuses the two boundary labels
        // t* ⊗ s* = (s ⊗ t)* in that order, even for a noncommutative ring.
        let along_walk = category.ring().dual(loop_label);
        let ribbon = Ribbon {
            category,
            dimensions,
            along_walk,
        };
        let choices = self
            .boundary
            .iter()
            .zip(&self.sides)
            .map(|(&edge, &sides)| ribbon.bundle_choices(sides, input[edge], output[edge]))
            .collect::<Vec<_>>();
        if choices.iter().any(Vec::is_empty) {
            return Expr::integer(0);
        }
        let disks = self
            .vertices
            .iter()
            .map(|vertex| DiskContraction::new(&ribbon, vertex, input, output))
            .collect::<Vec<_>>();
        expr_simplify(&contract_bundles(&ribbon, &disks, &choices))
    }
}

#[derive(Clone, Copy, Default)]
struct Sides {
    before: bool,
    after: bool,
}

impl Sides {
    fn mark(&mut self, traversal: Orientation) {
        match traversal {
            Orientation::Incoming => self.before = true,
            Orientation::Outgoing => self.after = true,
        }
    }
}

struct Disk {
    ports: [Port; 3],
    wedges: [bool; 3],
}

#[derive(Clone, Copy)]
struct Port {
    half: HalfEdge,
    bundle: Option<usize>,
}

struct Ribbon<'a> {
    category: &'a FusionCategory,
    dimensions: &'a [Expr],
    along_walk: usize,
}

impl Ribbon<'_> {
    fn dual(&self, x: usize) -> usize {
        self.category.ring().dual(x)
    }

    fn inverse_dimension(&self, x: usize) -> Expr {
        // The spherical dimensions certified by the fusion ring are positive.
        Expr::pow(self.dimensions[x].clone(), -1)
            .expect("a positive quantum dimension has a reciprocal")
            .without_conditions()
    }

    // Use C_x = √d_x v^1_{x,x*} as the right cup. The right cap on
    // x* ⊗ x is conjugate(λ_x) C_{x*}†, where λ_x is fixed by the snake.
    fn snake_phase(&self, x: usize) -> Expr {
        &self.dimensions[x] * self.category.f_symbol(x, self.dual(x), x, x, 0, 0)
    }

    fn bundle_choices(&self, sides: Sides, a: usize, y: usize) -> Vec<Bundle> {
        let q = self.along_walk;
        let p = self.dual(q);
        let ring = self.category.ring();
        let mut words = Vec::new();
        match (sides.before, sides.after) {
            (true, true) => {
                for (u, _) in ring.fuse(p, a) {
                    if ring.n(u, q, y) != 0 {
                        words.push(Tree::split(y, Tree::pair(u, p, a), Tree::Leaf(q)));
                    }
                }
            }
            (true, false) if ring.n(p, a, y) != 0 => words.push(Tree::pair(y, p, a)),
            (false, true) if ring.n(a, q, y) != 0 => words.push(Tree::pair(y, a, q)),
            _ => (),
        }
        words
            .into_iter()
            .map(|source| {
                let target = source.mirror(self);
                let phase = if sides.before {
                    expr_conj(&self.snake_phase(q))
                } else {
                    Expr::integer(1)
                };
                // The cap √d factors telescope through each split tree.
                // Distribute one √d_q from its vertex cup to each loop side,
                // and √(d_old/d_new) from the balanced vertex normalization
                // to the edge, leaving only this d_q^sides d_old/d_new factor.
                let loop_weight = if sides.before && sides.after {
                    &self.dimensions[q] * &self.dimensions[q]
                } else {
                    self.dimensions[q].clone()
                };
                let weight = self.bundle_pairing(&source)
                    * phase
                    * loop_weight
                    * &self.dimensions[a]
                    * self.inverse_dimension(y);
                Bundle {
                    source,
                    target,
                    weight,
                }
            })
            .collect()
    }

    // Fuse the nested caps of a source word against its reflected dual
    // word. For (a b)→y, the overlap with the (b b*)→1 cap tree is
    // (y (b* a*)_{y*}) -> ((y b*)_a a*) -> ((a (b b*)_1)_a a*).
    // This recursively leaves one cap on y ⊗ y*, not one per face side.
    fn bundle_pairing(&self, tree: &Tree) -> Expr {
        let Tree::Split { label: y, children } = tree else {
            return Expr::integer(1);
        };
        let [left, right] = children.as_ref();
        let a = left.label();
        let b = right.label();
        let [a_star, b_star, y_star] = [a, b, *y].map(|x| self.dual(x));
        let slide = expr_conj(&self.category.f_symbol(*y, b_star, a_star, 0, a, y_star))
            * self.category.f_symbol(a, b, b_star, a, *y, 0);
        self.bundle_pairing(left) * self.bundle_pairing(right) * slide
    }
}

struct Bundle {
    source: Tree,
    target: Tree,
    weight: Expr,
}

struct DiskContraction<'a> {
    geometry: &'a Disk,
    normal: BTreeMap<Tree, Expr>,
    outgoing: [usize; 3],
}

impl<'a> DiskContraction<'a> {
    fn new(ribbon: &Ribbon<'_>, geometry: &'a Disk, input: &[usize], output: &[usize]) -> Self {
        let outward = |labels: &[usize], half: HalfEdge| {
            let a = labels[half.edge()];
            match half.orientation() {
                Orientation::Incoming => ribbon.dual(a),
                Orientation::Outgoing => a,
            }
        };
        let [a, b, c] = geometry.ports.map(|port| outward(input, port.half));
        let q = ribbon.along_walk;
        let p = ribbon.dual(q);
        let cup = |x| Tree::split(x, Tree::Leaf(x), Tree::pair(0, q, p));
        let [first, second] = [a, b].map(Tree::Leaf);
        let [first, second] = [
            if geometry.wedges[0] { cup(a) } else { first },
            if geometry.wedges[1] { cup(b) } else { second },
        ];
        let tree = Tree::invariant(ribbon, [first, second, Tree::Leaf(c)]);
        // The last wedge straddles the disk cut: its cup opens with q* on
        // the left, so it is the adjoint of the right cap, not C_{q*}.
        let (tree, weight) = if geometry.wedges[2] {
            (
                Tree::split(0, Tree::Leaf(p), Tree::split(q, tree, Tree::Leaf(q))),
                ribbon.snake_phase(q),
            )
        } else {
            (tree, Expr::integer(1))
        };
        let mut normal = BTreeMap::new();
        expand_right(ribbon.category, tree, weight, &mut |tree, coefficient| {
            normal
                .entry(tree)
                .and_modify(|sum: &mut Expr| *sum = &*sum + &coefficient)
                .or_insert(coefficient);
        });
        let outgoing = geometry.ports.map(|port| outward(output, port.half));
        Self {
            geometry,
            normal,
            outgoing,
        }
    }

    fn overlap(&self, ribbon: &Ribbon<'_>, bundles: &[&Bundle]) -> Expr {
        let leaves = std::array::from_fn(|i| {
            let port = self.geometry.ports[i];
            match port.bundle.map(|j| bundles[j]) {
                Some(bundle) if port.half.orientation() == Orientation::Outgoing => {
                    bundle.source.clone()
                }
                Some(bundle) => bundle.target.clone(),
                None => Tree::Leaf(self.outgoing[i]),
            }
        });
        let target = Tree::invariant(ribbon, leaves);
        let mut terms = Vec::new();
        expand_right(
            ribbon.category,
            target,
            Expr::integer(1),
            &mut |tree, coefficient| {
                if let Some(input) = self.normal.get(&tree) {
                    terms.push(input * expr_conj(&coefficient));
                }
            },
        );
        Expr::add(terms)
    }
}

fn contract_bundles(
    ribbon: &Ribbon<'_>,
    disks: &[DiskContraction<'_>],
    choices: &[Vec<Bundle>],
) -> Expr {
    // A single fusion tree per physical edge is shared by its two end
    // ports, including when both sides lie on the same ribbon face.
    let mut indices = vec![0; choices.len()];
    let mut terms = Vec::new();
    loop {
        let bundles = indices
            .iter()
            .zip(choices)
            .map(|(&i, choices)| &choices[i])
            .collect::<Vec<_>>();
        let overlaps = disks.iter().map(|disk| disk.overlap(ribbon, &bundles));
        terms.push(Expr::mul(
            overlaps.chain(bundles.iter().map(|bundle| bundle.weight.clone())),
        ));
        let mut advance = indices.iter_mut().zip(choices).rev();
        if !advance.any(|(i, choices)| {
            *i = (*i + 1) % choices.len();
            *i != 0
        }) {
            break;
        }
    }
    Expr::add(terms)
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Tree {
    Leaf(usize),
    Split {
        label: usize,
        children: Box<[Tree; 2]>,
    },
}

impl Tree {
    fn invariant(ribbon: &Ribbon<'_>, [a, b, c]: [Self; 3]) -> Self {
        Self::split(0, Self::split(ribbon.dual(c.label()), a, b), c)
    }

    fn split(label: usize, left: Self, right: Self) -> Self {
        Self::Split {
            label,
            children: Box::new([left, right]),
        }
    }

    fn pair(label: usize, left: usize, right: usize) -> Self {
        Self::split(label, Self::Leaf(left), Self::Leaf(right))
    }

    fn label(&self) -> usize {
        match self {
            Self::Leaf(label) | Self::Split { label, .. } => *label,
        }
    }

    fn mirror(&self, ribbon: &Ribbon<'_>) -> Self {
        match self {
            Self::Leaf(x) => Self::Leaf(ribbon.dual(*x)),
            Self::Split { label, children } => Self::split(
                ribbon.dual(*label),
                children[1].mirror(ribbon),
                children[0].mirror(ribbon),
            ),
        }
    }
}

// Turn each tree into the common right comb by the oriented (AB)C → A(BC)
// move. All vacua in the cup and capping trees are actual tensor units.
fn expand_right(
    category: &FusionCategory,
    tree: Tree,
    weight: Expr,
    emit: &mut dyn FnMut(Tree, Expr),
) {
    let Tree::Split { label: d, children } = tree else {
        emit(tree, weight);
        return;
    };
    let [left, c] = *children;
    let Tree::Split { label: e, children } = left else {
        expand_right(category, c, weight, &mut |comb, weight| {
            emit(Tree::split(d, left.clone(), comb), weight);
        });
        return;
    };
    let [a, b] = *children;
    let ring = category.ring();
    for (f, _) in ring.fuse(b.label(), c.label()) {
        if ring.n(a.label(), f, d) == 0 {
            continue;
        }
        let coefficient = category.f_symbol(a.label(), b.label(), c.label(), d, e, f);
        if coefficient.is_zero() {
            continue;
        }
        let branch = Tree::split(d, a.clone(), Tree::split(f, b.clone(), c.clone()));
        expand_right(category, branch, &weight * coefficient, emit);
    }
}
