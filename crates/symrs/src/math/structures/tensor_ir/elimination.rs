//! Vertex elimination on the active Jacobian graph. An edge p → q stores
//! ∂q/∂p. Removing k adds J(q,k) J(k,p) to each surviving edge p → q.
use super::kernel::{Result, TensorError, TensorExpr};
use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    num::NonZeroUsize,
};

/// Dense scalar multiply-add estimate for composing local Jacobian blocks,
/// before delta simplification. Local derivative formation is common to all
/// schedules and excluded. Unspecified extent atoms are estimated at one.
/// For symbolic primal FLOPs and scratch, see [`TensorExpr::primal_cost`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContractionCost {
    pub work: u128,
    pub forward_steps: usize,
    pub reverse_steps: usize,
}

type Sizes = BTreeMap<String, NonZeroUsize>;

impl TensorExpr {
    /// Symbolic Hessian, represented with factored contractions and deltas.
    pub fn hessian(&self, var: &Self) -> Result<Self> {
        self.gradient(var)?.jacobian(var)
    }

    /// Factored JᵀJ for the residual objective ½‖self‖². Use
    /// `gauss_newton_product` instead to propagate only one direction.
    pub fn gauss_newton(&self, var: &Self) -> Result<Self> {
        let jac = self.jacobian(var)?;
        let order: Vec<_> = (self.rank()..jac.rank()).chain(0..self.rank()).collect();
        Self::compose(&jac.permute(&order)?, &jac, self.rank())
    }

    /// Jacobian with output axes followed by input axes; dimensions need not
    /// fit a machine integer to construct the factored symbolic result.
    pub fn jacobian(&self, var: &Self) -> Result<Self> {
        let nodes = self.active(var)?;
        let graph = Self::graph(&nodes, &Sizes::new())?;
        let plan = graph.plan(Mode::Hybrid)?;
        self.execute(var, &nodes, &graph, &plan)
    }

    /// Choose the cheapest of a greedy two-front elimination and both pure
    /// orders. This is a local work heuristic, not a global optimality claim.
    pub fn cross_country(&self, var: &Self, sizes: &Sizes) -> Result<(Self, ContractionCost)> {
        self.scheduled(var, sizes, Mode::Hybrid)
    }

    /// Eliminate in topological order from the variable toward the result.
    pub fn forward_jacobian(&self, var: &Self, sizes: &Sizes) -> Result<(Self, ContractionCost)> {
        self.scheduled(var, sizes, Mode::Forward)
    }

    /// Eliminate in reverse topological order toward the variable.
    pub fn reverse_jacobian(&self, var: &Self, sizes: &Sizes) -> Result<(Self, ContractionCost)> {
        self.scheduled(var, sizes, Mode::Reverse)
    }

    fn scheduled(&self, var: &Self, sizes: &Sizes, mode: Mode) -> Result<(Self, ContractionCost)> {
        let nodes = self.active(var)?;
        let graph = Self::graph(&nodes, sizes)?;
        let plan = graph.plan(mode)?;
        let cost = plan.cost()?;
        Ok((self.execute(var, &nodes, &graph, &plan)?, cost))
    }

    fn graph(nodes: &[Self], sizes: &Sizes) -> Result<Graph> {
        let mut links = vec![Links::default(); nodes.len()];
        let mut edges = vec![];
        let mut volumes = vec![];
        let mut positions = HashMap::<&Self, usize>::new();
        for (i, node) in nodes.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for (slot, x) in node.inputs().into_iter().enumerate() {
                if let Some(&j) = positions.get(x) {
                    edges.push((j, i, slot));
                    links[i].incoming.insert(j);
                    links[j].outgoing.insert(i);
                }
            }
            positions.insert(node, i);
            let mut volume = BigUint::one();
            for d in node.axes() {
                let extent: BigUint = d
                    .terms()
                    .map(|(coefficient, names)| {
                        names.fold(coefficient.clone(), |v, n| {
                            v * sizes.get(n).copied().unwrap_or(NonZeroUsize::MIN).get()
                        })
                    })
                    .sum();
                volume *= extent;
            }
            volumes.push(volume);
        }
        Ok(Graph {
            links,
            volumes,
            edges,
        })
    }

    fn execute(&self, var: &Self, nodes: &[Self], graph: &Graph, plan: &Plan) -> Result<Self> {
        if nodes.is_empty() {
            return Ok(TensorExpr::zeros(Self::joined(self, var)));
        }
        if nodes.len() == 1 {
            return var.identity_jacobian();
        }
        let mut rows = vec![BTreeMap::new(); nodes.len()];
        let mut outgoing: Vec<_> = graph.links.iter().map(|l| l.outgoing.clone()).collect();
        for &(p, q, slot) in &graph.edges {
            symrs_core::check_cancelled()?;
            Self::add_edge(&mut rows[q], p, nodes[q].partial(slot)?)?;
        }
        for &k in &plan.order {
            symrs_core::check_cancelled()?;
            let incoming = std::mem::take(&mut rows[k]);
            for &p in incoming.keys() {
                outgoing[p].remove(&k);
            }
            for q in std::mem::take(&mut outgoing[k]) {
                let left = rows[q].remove(&k).expect("edge to successor");
                for (&p, right) in &incoming {
                    let composed = Self::compose(&left, right, nodes[k].rank())?;
                    Self::add_edge(&mut rows[q], p, composed)?;
                    outgoing[p].insert(q);
                }
            }
        }
        Ok(rows
            .last_mut()
            .expect("nonempty active graph")
            .remove(&0)
            .expect("active source reaches output"))
    }

    fn add_edge(
        row: &mut BTreeMap<usize, TensorExpr>,
        source: usize,
        weight: TensorExpr,
    ) -> Result<()> {
        if let Some(x) = row.get_mut(&source) {
            *x = x.add(&weight)?
        } else {
            row.insert(source, weight);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Forward,
    Reverse,
    Hybrid,
}

struct Graph {
    links: Vec<Links>,
    volumes: Vec<BigUint>,
    edges: Vec<(usize, usize, usize)>,
}
#[derive(Clone, Default)]
struct Links {
    incoming: BTreeSet<usize>,
    outgoing: BTreeSet<usize>,
}
#[derive(Default)]
struct Plan {
    order: Vec<usize>,
    work: BigUint,
    forward: usize,
}

impl Graph {
    fn plan(&self, mode: Mode) -> Result<Plan> {
        if self.links.len() < 3 {
            return Ok(Plan::default());
        }
        let mut plan = self.schedule(mode)?;
        if mode == Mode::Hybrid {
            for alternative in [Mode::Forward, Mode::Reverse] {
                let pure = self.schedule(alternative)?;
                if pure.work < plan.work {
                    plan = pure
                }
            }
        }
        Ok(plan)
    }

    fn schedule(&self, mode: Mode) -> Result<Plan> {
        let mut links = self.links.clone();
        let mut plan = Plan::default();
        let sink = links.len() - 1;
        let mut left = BTreeSet::new();
        let mut right = BTreeSet::new();
        for i in 1..sink {
            update_frontiers(&links, i, &mut left, &mut right);
        }
        while plan.order.len() < sink - 1 {
            symrs_core::check_cancelled()?;
            let (node, forward) = match mode {
                Mode::Forward => (plan.order.len() + 1, true),
                Mode::Reverse => (sink - 1 - plan.order.len(), false),
                Mode::Hybrid => left
                    .iter()
                    .map(|&i| (i, true))
                    .chain(right.iter().map(|&i| (i, false)))
                    .min_by_key(|&(i, _)| self.work(i, &links[i]))
                    .expect("an acyclic graph always has a frontier"),
            };
            plan.work += self.work(node, &links[node]);
            plan.order.push(node);
            plan.forward += usize::from(forward);
            left.remove(&node);
            right.remove(&node);
            let removed = std::mem::take(&mut links[node]);
            for &p in &removed.incoming {
                links[p].outgoing.remove(&node);
                links[p].outgoing.extend(&removed.outgoing);
            }
            for &q in &removed.outgoing {
                links[q].incoming.remove(&node);
                links[q].incoming.extend(&removed.incoming);
            }
            for &i in removed.incoming.union(&removed.outgoing) {
                if i != 0 && i != sink {
                    update_frontiers(&links, i, &mut left, &mut right);
                }
            }
        }
        Ok(plan)
    }

    fn work(&self, i: usize, links: &Links) -> BigUint {
        let volume =
            |indices: &BTreeSet<usize>| indices.iter().map(|&i| &self.volumes[i]).sum::<BigUint>();
        volume(&links.incoming) * &self.volumes[i] * volume(&links.outgoing)
    }
}

fn update_frontiers(
    links: &[Links],
    i: usize,
    left: &mut BTreeSet<usize>,
    right: &mut BTreeSet<usize>,
) {
    if links[i].incoming.len() == 1 && links[i].incoming.contains(&0) {
        left.insert(i);
    }
    if links[i].outgoing.len() == 1 && links[i].outgoing.contains(&(links.len() - 1)) {
        right.insert(i);
    }
}

impl Plan {
    fn cost(&self) -> Result<ContractionCost> {
        Ok(ContractionCost {
            work: self.work.to_u128().ok_or(TensorError::DimensionOverflow)?,
            forward_steps: self.forward,
            reverse_steps: self.order.len() - self.forward,
        })
    }
}
