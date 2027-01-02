use std::collections::BTreeSet;

use num_rational::BigRational;
use rayon::prelude::*;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix};
use symrs_core::{Expr, Symbol, free_symbols};

use super::{
    GraphError,
    topology::{ExternalLeg, Topology},
};

/// The first and second Symanzik polynomials, with one parameter per internal
/// edge, in edge-ID order. Kinematic symbols are coefficients for scaling.
#[derive(Clone, Debug)]
pub struct SymanzikPolynomials {
    u: Polynomial,
    f: Polynomial,
    parameters: Vec<Symbol>,
}

impl SymanzikPolynomials {
    pub fn u(&self) -> &Polynomial {
        &self.u
    }

    pub fn f(&self) -> &Polynomial {
        &self.f
    }

    pub fn parameters(&self) -> impl ExactSizeIterator<Item = &Symbol> {
        self.parameters.iter()
    }

    /// Tests Lee–Pomeransky homogeneity under scaling the Schwinger parameters.
    /// A zero `U` or `F` is scaleless. Otherwise `U + F` must have a nonzero
    /// common scaling weight `k`; normalize it to `1`. A direction with `k = 0`
    /// alone (e.g. rescaling an absent parameter) does not imply scalelessness.
    pub fn is_scaleless(&self) -> bool {
        if self.u.is_zero() || self.f.is_zero() {
            return true;
        }
        let (u, f) = self.support();
        scaleless_support(u.iter().chain(&f).map(Vec::as_slice), self.parameters.len())
    }

    pub(super) fn scaleless_sectors(&self) -> Result<Vec<u64>, GraphError> {
        symrs_core::check_cancelled()?;
        let width = self.parameters.len();
        // Materializing every sector is exponential. The full graph test is unbounded.
        if width > 12 {
            return Ok(vec![0]);
        }
        let (u, f) = self.support();
        let masked = |support: Vec<Vec<u32>>| {
            support
                .into_iter()
                .map(|powers| {
                    let mask = powers.iter().enumerate().fold(0, |mask, (i, &power)| {
                        if power > 0 { mask | (1 << i) } else { mask }
                    });
                    (mask, powers)
                })
                .collect::<Vec<_>>()
        };
        let u = masked(u);
        let f = masked(f);
        let is_scaleless = |sector: &u64| {
            let select = |&&(mask, _): &&(u64, Vec<u32>)| mask & *sector == mask;
            let mut u = u
                .iter()
                .filter(select)
                .map(|(_, powers)| powers.as_slice())
                .peekable();
            let mut f = f
                .iter()
                .filter(select)
                .map(|(_, powers)| powers.as_slice())
                .peekable();
            u.peek().is_none() || f.peek().is_none() || scaleless_support(u.chain(f), width)
        };
        let active = symrs_core::ActiveCancellation::snapshot();
        let classify = |sector| -> Result<Option<u64>, GraphError> {
            symrs_core::check_cancelled()?;
            Ok(is_scaleless(&sector).then_some(sector))
        };
        let sectors = 0..(1_u64 << width);
        if width >= 7 {
            sectors
                .into_par_iter()
                .filter_map(|s| active.enter(|| classify(s)).transpose())
                .collect()
        } else {
            sectors.filter_map(|s| classify(s).transpose()).collect()
        }
    }

    fn support(&self) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let powers = |polynomial: &Polynomial| {
            let indices = self
                .parameters
                .iter()
                .map(|symbol| polynomial.variables().binary_search(symbol).ok())
                .collect::<Vec<_>>();
            polynomial
                .terms()
                .map(|(exponents, _)| {
                    indices
                        .iter()
                        .map(|index| index.map_or(0, |i| exponents[i]))
                        .collect()
                })
                .collect()
        };
        (powers(&self.u), powers(&self.f))
    }

    pub(super) fn from_topology(
        graph: &Topology,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
    ) -> Result<Self, GraphError> {
        Self::from_coefficients(graph, cut_invariant, |u, mass, cuts| {
            let mass = Polynomial::from_expr(&mass)?;
            let cuts = Polynomial::from_expr(&cuts)?;
            Ok(u.mul(&mass)?.add(&cuts))
        })
    }

    pub(super) fn with_rational_coefficients(
        graph: &Topology,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
    ) -> Result<Self, GraphError> {
        Self::from_coefficients(graph, cut_invariant, |u, mass, cuts| {
            // Clearing a denominator independent of the Schwinger parameters
            // leaves the scaling weights unchanged.
            let f = Expr::add([Expr::mul([u.to_expr(), mass]), cuts]);
            Ok(RationalFunction::from_expr_algebraic(&f)?
                .numerator()
                .clone())
        })
    }

    fn from_coefficients(
        graph: &Topology,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
        combine_f: impl FnOnce(&Polynomial, Expr, Expr) -> Result<Polynomial, GraphError>,
    ) -> Result<Self, GraphError> {
        let vertices = graph.vertex_count();
        let components = graph.connected_components().len();
        let parameters: Vec<_> = (1..=graph.internal_edge_count())
            .map(|i| Symbol::new(format!("x{i}")))
            .collect();
        let reserved = parameters.iter().collect::<BTreeSet<_>>();
        let variables: Vec<_> = parameters.iter().map(|x| Expr::symbol(x.name())).collect();
        let mut forests = Forests::new(graph);
        let mut tree_terms = Vec::new();
        if components == 1 {
            forests.visit(vertices - 1, |tree| {
                tree_terms.push(tree.complement(&variables));
                Ok(())
            })?;
        }
        let u = Polynomial::from_expr(&Expr::add(tree_terms))?;
        let mut mass_terms = Vec::new();
        for (id, edge) in graph.internal_edges() {
            symrs_core::check_cancelled()?;
            reject_parameter_collision(edge.mass_squared(), &reserved)?;
            mass_terms.push(Expr::mul([
                edge.mass_squared().clone(),
                variables[id.index()].clone(),
            ]));
        }
        let mut cut_terms = Vec::new();
        if vertices >= 2 && components <= 2 && graph.external_leg_count() >= 2 {
            forests.visit(vertices - 2, |forest| {
                let cut = cut_square(graph, forest, &cut_invariant);
                reject_parameter_collision(&cut, &reserved)?;
                cut_terms.push(Expr::mul([
                    Expr::integer(-1),
                    cut,
                    forest.complement(&variables),
                ]));
                Ok(())
            })?;
        }
        let f = combine_f(&u, Expr::add(mass_terms), Expr::add(cut_terms))?;
        Ok(Self { u, f, parameters })
    }
}

fn scaleless_support<'a>(powers: impl Iterator<Item = &'a [u32]>, width: usize) -> bool {
    let degrees = powers.collect::<BTreeSet<_>>();
    let entries = degrees
        .iter()
        .flat_map(|monomial| {
            monomial
                .iter()
                .copied()
                .map(i64::from)
                .chain([-1])
                .map(|n| RationalFunction::from_rational(BigRational::from_integer(n.into())))
        })
        .collect();
    // A nonzero common scaling weight is possible iff M c = 1 is solvable.
    let nullspace = RationalFunctionMatrix::new(degrees.len(), width + 1, entries)
        .and_then(|matrix| matrix.nullspace_basis())
        .expect("a matrix of integer exponents admits exact rational elimination");
    (0..nullspace.columns()).any(|col| !nullspace[(width, col)].is_zero())
}

fn cut_square(
    graph: &Topology,
    forest: &Forests,
    cut_invariant: &impl Fn(&[&ExternalLeg]) -> Expr,
) -> Expr {
    let root = forest.root(0);
    let (mut first, mut second): (Vec<_>, Vec<_>) = graph
        .external_legs()
        .partition(|leg| forest.root(leg.vertex().index()) == root);
    if first.is_empty() || second.is_empty() {
        return Expr::integer(0);
    }
    first.sort_unstable_by(|a, b| a.momentum_name().cmp(b.momentum_name()));
    second.sort_unstable_by(|a, b| a.momentum_name().cmp(b.momentum_name()));
    let side =
        if (first.len(), first[0].momentum_name()) < (second.len(), second[0].momentum_name()) {
            first
        } else {
            second
        };
    if let [leg] = side.as_slice() {
        leg.mass_squared().clone()
    } else {
        cut_invariant(&side)
    }
}

fn reject_parameter_collision(expr: &Expr, reserved: &BTreeSet<&Symbol>) -> Result<(), GraphError> {
    if let Some(symbol) = free_symbols(expr)
        .into_iter()
        .find(|symbol| reserved.contains(symbol))
    {
        Err(GraphError::ParameterCollision(symbol))
    } else {
        Ok(())
    }
}

/// Enumerates acyclic edge subsets using union by size with rollback.
struct Forests {
    ends: Vec<(usize, usize)>,
    kept: Vec<bool>,
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl Forests {
    fn new(graph: &Topology) -> Self {
        let ends = graph
            .internal_edges()
            .map(|(_, edge)| {
                let (u, v) = edge.endpoints();
                (u.index(), v.index())
            })
            .collect();
        Self {
            ends,
            kept: vec![false; graph.internal_edge_count()],
            parent: (0..graph.vertex_count()).collect(),
            size: vec![1; graph.vertex_count()],
        }
    }

    fn visit(
        &mut self,
        keep: usize,
        mut evaluate: impl FnMut(&Self) -> Result<(), GraphError>,
    ) -> Result<(), GraphError> {
        if keep <= self.ends.len() {
            self.enumerate(0, keep, &mut evaluate)?;
        }
        Ok(())
    }

    fn enumerate(
        &mut self,
        start: usize,
        remaining: usize,
        evaluate: &mut impl FnMut(&Self) -> Result<(), GraphError>,
    ) -> Result<(), GraphError> {
        if remaining == 0 {
            return evaluate(self);
        }
        for i in start..=self.ends.len() - remaining {
            symrs_core::check_cancelled()?;
            let (u, v) = self.ends[i];
            let (mut a, mut b) = (self.root(u), self.root(v));
            if a == b {
                continue;
            }
            if self.size[a] < self.size[b] {
                std::mem::swap(&mut a, &mut b);
            }
            self.parent[b] = a;
            self.size[a] += self.size[b];
            self.kept[i] = true;
            let result = self.enumerate(i + 1, remaining - 1, evaluate);
            self.kept[i] = false;
            self.size[a] -= self.size[b];
            self.parent[b] = b;
            result?;
        }
        Ok(())
    }

    fn root(&self, mut vertex: usize) -> usize {
        while self.parent[vertex] != vertex {
            vertex = self.parent[vertex];
        }
        vertex
    }

    fn complement(&self, parameters: &[Expr]) -> Expr {
        Expr::mul(
            parameters
                .iter()
                .zip(&self.kept)
                .filter(|&(_, &kept)| !kept)
                .map(|(parameter, _)| parameter.clone()),
        )
    }
}
