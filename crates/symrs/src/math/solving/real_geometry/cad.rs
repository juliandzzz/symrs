//! Sign-invariant cylindrical algebraic decomposition over exact real samples.

use std::cmp::Ordering;

use num_traits::Signed;

use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Polynomial, Symbol};

use super::algebraic::{distinct_variables, sign_at};
use super::lifting::{Stack, sector_sample, stack_roots};
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::support;
use super::projection::{ProjectionLevel, monic, project};

/// The way a cell extends its parent along the next coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CadCellKind {
    Root,
    Section,
    Sector,
}

/// A connected cell at one level of a cylindrical decomposition.
#[derive(Debug)]
pub struct CadCell {
    kind: CadCellKind,
    dimension: usize,
    sample: Vec<(Symbol, RealAlgebraic)>,
    signature: Vec<Ordering>,
    signs: Vec<Option<Ordering>>,
    children: Vec<Self>,
}

impl CadCell {
    /// Section or sector of the final fiber (the root represents R^0).
    pub fn kind(&self) -> CadCellKind {
        self.kind
    }

    /// Geometric dimension, the number of sectors on the path from the root.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Certified sample coordinates, in cylindrical order.
    pub fn sample(&self) -> &[(Symbol, RealAlgebraic)] {
        &self.sample
    }

    /// Signs of the original inputs, in input order. A sign is absent only
    /// when the polynomial involves coordinates above this level.
    pub fn sign_table(&self) -> &[Option<Ordering>] {
        &self.signs
    }

    /// The stack over this cell, from the leftmost to rightmost sector.
    pub fn children(&self) -> &[Self] {
        &self.children
    }
}

// Unbounded variable orders must not make dropping a tree recursive.
impl Drop for CadCell {
    fn drop(&mut self) {
        let mut pending = std::mem::take(&mut self.children);
        while let Some(mut cell) = pending.pop() {
            pending.append(&mut cell.children);
        }
    }
}

/// A cylindrical tree whose full-dimensional stacks cover all input coordinates.
#[derive(Debug)]
pub struct CadTree {
    order: Vec<Symbol>,
    projection: Vec<ProjectionLevel>,
    root: CadCell,
}

impl CadTree {
    /// The base-to-fiber variable order.
    pub fn variable_order(&self) -> &[Symbol] {
        &self.order
    }

    /// The unique cell over the empty sample point.
    pub fn root(&self) -> &CadCell {
        &self.root
    }

    /// Enumerates the cells of an ambient coordinate depth, in stack order.
    pub fn cells_at(&self, depth: usize) -> impl Iterator<Item = &CadCell> {
        let mut cells = if depth > self.order.len() {
            Vec::new()
        } else {
            vec![&self.root]
        };
        for _ in 0..depth.min(self.order.len()) {
            cells = cells.into_iter().flat_map(CadCell::children).collect();
        }
        cells.into_iter()
    }

    pub(super) fn signature<'a>(
        &'a self,
        cell: &'a CadCell,
    ) -> impl Iterator<Item = (&'a Polynomial, Ordering)> {
        self.projection[cell.sample.len() - 1]
            .signature()
            .iter()
            .zip(cell.signature.iter().copied())
    }
}

/// Work counts for a successful Lazard CAD.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectionStats {
    /// Distinct lifting basis elements at each level, from base to final fiber.
    pub polynomials_per_level: Vec<usize>,
    /// All cells, including lower levels but excluding the root.
    pub cells: usize,
    /// Number of basis-element fibers whose ordinary specialization was zero.
    pub nullifications: usize,
}

/// Constructs an exact sign-invariant CAD. The first symbol is the base
/// coordinate; every symbol in the actual support of the input must occur.
pub fn cylindrical_algebraic_decomposition(
    input: &[Polynomial],
    variable_order: &[Symbol],
    limits: CadLimits,
) -> Result<CadTree, GeometryError> {
    decompose(input, variable_order, 0, &mut Work::new(limits))
}

/// Constructs an exact CAD and returns its projection and valuation diagnostics.
pub fn cylindrical_algebraic_decomposition_with_stats(
    input: &[Polynomial],
    variable_order: &[Symbol],
    limits: CadLimits,
) -> Result<(CadTree, ProjectionStats), GeometryError> {
    let mut work = Work::new(limits);
    let tree = decompose(input, variable_order, 0, &mut work)?;
    let (cells, nullifications) = work.cad_counts();
    let polynomials_per_level = tree
        .projection
        .iter()
        .map(|level| level.basis().len())
        .collect();
    Ok((
        tree,
        ProjectionStats {
            polynomials_per_level,
            cells,
            nullifications,
        },
    ))
}

pub(super) fn decompose(
    input: &[Polynomial],
    order: &[Symbol],
    describing_depth: usize,
    work: &mut Work,
) -> Result<CadTree, GeometryError> {
    let _span = tracing::debug_span!(target: "symrs::real_geometry", "cad_decompose", input_polys = input.len(), vars = order.len()).entered();
    work.validate_variables(order.len())?;
    let variables = distinct_variables(order.iter().cloned())?;
    for polynomial in input {
        work.validate_polynomial(polynomial)?;
        if let Some(variable) = support(polynomial).difference(&variables).next() {
            return Err(GeometryError::MissingVariable(variable.clone()));
        }
    }
    let projection = project(input, order, describing_depth, work)?;
    tracing::debug!(
        target: "symrs::real_geometry",
        projection_levels = projection.len(),
        projection_polys = projection.iter().map(|level| level.basis().len()).sum::<usize>(),
        "projection complete"
    );
    let input_levels = input
        .iter()
        .map(|polynomial| {
            let support = support(polynomial);
            let level = order
                .iter()
                .rposition(|v| support.contains(v))
                .map_or(0, |i| i + 1);
            let basis = level.checked_sub(1).and_then(|axis| {
                let normalized = monic(polynomial);
                projection[axis]
                    .basis()
                    .iter()
                    .position(|p| *p == normalized)
            });
            let negative = polynomial
                .terms()
                .next_back()
                .is_some_and(|(_, c)| c.is_negative());
            InputLevel {
                level,
                basis,
                negative,
            }
        })
        .collect();
    let builder = Builder {
        input,
        order,
        projection: &projection,
        describing_depth,
        input_levels,
    };
    let root = builder.lift(work)?;
    let (cells, nullifications) = work.cad_counts();
    tracing::debug!(target: "symrs::real_geometry", cells, nullifications, "lifting complete");
    Ok(CadTree {
        order: order.to_vec(),
        projection,
        root,
    })
}

struct InputLevel {
    level: usize,
    basis: Option<usize>,
    negative: bool,
}

struct Builder<'a> {
    input: &'a [Polynomial],
    order: &'a [Symbol],
    projection: &'a [ProjectionLevel],
    describing_depth: usize,
    input_levels: Vec<InputLevel>,
}

impl Builder<'_> {
    fn lift(&self, work: &mut Work) -> Result<CadCell, GeometryError> {
        let mut root = self.cell(
            Vec::new(),
            0,
            CadCellKind::Root,
            &vec![None; self.input.len()],
            None,
            work,
        )?;
        let mut pending = vec![&mut root];
        while let Some(cell) = pending.pop() {
            let depth = cell.sample.len();
            let Some(variable) = self.order.get(depth) else {
                continue;
            };
            let stack = stack_roots(self.projection[depth].basis(), variable, &cell.sample, work)?;
            let roots = &stack.roots;
            let width = roots.len().saturating_mul(2).saturating_add(1);
            work.add_cells(width)?;
            cell.children.reserve(width);
            for index in 0..=roots.len() {
                let left = index.checked_sub(1).map(|i| &roots[i]);
                let right = roots.get(index);
                let interior = sector_sample(left, right, work)?;
                let mut sample = cell.sample.clone();
                sample.push((variable.clone(), interior));
                cell.children.push(self.cell(
                    sample,
                    cell.dimension + 1,
                    CadCellKind::Sector,
                    &cell.signs,
                    Some((&stack, 2 * index)),
                    work,
                )?);
                if let Some(section) = right {
                    let mut sample = cell.sample.clone();
                    sample.push((variable.clone(), section.clone()));
                    cell.children.push(self.cell(
                        sample,
                        cell.dimension,
                        CadCellKind::Section,
                        &cell.signs,
                        Some((&stack, 2 * index + 1)),
                        work,
                    )?);
                }
            }
            pending.extend(cell.children.iter_mut().rev());
        }
        Ok(root)
    }

    fn cell(
        &self,
        sample: Vec<(Symbol, RealAlgebraic)>,
        dimension: usize,
        kind: CadCellKind,
        base_signs: &[Option<Ordering>],
        position: Option<(&Stack, usize)>,
        work: &mut Work,
    ) -> Result<CadCell, GeometryError> {
        let depth = sample.len();
        work.step(self.input.len().max(1))?;
        let mut signs = base_signs.to_vec();
        for (index, input) in self.input_levels.iter().enumerate() {
            if input.level != depth {
                continue;
            }
            let cached = input
                .basis
                .zip(position)
                .and_then(|(basis, (stack, index))| stack.sign(basis, index));
            signs[index] = Some(match cached {
                Some(sign) if input.negative => sign.reverse(),
                Some(sign) => sign,
                None => sign_at(&self.input[index], &sample, work)?,
            });
        }
        let signature = if (1..=self.describing_depth).contains(&depth) {
            self.projection[depth - 1]
                .signature()
                .iter()
                .map(|polynomial| sign_at(polynomial, &sample, work))
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        Ok(CadCell {
            kind,
            dimension,
            sample,
            signature,
            signs,
            children: Vec::new(),
        })
    }
}
