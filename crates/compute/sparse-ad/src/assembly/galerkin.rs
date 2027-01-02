//! Compile one element, then evaluate its mapped body and scatter in cell order.

use std::collections::BTreeSet;

use symrs::SymbolicExprMatrix;
use symrs::discretize::fem::{
    FemError,
    weak::{Lagrange, WeakForm},
};
use symrs::numerics::eval_engine::stage::{StageInput, StageProgram};
use symrs_core::{Expr, Symbol, check_cancelled};

use super::mesh::Topology;
use super::{
    AssemblyError, LinearSystem, Neumann, SimplexMesh, SparsityPattern, constraints, ensure_finite,
    filled,
};

/// Reusable sparse scatter and mapped element kernel. Mesh size affects only
/// the loop count, geometry data and scatter slots, never the expression DAG.
pub struct FemAssembly<'a> {
    mesh: &'a SimplexMesh,
    components: usize,
    parameters: Vec<Symbol>,
    kernel: StageProgram,
    geometry: Vec<f64>,
    pattern: SparsityPattern,
    slots: Vec<usize>,
    loads: Vec<usize>,
}

impl<'a> FemAssembly<'a> {
    /// Compile one tensor, broadcasting all non-coordinate symbols as parameters.
    /// The geometry input for each stage is the first vertex followed by the
    /// edges from that vertex, ensuring differences are taken before products.
    pub fn compile(
        mesh: &'a SimplexMesh,
        coordinates: &[Symbol],
        form: &WeakForm,
    ) -> Result<Self, AssemblyError> {
        check_cancelled()?;
        let d = coordinates.len();
        if d != mesh.nodes()[0].len() {
            return Err(AssemblyError::Dimension("physical coordinates"));
        }
        let parameters = parameters(form, coordinates)?;
        let stride = d * (d + 1);
        let mut variables = parameters.clone();
        let symbols = (0usize..)
            .map(|i| Symbol::new(format!("__fem_geometry_{i}")))
            .filter(|s| !coordinates.contains(s) && parameters.binary_search(s).is_err())
            .take(stride);
        variables.extend(symbols);
        let vertices = template(&variables[parameters.len()..], d);
        let tensor = form.element(mesh.order, coordinates, &vertices)?;
        let n = mesh
            .nodes()
            .len()
            .checked_mul(form.components)
            .ok_or(AssemblyError::Size)?;
        SparsityPattern::check_dimensions(n, n)?;
        let outputs = std::iter::once(tensor.measure.clone())
            .chain(tensor.jacobian.iter().map(|(_, _, e)| e.clone()))
            .chain(tensor.load.iter().map(|(_, e)| e.clone()))
            .collect::<Vec<_>>();
        let inputs = (0..variables.len())
            .map(|offset| StageInput {
                offset,
                stride: if offset < parameters.len() { 0 } else { stride },
            })
            .collect::<Vec<_>>();
        let kernel = StageProgram::compile(&variables, &outputs, &inputs, mesh.cells().len())
            .map_err(AssemblyError::Stage)?;
        let count = tensor
            .jacobian
            .len()
            .checked_mul(mesh.cells().len())
            .ok_or(AssemblyError::Size)?;
        let entries = mesh.cells().iter().flat_map(|cell| {
            let global = move |i| global_dof(cell, form.components, i);
            tensor
                .jacobian
                .iter()
                .map(move |&(i, j, _)| (global(i), global(j)))
        });
        let (pattern, slots) = SparsityPattern::scatter_slots(n, n, count, entries)?;
        let mut geometry = Vec::new();
        geometry
            .try_reserve_exact(kernel.input_len() - parameters.len())
            .map_err(|_| AssemblyError::Size)?;
        let mut loads = Vec::new();
        loads
            .try_reserve_exact(tensor.load.len() * mesh.cells().len())
            .map_err(|_| AssemblyError::Size)?;
        for cell in mesh.cells() {
            check_cancelled()?;
            let origin = &mesh.nodes()[cell[0]];
            geometry.extend_from_slice(origin);
            for &vertex in &cell[1..=d] {
                geometry.extend(mesh.nodes()[vertex].iter().zip(origin).map(|(x, o)| x - o));
            }
            let global = |i| global_dof(cell, form.components, i);
            loads.extend(tensor.load.iter().map(|(i, _)| global(*i)));
        }
        ensure_finite(&geometry)?;
        Ok(Self {
            mesh,
            components: form.components,
            parameters,
            kernel,
            geometry,
            pattern,
            slots,
            loads,
        })
    }

    /// Broadcast input order, sorted by symbol.
    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
    }

    /// Loop kernel with output rows `[|det J|, element Jacobian entries, element load entries]`.
    pub fn kernel(&self) -> &StageProgram {
        &self.kernel
    }

    /// Apply the compiled weak form and boundary conditions. Prescribed indices
    /// are `node * components + component`; natural flux defaults to zero.
    pub fn assemble(
        &self,
        parameters: &[f64],
        dirichlet: &[(usize, f64)],
        neumann: &[Neumann],
    ) -> Result<LinearSystem, AssemblyError> {
        check_cancelled()?;
        if parameters.len() != self.parameters.len() {
            return Err(AssemblyError::Dimension("weak form parameters"));
        }
        ensure_finite(parameters)?;
        let fixed = constraints(self.pattern.rows(), dirichlet)?;
        let mut rhs = filled(self.pattern.rows(), 0.0)?;
        self.mesh.add_fluxes(self.components, neumann, &mut rhs)?;
        let mut input = Vec::with_capacity(self.kernel.input_len());
        input.extend_from_slice(parameters);
        input.extend_from_slice(&self.geometry);
        let mut output = filled(self.kernel.output_len(), 0.0)?;
        self.kernel
            .evaluate(&input, &mut output)
            .map_err(AssemblyError::Stage)?;
        let mut values = filled(self.pattern.column_indices().len(), 0.0)?;
        let cells = self.mesh.cells().len();
        let n_matrix = self.slots.len() / cells;
        let n_load = self.loads.len() / cells;
        for (k, element) in output.chunks_exact(1 + n_matrix + n_load).enumerate() {
            check_cancelled()?;
            if element[0] == 0.0 {
                return Err(FemError::SingularMap.into());
            }
            let (matrix, load) = element[1..].split_at(n_matrix);
            for (&a, &slot) in matrix.iter().zip(&self.slots[k * n_matrix..]) {
                values[slot] += a;
            }
            for (&b, &row) in load.iter().zip(&self.loads[k * n_load..]) {
                rhs[row] += b;
            }
        }
        LinearSystem::eliminate(&self.pattern, &values, rhs, &fixed)
    }
}

/// Exact global Jacobian and load before boundary elimination. Uses the same
/// connectivity and cubature as [`FemAssembly`]; for large numerical meshes
/// compile once instead of expanding a symbolic expression per cell.
pub fn assemble_symbolic(
    order: Lagrange,
    coordinates: &[Symbol],
    form: &WeakForm,
    vertices: &[Vec<Expr>],
    cells: &[Vec<usize>],
) -> Result<(SymbolicExprMatrix, Vec<Expr>), AssemblyError> {
    let topology = Topology::new(order, coordinates.len(), vertices.len(), cells)?;
    let n = topology.dofs(vertices.len(), form.components)?;
    let mut entries = Vec::new();
    let mut load = filled(n, Expr::integer(0))?;
    for (vertices_of_cell, cell) in cells.iter().zip(&topology.cells) {
        check_cancelled()?;
        let local = vertices_of_cell
            .iter()
            .map(|&i| vertices[i].clone())
            .collect::<Vec<_>>();
        let tensor = form.element(order, coordinates, &local)?;
        let global = |i| global_dof(cell, form.components, i);
        entries
            .try_reserve(tensor.jacobian.len())
            .map_err(|_| AssemblyError::Size)?;
        entries.extend(
            tensor
                .jacobian
                .into_iter()
                .map(|(i, j, value)| (global(i), global(j), value)),
        );
        for (i, b) in tensor.load {
            load[global(i)] += b;
        }
    }
    let matrix = SymbolicExprMatrix::from_triplets(n, n, entries).map_err(FemError::from)?;
    Ok((matrix, load))
}

fn parameters(form: &WeakForm, coordinates: &[Symbol]) -> Result<Vec<Symbol>, AssemblyError> {
    let mut symbols = BTreeSet::new();
    for coefficient in form
        .linear
        .iter()
        .map(|(_, c)| c)
        .chain(form.bilinear.iter().map(|(_, _, c)| c))
    {
        check_cancelled()?;
        symbols.extend(
            coefficient
                .free_symbols_iter()
                .filter(|s| !coordinates.contains(s))
                .cloned(),
        );
    }
    Ok(symbols.into_iter().collect())
}

fn template(symbols: &[Symbol], d: usize) -> Vec<Vec<Expr>> {
    let origin: Vec<_> = symbols[..d]
        .iter()
        .map(|s| Expr::symbol(s.name()))
        .collect();
    let edges = symbols[d..].chunks_exact(d).map(|row| {
        row.iter()
            .zip(&origin)
            .map(|(s, o)| Expr::symbol(s.name()) + o)
            .collect()
    });
    std::iter::once(origin.clone()).chain(edges).collect()
}

fn global_dof(cell: &[usize], components: usize, local: usize) -> usize {
    cell[local / components] * components + local % components
}
