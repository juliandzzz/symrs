//! Exact forward sensitivity systems and standalone binary64 RHS kernels.

use std::collections::BTreeSet;

use symrs::math::{
    CodegenError, OptimizationError, emit_optimized_c, emit_optimized_rust,
    optimize_for_evaluation_with_variables,
};
use symrs_core::{BudgetExceeded, Expr, Symbol, check_cancelled};
use thiserror::Error;

use crate::ad::{SparseAdError, sparse_jacobian};
use crate::kernel::KernelLanguage;

/// An explicit ODE and its variational equations in parameter-major order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ForwardSensitivitySystem {
    state_rhs: Vec<Expr>,
    derivatives: Vec<Expr>,
}

/// Failure in an exact forward sensitivity system or its numeric lowering.
#[derive(Debug, Error)]
pub enum SensitivityError {
    #[error("expected one RHS per state and one sensitivity per parameter-state pair")]
    Shape,
    #[error("state, parameter, and sensitivity coordinates overlap at {0}")]
    DuplicateCoordinate(Symbol),
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Codegen(#[from] CodegenError),
}

impl ForwardSensitivitySystem {
    /// Forms `dS_j/dt = (∂f/∂x) S_j + ∂f/∂θ_j` using the sparse symbolic Jacobian.
    /// Symbols outside `states` and `parameters` (including known inputs) are
    /// held fixed. The caller supplies `S_j(0) = ∂x(0)/∂θ_j` when integrating.
    /// `sensitivities[j * states.len() + i]` names ∂x_i/∂θ_j. These symbols
    /// must be fresh, including with respect to inputs and domain guards.
    pub fn derive(
        rhs: &[Expr],
        states: &[Symbol],
        parameters: &[Symbol],
        sensitivities: &[Symbol],
    ) -> Result<Self, SensitivityError> {
        let n = states.len();
        if rhs.len() != n || n.checked_mul(parameters.len()) != Some(sensitivities.len()) {
            return Err(SensitivityError::Shape);
        }
        let variables: Vec<_> = states.iter().chain(parameters).cloned().collect();
        let mut occupied = BTreeSet::new();
        for symbol in &variables {
            if !occupied.insert(symbol) {
                return Err(SensitivityError::DuplicateCoordinate(symbol.clone()));
            }
        }
        occupied.extend(rhs.iter().flat_map(Expr::free_symbols_iter));
        for symbol in sensitivities {
            if !occupied.insert(symbol) {
                return Err(SensitivityError::DuplicateCoordinate(symbol.clone()));
            }
        }
        let jac = sparse_jacobian(rhs, &variables)?;
        let pattern = jac.pattern();
        let mut derivatives = vec![Expr::integer(0); sensitivities.len()];
        for (row, equation) in rhs.iter().enumerate() {
            let columns = pattern.row(row);
            let start = pattern.row_offsets()[row];
            let values = &jac.values()[start..start + columns.len()];
            // Sorted CSR places J_x before J_θ. Walk the forcing terms once per row.
            let split = columns.partition_point(|&col| col < n);
            let mut forcing = columns[split..]
                .iter()
                .copied()
                .zip(&values[split..])
                .peekable();
            for parameter in 0..parameters.len() {
                check_cancelled()
                    .map_err(BudgetExceeded::from)
                    .map_err(SparseAdError::from)?;
                let offset = parameter * n;
                let linear = columns[..split]
                    .iter()
                    .zip(values)
                    .map(|(&col, value)| value * Expr::from(sensitivities[offset + col].clone()));
                let direct = forcing
                    .next_if(|&(column, _)| column == n + parameter)
                    .map(|(_, value)| value.clone());
                // Structural zeros are defined only on the source equation’s domain.
                derivatives[offset + row] = Expr::add(linear.chain(direct))
                    .with_conditions(equation.domain_conditions().iter().cloned());
            }
        }
        Ok(Self {
            state_rhs: rhs.to_vec(),
            derivatives,
        })
    }

    pub fn state_rhs(&self) -> &[Expr] {
        &self.state_rhs
    }

    /// Entry `j * state_rhs().len() + i` is the RHS for ∂x_i/∂θ_j.
    pub fn derivatives(&self) -> &[Expr] {
        &self.derivatives
    }

    /// Emits `prefix_x{i}` for states and `prefix_p{j}_x{i}` for sensitivities.
    /// All functions take the same ordered inputs and return a binary64 value.
    /// Unrepresentable domains are errors; code generation is not a certificate.
    pub fn emit_kernel(
        &self,
        variables: &[Symbol],
        prefix: &str,
        language: KernelLanguage,
    ) -> Result<String, SensitivityError> {
        let mut source = String::new();
        for (state, rhs) in self.state_rhs.iter().enumerate() {
            emit(
                &mut source,
                rhs,
                variables,
                &format!("{prefix}_x{state}"),
                language,
            )?;
        }
        let n = self.state_rhs.len();
        for (index, rhs) in self.derivatives.iter().enumerate() {
            emit(
                &mut source,
                rhs,
                variables,
                &format!("{prefix}_p{}_x{}", index / n, index % n),
                language,
            )?;
        }
        Ok(source)
    }
}

fn emit(
    source: &mut String,
    rhs: &Expr,
    variables: &[Symbol],
    name: &str,
    language: KernelLanguage,
) -> Result<(), SensitivityError> {
    let program = optimize_for_evaluation_with_variables(rhs, variables)?;
    let module = match language {
        KernelLanguage::C99 => emit_optimized_c(&program, name)?,
        KernelLanguage::Rust => emit_optimized_rust(&program, name)?,
    };
    source.push_str(&module);
    source.push('\n');
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_variations_include_forcing_and_guarded_zero_rows() {
        let states = ["x", "y", "z", "w"].map(Symbol::new);
        let parameters = ["a", "b"].map(Symbol::new);
        let s = ["ax", "ay", "az", "aw", "bx", "by", "bz", "bw"].map(Symbol::new);
        let [x, y, _, _] = states.clone().map(Expr::from);
        let [a, b] = parameters.clone().map(Expr::from);
        let rhs = [
            &a * &x + &b,
            y + &x,
            b,
            Expr::pow(Expr::symbol("u"), -1).unwrap(),
        ];
        let system = ForwardSensitivitySystem::derive(&rhs, &states, &parameters, &s).unwrap();
        let [ax, ay, _, _, bx, by, _, _] = s.map(Expr::from);
        let zero = Expr::integer(0).with_conditions(rhs[3].domain_conditions().iter().cloned());
        assert_eq!(system.state_rhs(), rhs);
        assert_eq!(
            system.derivatives(),
            [
                &a * &ax + x,
                ax + ay,
                Expr::integer(0),
                zero.clone(),
                a * &bx + 1,
                bx + by,
                Expr::integer(1),
                zero,
            ]
        );
    }

    #[test]
    fn rejects_inconsistent_axes_and_duplicate_coordinates() {
        let x = Symbol::new("x");
        let states = [x.clone()];
        let rhs = [Expr::from(x.clone())];
        let parameters = [Symbol::new("a")];
        assert!(matches!(
            ForwardSensitivitySystem::derive(&[], &states, &[], &[]),
            Err(SensitivityError::Shape)
        ));
        assert!(matches!(
            ForwardSensitivitySystem::derive(&rhs, &states, &parameters, &[]),
            Err(SensitivityError::Shape)
        ));
        assert!(
            matches!(ForwardSensitivitySystem::derive(&rhs, &states, &parameters, &states), Err(SensitivityError::DuplicateCoordinate(s)) if s == x)
        );
        let system = ForwardSensitivitySystem::derive(&rhs, &states, &[], &[]).unwrap();
        assert!(system.derivatives().is_empty());
    }
}
