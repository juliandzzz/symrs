//! Exact forward sensitivity systems and standalone binary64 RHS kernels.

use std::{array, collections::BTreeSet};

use symrs::math::{CodegenError, emit_optimized_c, emit_optimized_rust};
use symrs::{Expr, OptimizationError, Symbol, optimize_for_evaluation_with_variables};
use symrs_sparse_ad::{
    ad::{SparseAdError, sparse_jacobian},
    kernel::KernelLanguage,
};
use thiserror::Error;

/// State and parameter-major forward sensitivity RHS of a three-state model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ForwardSensitivity {
    state_rhs: [Expr; 3],
    derivatives: Vec<[Expr; 3]>,
}

/// Failure in an exact forward sensitivity system or its numeric lowering.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SensitivityError {
    #[error("supply one sensitivity state triple per parameter")]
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

impl ForwardSensitivity {
    /// Forms `dS_j/dt = (∂f/∂x) S_j + ∂f/∂θ_j` using the sparse symbolic Jacobian.
    /// Symbols outside `states` and `parameters` (including known inputs) are
    /// held fixed. The caller supplies `S_j(0) = ∂x(0)/∂θ_j` when integrating.
    pub fn derive(
        rhs: &[Expr; 3],
        states: &[Symbol; 3],
        parameters: &[Symbol],
        sensitivities: &[[Symbol; 3]],
    ) -> Result<Self, SensitivityError> {
        if sensitivities.len() != parameters.len() {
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
        for symbol in sensitivities.iter().flatten() {
            if !occupied.insert(symbol) {
                return Err(SensitivityError::DuplicateCoordinate(symbol.clone()));
            }
        }
        let jac = sparse_jacobian(rhs, &variables)?;
        let pattern = jac.pattern();
        let mut derivatives = vec![array::from_fn(|_| Expr::integer(0)); parameters.len()];
        for (row, bounds) in pattern.row_offsets().windows(2).enumerate() {
            for index in bounds[0]..bounds[1] {
                let value = &jac.values()[index];
                let col = pattern.column_indices()[index];
                if col < states.len() {
                    for (derivative, symbols) in derivatives.iter_mut().zip(sensitivities) {
                        derivative[row] =
                            &derivative[row] + value * Expr::from(symbols[col].clone());
                    }
                } else {
                    let derivative = &mut derivatives[col - states.len()][row];
                    *derivative = &*derivative + value;
                }
            }
            // Even a zero sensitivity equation retains the source domain.
            for derivative in &mut derivatives {
                derivative[row] =
                    derivative[row].with_conditions(rhs[row].domain_conditions().iter().cloned());
            }
        }
        Ok(Self {
            state_rhs: rhs.clone(),
            derivatives,
        })
    }

    pub fn state_rhs(&self) -> &[Expr; 3] {
        &self.state_rhs
    }

    /// Derivatives in parameter order, each in `(C, R, P)` order for full TMDD.
    pub fn derivatives(&self) -> &[[Expr; 3]] {
        &self.derivatives
    }

    /// Emits scalar functions `prefix_x0` through `prefix_x2` for the state RHS
    /// and `prefix_p{j}_x{i}` for sensitivities. All share the supplied input
    /// order, including known inputs, and return a binary64 value.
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
        for (parameter, derivatives) in self.derivatives.iter().enumerate() {
            for (state, rhs) in derivatives.iter().enumerate() {
                emit(
                    &mut source,
                    rhs,
                    variables,
                    &format!("{prefix}_p{parameter}_x{state}"),
                    language,
                )?;
            }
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
    use crate::pharmacology::tmdd::TmddRates;
    use symrs::RationalFunction;

    #[test]
    fn full_tmdd_sensitivity_includes_linearized_binding_and_direct_parameter_forcing() {
        let states = ["c", "r", "p"].map(Symbol::new);
        let parameters = [Symbol::new("kon"), Symbol::new("kint")];
        let sensitivity = [
            ["sc", "sr", "sp"].map(Symbol::new),
            ["tc", "tr", "tp"].map(Symbol::new),
        ];
        let input = Symbol::new("u");
        let [c, r, p] = states.clone().map(Expr::from);
        let [kon, kint] = parameters.clone().map(Expr::from);
        let rates = TmddRates {
            linear_elimination: Expr::integer(2),
            association: kon.clone(),
            dissociation: Expr::integer(3),
            receptor_synthesis: Expr::integer(4),
            receptor_degradation: Expr::integer(5),
            complex_internalization: kint.clone(),
        };
        let rhs = rates.rhs(
            &[c.clone(), r.clone(), p.clone()],
            &Expr::from(input.clone()),
        );
        let system = ForwardSensitivity::derive(&rhs, &states, &parameters, &sensitivity).unwrap();
        let [[sc, sr, sp], [tc, tr, tp]] = sensitivity.clone().map(|triple| triple.map(Expr::from));
        let association = &kon * (&r * &sc + &c * &sr) + &c * &r - 3 * &sp;
        let internalization = &kon * (&r * &tc + &c * &tr) - 3 * &tp;
        let expected = [
            [
                -2 * sc - &association,
                -5 * sr - &association,
                association - kint.clone() * sp,
            ],
            [
                -2 * tc - &internalization,
                -5 * tr - &internalization,
                internalization - kint * tp - p,
            ],
        ];
        for (actual, expected) in system
            .derivatives()
            .iter()
            .flatten()
            .zip(expected.into_iter().flatten())
        {
            assert!(
                RationalFunction::from_expr_algebraic(&(actual - expected))
                    .unwrap()
                    .is_zero()
            );
        }
        let order: Vec<_> = states
            .into_iter()
            .chain(parameters)
            .chain([input])
            .chain(sensitivity.into_iter().flatten())
            .collect();
        let c99 = system
            .emit_kernel(&order, "tmdd", KernelLanguage::C99)
            .unwrap();
        let rust = system
            .emit_kernel(&order, "tmdd", KernelLanguage::Rust)
            .unwrap();
        assert!(c99.contains("double tmdd_p1_x2(double x0"));
        assert!(rust.contains("pub fn tmdd_p1_x2(x0: f64"));
        assert!(
            system
                .emit_kernel(&order[..3], "tmdd", KernelLanguage::Rust)
                .is_err()
        );
    }

    #[test]
    fn zero_sensitivity_preserves_rhs_domain_and_input_symbols_cannot_be_reused() {
        let states = ["c", "r", "p"].map(Symbol::new);
        let parameters = [Symbol::new("k")];
        let input = Symbol::new("u");
        let c = Expr::from(states[0].clone());
        let rhs = [
            Expr::pow(Expr::from(input), -1).unwrap(),
            c,
            Expr::integer(0),
        ];
        let sensitivity = [["sc", "sr", "sp"].map(Symbol::new)];
        let exact = ForwardSensitivity::derive(&rhs, &states, &parameters, &sensitivity).unwrap();
        assert!(exact.derivatives()[0][0].is_zero());
        assert_eq!(
            exact.derivatives()[0][0].domain_conditions(),
            rhs[0].domain_conditions()
        );
        let overlap = [["sc", "u", "sp"].map(Symbol::new)];
        assert!(
            matches!(ForwardSensitivity::derive(&rhs, &states, &parameters, &overlap), Err(SensitivityError::DuplicateCoordinate(s)) if s == Symbol::new("u"))
        );
    }
}
