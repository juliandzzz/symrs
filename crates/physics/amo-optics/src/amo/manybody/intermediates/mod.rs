//! Reusable conventional spin-orbital CCSD contraction intermediates.

use num_rational::BigRational;

use super::{Orbital, TensorEquation, TensorFactor, TensorInput, TensorTerm, ratio};
use Orbital::{Occupied as O, Virtual as V};
use TensorInput::{Fock, Singles, SpinDoubles, SpinInteraction};

/// Named common subexpressions usable by the contraction planner or kernels.
/// `F_ae` and `F_mi` include their diagonal Fock contributions, so no reference
/// choice is hidden in the definitions. They use half-disconnected `τ̃`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CcsdIntermediates {
    pub tau: TensorEquation,
    pub f_ae: TensorEquation,
    pub f_mi: TensorEquation,
    pub w_mnij: TensorEquation,
}

/// Returns explicit spin-orbital equations for `τ_abij`, `F_ae`, `F_mi`, `W_mnij`.
pub fn ccsd_intermediates() -> CcsdIntermediates {
    CcsdIntermediates {
        tau: TensorEquation {
            output_spaces: vec![V, V, O, O],
            terms: tau_terms([0, 1, 2, 3], ratio(1, 1), false, &[], None),
        },
        f_ae: f_ae(),
        f_mi: f_mi(),
        w_mnij: w_mnij(),
    }
}

fn f_ae() -> TensorEquation {
    // Free a,e; summed m,n,f.
    let mut terms = vec![
        term(ratio(1, 1), &[], vec![factor(Fock, [0, 1])]),
        term(
            ratio(-1, 2),
            &[O],
            vec![factor(Fock, [2, 1]), factor(Singles, [0, 2])],
        ),
        term(
            ratio(1, 1),
            &[O, V],
            vec![
                factor(Singles, [3, 2]),
                factor(SpinInteraction, [2, 0, 3, 1]),
            ],
        ),
    ];
    terms.extend(tau_terms(
        [0, 4, 2, 3],
        ratio(-1, 2),
        true,
        &[O, O, V],
        Some(factor(SpinInteraction, [2, 3, 1, 4])),
    ));
    TensorEquation {
        output_spaces: vec![V, V],
        terms,
    }
}

fn f_mi() -> TensorEquation {
    // Free m,i; summed n,e,f.
    let mut terms = vec![
        term(ratio(1, 1), &[], vec![factor(Fock, [0, 1])]),
        term(
            ratio(1, 2),
            &[V],
            vec![factor(Fock, [0, 2]), factor(Singles, [2, 1])],
        ),
        term(
            ratio(1, 1),
            &[O, V],
            vec![
                factor(Singles, [3, 2]),
                factor(SpinInteraction, [0, 2, 1, 3]),
            ],
        ),
    ];
    terms.extend(tau_terms(
        [3, 4, 1, 2],
        ratio(1, 2),
        true,
        &[O, V, V],
        Some(factor(SpinInteraction, [0, 2, 3, 4])),
    ));
    TensorEquation {
        output_spaces: vec![O, O],
        terms,
    }
}

fn w_mnij() -> TensorEquation {
    // Free m,n,i,j; summed e,f.
    let mut terms = vec![
        term(
            ratio(1, 1),
            &[],
            vec![factor(SpinInteraction, [0, 1, 2, 3])],
        ),
        term(
            ratio(1, 1),
            &[V],
            vec![
                factor(Singles, [4, 3]),
                factor(SpinInteraction, [0, 1, 2, 4]),
            ],
        ),
        term(
            ratio(-1, 1),
            &[V],
            vec![
                factor(Singles, [4, 2]),
                factor(SpinInteraction, [0, 1, 3, 4]),
            ],
        ),
    ];
    terms.extend(tau_terms(
        [4, 5, 2, 3],
        ratio(1, 4),
        false,
        &[V, V],
        Some(factor(SpinInteraction, [0, 1, 4, 5])),
    ));
    TensorEquation {
        output_spaces: vec![O; 4],
        terms,
    }
}

fn tau_terms(
    axes @ [a, b, i, j]: [usize; 4],
    coefficient: BigRational,
    half: bool,
    dummies: &[Orbital],
    interaction: Option<TensorFactor>,
) -> Vec<TensorTerm> {
    let disconnected = &coefficient * ratio(1, if half { 2 } else { 1 });
    [
        (coefficient, vec![factor(SpinDoubles, axes)]),
        (
            disconnected.clone(),
            vec![factor(Singles, [a, i]), factor(Singles, [b, j])],
        ),
        (
            -disconnected,
            vec![factor(Singles, [a, j]), factor(Singles, [b, i])],
        ),
    ]
    .into_iter()
    .map(|(coefficient, mut factors)| {
        factors.extend(interaction.iter().cloned());
        term(coefficient, dummies, factors)
    })
    .collect()
}

fn term(coefficient: BigRational, dummies: &[Orbital], factors: Vec<TensorFactor>) -> TensorTerm {
    TensorTerm {
        coefficient,
        dummy_spaces: dummies.to_vec(),
        factors,
    }
}

fn factor<const N: usize>(tensor: TensorInput, axes: [usize; N]) -> TensorFactor {
    TensorFactor {
        tensor,
        axes: axes.into(),
    }
}
