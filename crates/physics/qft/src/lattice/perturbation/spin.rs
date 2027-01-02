//! Euclidean chiral-basis gamma matrices as signed monomial matrices.

use symrs_core::Expr;

use super::{Matrix4, Momentum, i, matrix4};

// gamma_mu[row, COLUMNS[mu][row]] = i^PHASES[mu][row].
// Spatial gamma = [[0,-i sigma],[i sigma,0]], gamma_3 = [[0,I],[I,0]].
const COLUMNS: [[usize; 4]; 4] = [[3, 2, 1, 0], [3, 2, 1, 0], [2, 3, 0, 1], [2, 3, 0, 1]];
const PHASES: [[u8; 4]; 4] = [[3, 3, 1, 1], [2, 0, 0, 2], [3, 1, 1, 3], [0, 0, 0, 0]];

pub(super) fn dirac(scalar: &Expr, vector: &Momentum) -> Matrix4 {
    matrix4(|row, col| {
        let diagonal = if row == col {
            scalar.clone()
        } else {
            Expr::integer(0)
        };
        diagonal
            + (0..4)
                .map(|mu| i_gamma_entry(mu, row, col) * &vector[mu])
                .sum::<Expr>()
    })
}

pub(super) fn i_gamma_entry(mu: usize, row: usize, col: usize) -> Expr {
    if COLUMNS[mu][row] == col {
        phase(1 + PHASES[mu][row])
    } else {
        Expr::integer(0)
    }
}

pub(super) fn sigma_entry(mu: usize, nu: usize, row: usize, col: usize) -> Expr {
    debug_assert!(mu < nu);
    let inner = COLUMNS[mu][row];
    if COLUMNS[nu][inner] == col {
        phase(1 + PHASES[mu][row] + PHASES[nu][inner])
    } else {
        Expr::integer(0)
    }
}

fn phase(exponent: u8) -> Expr {
    match exponent % 4 {
        0 => Expr::integer(1),
        1 => i(),
        2 => Expr::integer(-1),
        _ => -i(),
    }
}
