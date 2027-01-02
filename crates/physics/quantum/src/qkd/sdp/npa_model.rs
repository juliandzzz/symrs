use std::collections::BTreeMap;

use super::super::npa::{NpaMatrix, NpaWord};
use super::matrix::{Coefficients, scaled_identity};
use super::{SdpBlock, SdpError, SdpOptions, SdpProblem, SdpSolution, check_size};

/// An observed affine equality in real moments, such as a measured correlator
/// or a linear combination defining a Bell score.
#[derive(Clone, Debug, PartialEq)]
pub struct NpaConstraint {
    pub terms: Vec<(NpaWord, f64)>,
    pub value: f64,
}

struct NpaCoordinates<'a> {
    equalities: Vec<Coefficients>,
    rhs: Vec<f64>,
    representatives: BTreeMap<&'a NpaWord, (usize, usize)>,
}

/// Maximize a linear Bell functional using the supplied NPA relaxation.
///
/// The returned SDP minimizes the *negative* functional: `-dual_objective`
/// estimates the upper bound and `-primal_objective` is the relaxation witness
/// value. This is floating-point, not an exact SOS or a quantum strategy.
///
/// ```
/// use symrs_quantum::qkd::{
///     npa::{NpaLevel, NpaMatrix, chsh_terms},
///     sdp::{SdpOptions, solve_npa_bound},
/// };
///
/// let moment_matrix = NpaMatrix::for_chsh(NpaLevel::One)?;
/// let objective = chsh_terms().map(|(word, weight)| (word, f64::from(weight)));
/// let solution = solve_npa_bound(&moment_matrix, &objective, SdpOptions::default())?;
/// assert!((-solution.dual_objective - 2.0 * 2.0_f64.sqrt()).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn solve_npa_bound(
    moments: &NpaMatrix,
    terms: &[(NpaWord, f64)],
    options: SdpOptions,
) -> Result<SdpSolution, SdpError> {
    solve_npa_bound_with_constraints(moments, terms, &[], options)
}

/// Maximize an NPA functional conditioned on observed affine equalities.
///
/// Each input term multiplies the real part of its moment, so the real part of
/// a complex Hermitian feasible matrix preserves all objective and observation
/// values and remains positive semidefinite. Equalities must be independent
/// modulo NPA moment identifications; the solver targets strictly feasible
/// instances. Multipliers are ordered by normalized/identified upper-triangle
/// entries in row-major order, then by the user's observed equalities.
pub fn solve_npa_bound_with_constraints(
    moments: &NpaMatrix,
    terms: &[(NpaWord, f64)],
    observations: &[NpaConstraint],
    options: SdpOptions,
) -> Result<SdpSolution, SdpError> {
    build_npa_problem(moments, terms, observations)?.solve(options)
}

pub(super) fn build_npa_problem(
    moments: &NpaMatrix,
    terms: &[(NpaWord, f64)],
    observations: &[NpaConstraint],
) -> Result<SdpProblem, SdpError> {
    let dimension = moments.dimension();
    let NpaCoordinates {
        mut equalities,
        mut rhs,
        representatives,
    } = coordinates(moments);
    check_size(
        dimension,
        equalities.len().saturating_add(observations.len()),
    )?;
    let mut objective = scaled_identity(dimension, 0.);
    linear_functional(&representatives, terms, SdpError::NpaObjective)?
        .accumulate(-1.0, &mut objective);
    for NpaConstraint { terms, value } in observations {
        let invalid = SdpError::Equality(equalities.len());
        if !value.is_finite() {
            return Err(invalid);
        }
        equalities.push(linear_functional(&representatives, terms, invalid)?);
        rhs.push(*value);
    }
    Ok(SdpProblem {
        objective,
        equalities,
        rhs,
        blocks: vec![SdpBlock::Dense(dimension)],
    })
}

fn coordinates(moments: &NpaMatrix) -> NpaCoordinates<'_> {
    let word_at = |row, col| moments.entry(row, col).expect("valid moment coordinates");
    let identity = word_at(0, 0);
    let mut equalities = Vec::new();
    let mut rhs = Vec::new();
    let mut representatives = BTreeMap::from([(identity, (0, 0))]);
    for row in 0..moments.dimension() {
        for col in row..moments.dimension() {
            let moment = word_at(row, col);
            let cell = cell_coefficient(row, col, 1.0);
            if moment == identity {
                equalities.push(Coefficients(vec![cell]));
                rhs.push(1.0);
            } else if let Some(&(r, c)) = representatives.get(moment) {
                equalities.push(Coefficients(vec![cell_coefficient(r, c, -1.0), cell]));
                rhs.push(0.0);
            } else {
                representatives.insert(moment, (row, col));
                representatives.insert(word_at(col, row), (row, col));
            }
        }
    }
    NpaCoordinates {
        equalities,
        rhs,
        representatives,
    }
}

fn linear_functional(
    coordinates: &BTreeMap<&NpaWord, (usize, usize)>,
    terms: &[(NpaWord, f64)],
    invalid: SdpError,
) -> Result<Coefficients, SdpError> {
    let mut weights = BTreeMap::new();
    for (word, coefficient) in terms {
        let &cell = coordinates
            .get(word)
            .ok_or_else(|| SdpError::MissingMoment(word.clone()))?;
        *weights.entry(cell).or_insert(0.0) += coefficient;
    }
    if weights.values().any(|w| !w.is_finite()) {
        return Err(invalid);
    }
    Ok(Coefficients(
        weights
            .into_iter()
            .filter(|(_, w)| *w != 0.0)
            .map(|((r, c), w)| cell_coefficient(r, c, w))
            .collect(),
    ))
}

fn cell_coefficient(row: usize, col: usize, weight: f64) -> (usize, usize, f64) {
    (row, col, if row == col { weight } else { 0.5 * weight })
}
