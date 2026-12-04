//! Deterministic separating-form search for cyclic quotient generators.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::linear_algebra::{
    ExactWork, Matrix, add_scaled_matrix, columns_to_matrix, matrix_vector, solve_square,
    zero_matrix,
};
use super::{RurError, RurResource, resource_error};

pub(super) struct Separator {
    pub(super) candidate: usize,
    pub(super) coefficients: Vec<BigRational>,
    pub(super) matrix: Matrix,
    pub(super) powers: Vec<Vec<BigRational>>,
    pub(super) minimal_polynomial: Vec<BigRational>,
}
pub(super) fn find_separator(
    variables: &[Matrix],
    work: &mut ExactWork,
) -> Result<Separator, RurError> {
    let dimension = variables.first().map(Vec::len).unwrap_or(1);
    for candidate in 0..work.limits.max_separator_candidates {
        let integer = BigRational::from_integer(BigInt::from(candidate));
        let mut coefficient = BigRational::one();
        let mut coefficients = Vec::with_capacity(variables.len());
        let mut matrix = zero_matrix(dimension);
        for (index, variable) in variables.iter().enumerate() {
            coefficients.push(coefficient.clone());
            add_scaled_matrix(&mut matrix, variable, &coefficient, work)?;
            if index + 1 < variables.len() {
                coefficient *= &integer;
                work.check_rational(&coefficient)?;
            }
        }
        let mut powers = Vec::with_capacity(dimension + 1);
        let mut power = vec![BigRational::zero(); dimension];
        if dimension > 0 {
            power[0] = BigRational::one();
        }
        powers.push(power.clone());
        for _ in 0..dimension {
            power = matrix_vector(&matrix, &power, work)?;
            powers.push(power.clone());
        }
        let krylov = columns_to_matrix(&powers[..dimension], dimension);
        let Some(relation) = solve_square(&krylov, &powers[dimension], work)? else {
            continue;
        };
        let mut minimal_polynomial = relation.iter().map(|value| -value).collect::<Vec<_>>();
        minimal_polynomial.push(BigRational::one());
        return Ok(Separator {
            candidate,
            coefficients,
            matrix,
            powers,
            minimal_polynomial,
        });
    }
    Err(resource_error(
        RurResource::SeparatorCandidates,
        work.limits.max_separator_candidates,
    ))
}
