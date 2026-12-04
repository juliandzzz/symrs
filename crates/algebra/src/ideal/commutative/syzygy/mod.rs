//! Exact polynomial syzygies and Schreyer resolutions over Q.

mod budget;
mod graded;
mod module;

pub use budget::SyzygyLimits;
pub use graded::GradedBettiTable;

use crate::{
    Polynomial, Symbol,
    ideal::ideals::{ModuleIdealError, PolynomialIdeal},
};

use super::{error::CommutativeAlgebraError, ring};
use budget::Work;
use module::{SchreyerBasis, Vector};

/// A polynomial matrix for a differential, stored in column order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolutionDifferential {
    rows: usize,
    columns: Vec<Vec<Polynomial>>,
}

impl ResolutionDifferential {
    /// Number of rows (rank of the target free module).
    pub fn row_count(&self) -> usize {
        self.rows
    }

    /// Number of columns (rank of the source free module).
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Polynomial columns, each ordered by target basis element.
    pub fn columns(&self) -> &[Vec<Polynomial>] {
        &self.columns
    }

    /// Matrix entry at the given zero-based row and column.
    pub fn entry(&self, row: usize, column: usize) -> Option<&Polynomial> {
        self.columns.get(column)?.get(row)
    }
}

/// A possibly nonminimal free resolution of the quotient by the input ideal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchreyerResolution {
    variables: Vec<Symbol>,
    differentials: Vec<ResolutionDifferential>,
    shifts: Option<Vec<Vec<u64>>>,
    betti: Option<GradedBettiTable>,
}

impl SchreyerResolution {
    /// Polynomial ring variables in canonical order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Matrices of d₁, d₂, …, in that order. The first is a Gröbner presentation.
    pub fn differentials(&self) -> &[ResolutionDifferential] {
        &self.differentials
    }

    /// Degrees of the chosen free generators in F₀, F₁, …, for homogeneous input.
    pub fn shifts(&self) -> Option<&[Vec<u64>]> {
        self.shifts.as_deref()
    }

    /// Minimal graded Betti numbers for homogeneous input; not the ranks of the stored matrices.
    pub fn betti_table(&self) -> Option<&GradedBettiTable> {
        self.betti.as_ref()
    }
}

impl PolynomialIdeal {
    /// Generates the relations among the canonical generators returned by
    /// [`PolynomialIdeal::generators`], in the same generator order.
    pub fn syzygies(&self) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        multivariate_syzygy_generators(&self.generators(), self.variables())
    }

    /// Generates the relations among the canonical generators with explicit limits.
    pub fn syzygies_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        multivariate_syzygy_generators_with_limits(&self.generators(), self.variables(), limits)
    }

    /// Computes a free Schreyer resolution of the quotient ring.
    pub fn schreyer_resolution(&self) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        schreyer_resolution(&self.generators(), self.variables())
    }

    /// Computes a free Schreyer resolution with explicit limits.
    pub fn schreyer_resolution_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        schreyer_resolution_with_limits(&self.generators(), self.variables(), limits)
    }

    /// Computes the minimal standard-graded Betti table of a homogeneous quotient.
    pub fn betti_table(&self) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        graded_betti_table(&self.generators(), self.variables())
    }

    /// Computes a minimal graded Betti table with explicit limits.
    pub fn betti_table_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        graded_betti_table_with_limits(&self.generators(), self.variables(), limits)
    }
}

/// Generates the entire kernel of the row of original polynomials.
/// Every returned vector has one entry for each input, including zero and redundant inputs.
pub fn multivariate_syzygy_generators(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    multivariate_syzygy_generators_with_limits(generators, variables, SyzygyLimits::default())
}

/// Generates multivariate syzygies with explicit work limits.
pub fn multivariate_syzygy_generators_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    let mut work = Work::new(limits);
    let (variables, input) = prepare(generators, variables, &mut work)?;
    module::input_syzygies(&input, variables.len(), &mut work)?
        .into_iter()
        .map(|column| column.polynomials(input.len(), &variables, &mut work))
        .collect()
}

/// Computes a finite Schreyer resolution of R/I, with minimal graded Betti numbers
/// when all supplied generators are homogeneous in the standard grading.
pub fn schreyer_resolution(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    schreyer_resolution_with_limits(generators, variables, SyzygyLimits::default())
}

/// Computes a Schreyer resolution with explicit work limits.
pub fn schreyer_resolution_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    resolve(generators, variables, limits, false)
}

/// Computes the minimal standard-graded Betti numbers of R/I for homogeneous input.
pub fn graded_betti_table(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    graded_betti_table_with_limits(generators, variables, SyzygyLimits::default())
}

/// Computes a minimal graded Betti table with explicit work limits.
pub fn graded_betti_table_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    resolve(generators, variables, limits, true)?
        .betti
        .ok_or(CommutativeAlgebraError::Invariant(
            "graded resolution has no graded Betti table",
        ))
}

fn resolve(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
    require_graded: bool,
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    let mut work = Work::new(limits);
    let (variables, input) = prepare(generators, variables, &mut work)?;
    let mut shifts = Some(vec![vec![0]]);
    for value in &input {
        match value.homogeneous_shift(&[0]) {
            Err(CommutativeAlgebraError::NonHomogeneous) if !require_graded => {
                shifts = None;
                break;
            }
            result => {
                result?;
            }
        }
    }

    let mut basis = SchreyerBasis::initial(&input, variables.len(), &mut work)?;
    let mut differentials = Vec::new();
    let mut rows = 1;
    while basis.len() != 0 {
        work.depth(differentials.len() + 1)?;
        if let Some(shifts) = &mut shifts {
            let target = &shifts[differentials.len()];
            let source = basis
                .vectors()
                .map(|column| match column.homogeneous_shift(target) {
                    Ok(Some(shift)) => Ok(shift),
                    Ok(None) | Err(CommutativeAlgebraError::NonHomogeneous) => {
                        Err(CommutativeAlgebraError::Invariant(
                            "nonhomogeneous Schreyer differential column",
                        ))
                    }
                    Err(error) => Err(error),
                })
                .collect::<Result<Vec<_>, _>>()?;
            shifts.push(source);
        }
        let columns = basis
            .vectors()
            .map(|column| column.polynomials(rows, &variables, &mut work))
            .collect::<Result<Vec<_>, _>>()?;
        differentials.push(ResolutionDifferential { rows, columns });
        rows = basis.len();
        basis = basis.next(&mut work)?;
    }
    let betti = shifts
        .as_ref()
        .map(|shifts| {
            GradedBettiTable::build(shifts, differentials.iter().map(|d| d.columns()), &mut work)
        })
        .transpose()?;
    Ok(SchreyerResolution {
        variables,
        differentials,
        shifts,
        betti,
    })
}

fn prepare(
    input: &[Polynomial],
    variables: &[Symbol],
    work: &mut Work,
) -> Result<(Vec<Symbol>, Vec<Vector>), CommutativeAlgebraError> {
    work.charge(input.len().saturating_add(variables.len()))?;
    let mut variables = variables.to_vec();
    variables.sort_unstable();
    if let Some(pair) = variables.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(ModuleIdealError::DuplicateRingVariable(pair[0].name().to_owned()).into());
    }
    let vectors = input
        .iter()
        .map(|polynomial| {
            ring::check_ring(polynomial, &variables)?;
            work.charge(
                polynomial
                    .term_count()
                    .saturating_mul(variables.len().max(1)),
            )?;
            Ok(Vector::polynomial(polynomial, &variables))
        })
        .collect::<Result<_, CommutativeAlgebraError>>()?;
    Ok((variables, vectors))
}

#[cfg(test)]
mod tests;
