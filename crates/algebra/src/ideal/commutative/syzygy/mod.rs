//! Exact polynomial syzygies and Schreyer resolutions over Q and Q(parameters).

mod budget;
mod columns;
mod field;
mod graded;
mod module;

pub use budget::SyzygyLimits;
pub use graded::GradedBettiTable;

use crate::{
    Expr, Polynomial, RationalField, RationalFunctionField, Symbol,
    groebner::ParametricIdeal,
    ideal::ideals::{ModuleIdealError, PolynomialIdeal},
};

use super::{error::CommutativeAlgebraError, ring};
use budget::Work;
use columns::Columns;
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
    parameters: Vec<Symbol>,
    differentials: Vec<ResolutionDifferential>,
    shifts: Option<Vec<Vec<u64>>>,
    betti: Option<GradedBettiTable>,
}

impl SchreyerResolution {
    /// Polynomial ring variables in canonical order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Degree-zero coefficient parameters in canonical order, empty over Q.
    pub fn parameters(&self) -> &[Symbol] {
        &self.parameters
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

impl ParametricIdeal {
    /// Computes relations among the monic generators in [`ParametricIdeal::generators`] order.
    pub fn syzygies(&self) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        self.syzygies_with_limits(SyzygyLimits::default())
    }

    /// Generates relations among the monic generators with explicit work limits.
    pub fn syzygies_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        Presentation::ideal(self, limits)?.syzygies()
    }

    /// Computes a Schreyer resolution of the localized quotient.
    pub fn schreyer_resolution(&self) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        self.schreyer_resolution_with_limits(SyzygyLimits::default())
    }

    /// Computes a Schreyer resolution of the localized quotient, with explicit work limits.
    pub fn schreyer_resolution_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        Presentation::ideal(self, limits)?.resolve(false)
    }

    /// Computes the minimal graded Betti table, with parameters in degree zero.
    pub fn betti_table(&self) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        self.betti_table_with_limits(SyzygyLimits::default())
    }

    /// Computes graded Betti numbers over the function field with explicit work limits.
    pub fn betti_table_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        Presentation::ideal(self, limits)?.betti_table()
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
    Presentation::polynomials(generators, variables, limits)?.syzygies()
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
    Presentation::polynomials(generators, variables, limits)?.resolve(false)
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
    Presentation::polynomials(generators, variables, limits)?.betti_table()
}

/// Generates the kernel of the original row over Q(parameters)[variables].
/// Zero and redundant inputs keep their positions. Each relation is cleared by a single field unit.
pub fn parametric_syzygy_generators(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    parametric_syzygy_generators_with_limits(
        generators,
        variables,
        parameters,
        SyzygyLimits::default(),
    )
}

/// As [`parametric_syzygy_generators`], with explicit work limits.
pub fn parametric_syzygy_generators_with_limits(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
    limits: SyzygyLimits,
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    Presentation::expressions(generators, variables, parameters, limits)?.syzygies()
}

/// Computes a Schreyer resolution over Q(parameters)[variables].
/// Parameter denominators are cleared by compatible changes of basis in adjacent differentials.
pub fn parametric_schreyer_resolution(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    parametric_schreyer_resolution_with_limits(
        generators,
        variables,
        parameters,
        SyzygyLimits::default(),
    )
}

/// As [`parametric_schreyer_resolution`], with explicit work limits.
pub fn parametric_schreyer_resolution_with_limits(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
    limits: SyzygyLimits,
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    Presentation::expressions(generators, variables, parameters, limits)?.resolve(false)
}

/// Computes minimal graded Betti numbers over the rational function field.
/// Only the polynomial variables are graded. Inhomogeneous generators are rejected.
pub fn parametric_graded_betti_table(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    parametric_graded_betti_table_with_limits(
        generators,
        variables,
        parameters,
        SyzygyLimits::default(),
    )
}

/// As [`parametric_graded_betti_table`], with explicit work limits.
pub fn parametric_graded_betti_table_with_limits(
    generators: &[Expr],
    variables: &[Symbol],
    parameters: &[Symbol],
    limits: SyzygyLimits,
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    Presentation::expressions(generators, variables, parameters, limits)?.betti_table()
}

struct Presentation<F: Columns> {
    variables: Vec<Symbol>,
    parameters: Vec<Symbol>,
    input: Vec<Vector<F>>,
    work: Work,
}

impl<F: Columns> Presentation<F> {
    fn syzygies(mut self) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        let relations = module::input_syzygies(&self.input, self.variables.len(), &mut self.work)?;
        relations
            .iter()
            .map(|column| {
                let (entries, _) = F::column(
                    column,
                    self.input.len(),
                    &self.variables,
                    &self.parameters,
                    &[],
                    &mut self.work,
                )?;
                Ok(entries)
            })
            .collect()
    }

    fn betti_table(self) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        self.resolve(true)?
            .betti
            .ok_or(CommutativeAlgebraError::Invariant(
                "graded resolution has no graded Betti table",
            ))
    }

    fn resolve(self, require_graded: bool) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        let Self {
            variables,
            parameters,
            input,
            mut work,
        } = self;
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
        let mut inverse_scales = Vec::new();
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
            let mut columns = Vec::with_capacity(basis.len());
            let mut next_scales = Vec::with_capacity(basis.len());
            for column in basis.vectors() {
                let (entries, inverse) = F::column(
                    column,
                    rows,
                    &variables,
                    &parameters,
                    &inverse_scales,
                    &mut work,
                )?;
                columns.push(entries);
                next_scales.push(inverse);
            }
            inverse_scales = next_scales;
            differentials.push(ResolutionDifferential { rows, columns });
            rows = basis.len();
            basis = basis.next(&mut work)?;
        }
        let betti = shifts
            .as_ref()
            .map(|shifts| {
                GradedBettiTable::build::<F>(
                    shifts,
                    differentials.iter().map(|d| d.columns()),
                    &mut work,
                )
            })
            .transpose()?;
        Ok(SchreyerResolution {
            variables,
            parameters,
            differentials,
            shifts,
            betti,
        })
    }
}

impl Presentation<RationalField> {
    fn polynomials(
        input: &[Polynomial],
        variables: &[Symbol],
        limits: SyzygyLimits,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut work = Work::new(limits);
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
                for (_, coefficient) in polynomial.terms() {
                    work.coefficient(coefficient)?;
                }
                Ok(Vector::polynomial(polynomial, &variables))
            })
            .collect::<Result<_, CommutativeAlgebraError>>()?;
        Ok(Self {
            variables,
            parameters: Vec::new(),
            input: vectors,
            work,
        })
    }
}

impl Presentation<RationalFunctionField> {
    fn expressions(
        generators: &[Expr],
        variables: &[Symbol],
        parameters: &[Symbol],
        limits: SyzygyLimits,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut work = Work::new(limits);
        work.charge(variables.len().saturating_add(parameters.len()))?;
        // An empty basis validates and orders the two symbol blocks without replacing
        // the input row by a reduced presentation or discarding its denominators.
        let mut variables = variables.to_vec();
        variables.sort_unstable();
        let ring = ParametricIdeal::compute(
            &[],
            Some(&variables),
            parameters,
            crate::MonomialOrder::Lex,
            crate::GroebnerLimits::default(),
        )?;
        let identity: Vec<_> = (0..variables.len()).collect();
        let mut input = Vec::new();
        for generator in generators {
            let terms = ring.expression_terms(generator)?;
            input.push(Vector::function_field(&terms, &identity, &mut work)?);
        }
        Ok(Self {
            variables,
            parameters: ring.parameters().to_vec(),
            input,
            work,
        })
    }

    fn ideal(
        ideal: &ParametricIdeal,
        limits: SyzygyLimits,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut work = Work::new(limits);
        work.charge(
            ideal
                .variables()
                .len()
                .saturating_add(ideal.parameters().len()),
        )?;
        // F4 may use a noncanonical variable precedence. Reindex exponents, never generator slots.
        let mut permutation: Vec<_> = (0..ideal.variables().len()).collect();
        permutation.sort_unstable_by_key(|&i| &ideal.variables()[i]);
        let variables = permutation
            .iter()
            .map(|&i| ideal.variables()[i].clone())
            .collect();
        let input = ideal
            .basis_terms()
            .map(|terms| Vector::function_field(terms, &permutation, &mut work))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            variables,
            parameters: ideal.parameters().to_vec(),
            input,
            work,
        })
    }
}

#[cfg(test)]
mod tests;
