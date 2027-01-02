use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::{RationalFunction, SparseRationalFunctionMatrix, Symbol};
use symrs_algebra::integer_lcm;

use super::jets::{Gradient, SymbolicWork};
use super::{IdentifiabilityLimits, LocalAnalysis, Result, check_limit, validate_function};

impl LocalAnalysis {
    /// Tests whether a rational function of the parameters is constant along
    /// generic infinitesimal fibers (equivalently, has only finitely many values
    /// over generic data). This is not a test of global uniqueness.
    pub fn identifies_combination(
        &self,
        combination: &RationalFunction,
        limits: IdentifiabilityLimits,
    ) -> Result<bool> {
        let allowed: BTreeSet<_> = self.parameters().iter().map(|(symbol, _)| symbol).collect();
        validate_function(combination, &allowed)?;
        let mut work = SymbolicWork::new(limits);
        let gradient = Gradient::new(combination, &mut work)?;
        let partials = self
            .parameters()
            .iter()
            .map(|(symbol, _)| {
                Ok(RationalFunction::from_polynomial(
                    gradient.scaled_partial(symbol, &mut work)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sums = vec![RationalFunction::zero(); self.nullspace.columns()];
        for (parameter, column, entry) in self.parameter_nullspace() {
            let numerator = work.product(partials[parameter].numerator(), entry.numerator())?;
            let product = RationalFunction::new(numerator, entry.denominator().clone())?;
            sums[column] = work.add(&sums[column], &product)?;
        }
        Ok(sums.iter().all(RationalFunction::is_zero))
    }

    /// Finds locally identifiable Laurent monomials in the model parameters.
    ///
    /// The returned integer exponent vectors, in parameter order, form a
    /// **rational vector-space basis** of all admissible exponent directions.
    /// They need not be an integral lattice basis. This is not a generator set
    /// for the entire field of identifiable rational functions, and it does not
    /// certify that any individual monomial is globally identifiable.
    pub fn laurent_monomial_exponents(
        &self,
        limits: IdentifiabilityLimits,
    ) -> Result<Vec<Vec<BigInt>>> {
        let mut work = SymbolicWork::new(limits);
        let mut directions = vec![Vec::new(); self.nullspace.columns()];
        let parameters = self.parameters();
        for (parameter, column, entry) in self.parameter_nullspace() {
            let variable = RationalFunction::variable(parameters[parameter].0.clone());
            let denominator = work.product(entry.denominator(), variable.numerator())?;
            let coefficient = RationalFunction::new(entry.numerator().clone(), denominator)?;
            directions[column].push((parameter, coefficient));
        }
        let (rows, entries) = coefficient_equations(&directions, limits, &mut work)?;
        let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
            rows,
            parameters.len(),
            entries,
            limits.matrix,
        )?;
        let kernel = matrix.nullspace_basis_with_limits(limits.matrix)?;
        let cells = kernel.columns().saturating_mul(kernel.rows());
        check_limit(
            cells > limits.matrix.max_dense_entries,
            "monomial basis entries",
            limits.matrix.max_dense_entries,
        )?;
        let mut basis = vec![vec![BigRational::zero(); kernel.rows()]; kernel.columns()];
        for (row, column, entry) in kernel.iter_nonzero() {
            basis[column][row] = entry
                .as_rational()
                .expect("kernel of a rational matrix is rational");
        }
        Ok(basis
            .into_iter()
            .map(|column| {
                let denominator = column
                    .iter()
                    .map(BigRational::denom)
                    .fold(BigInt::one(), |acc, item| integer_lcm(&acc, item));
                column
                    .into_iter()
                    .map(|entry| (&denominator / entry.denom()) * entry.numer())
                    .collect()
            })
            .collect())
    }

    fn parameter_nullspace(&self) -> impl Iterator<Item = (usize, usize, &RationalFunction)> {
        let offset = self.augmented_dimension() - self.parameters().len();
        self.nullspace
            .iter_nonzero()
            .filter_map(move |(row, column, entry)| {
                row.checked_sub(offset)
                    .map(|parameter| (parameter, column, entry))
            })
    }
}

type CoefficientTriplet = (usize, usize, RationalFunction);

fn coefficient_equations(
    directions: &[Vec<(usize, RationalFunction)>],
    limits: IdentifiabilityLimits,
    work: &mut SymbolicWork,
) -> Result<(usize, Vec<CoefficientTriplet>)> {
    let mut row_count = 0;
    let mut entries = Vec::new();
    let entry_limit = limits
        .matrix
        .max_input_entries
        .min(limits.matrix.max_nonzeros);
    for direction in directions {
        // Taking d log of a Laurent monomial gives a linear expression in its
        // exponents. Clear the common denominator, then equate each coefficient.
        let mut rows = BTreeMap::new();
        for (index, (parameter, entry)) in direction.iter().enumerate() {
            let mut coefficient = entry.numerator().clone();
            for (other, (_, factor)) in direction.iter().enumerate() {
                if other != index {
                    coefficient = work.product(&coefficient, factor.denominator())?;
                }
            }
            work.charge(coefficient.term_count())?;
            for (exponents, value) in coefficient.terms() {
                let monomial: Vec<(&Symbol, u32)> = coefficient
                    .variables()
                    .iter()
                    .zip(exponents.iter().copied())
                    .filter(|&(_, power)| power > 0)
                    .collect();
                let row = match rows.entry(
                    monomial
                        .into_iter()
                        .map(|(symbol, power)| (symbol.clone(), power))
                        .collect::<Vec<_>>(),
                ) {
                    std::collections::btree_map::Entry::Occupied(row) => *row.get(),
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        check_limit(
                            row_count >= limits.matrix.max_rows,
                            "monomial constraint rows",
                            limits.matrix.max_rows,
                        )?;
                        let row = row_count;
                        row_count += 1;
                        *slot.insert(row)
                    }
                };
                check_limit(
                    entries.len() >= entry_limit,
                    "monomial constraint nonzeros",
                    entry_limit,
                )?;
                entries.push((
                    row,
                    *parameter,
                    RationalFunction::from_rational(value.clone()),
                ));
            }
        }
    }
    Ok((row_count, entries))
}
