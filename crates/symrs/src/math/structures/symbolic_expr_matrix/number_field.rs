use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::UniPolynomial;
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError,
};
use symrs_algebra::linear::{
    exact_field::FieldError,
    online_basis::{OnlineBasis, PivotDirection},
};

use super::berkowitz::rational_characteristic;
use super::field::{FieldMeter, FieldWork, RationalEntry};
use super::{SymbolicMatrixError, SymbolicMatrixLimits};
use crate::math::reasoning::radical_roots::radical_roots;
use crate::math::{
    FactorizationLimits, FactorizationOutcome, factor_univariate_polynomial_with_limits,
};
use crate::{Expr, Symbol};

type Triplets = Vec<(usize, usize, Expr)>;

pub(super) fn rational_jordan_entries(
    dimension: usize,
    entries: &[RationalEntry<'_>],
    limits: SymbolicMatrixLimits,
) -> Result<(Triplets, Triplets), SymbolicMatrixError> {
    let mut work = FieldWork::new(limits);
    let mut basis = Vec::new();
    let mut blocks = Vec::new();
    let mut column = 0;
    for factor in rational_spectral_factors(dimension, entries, &mut work)? {
        crate::check_cancelled()?;
        let shifted = ShiftedMatrix::new(dimension, entries, factor.field, &mut work)?;
        let chains = shifted.jordan_chains(factor.multiplicity, &mut work)?;
        // Each embedding preserves the chain identities and independence.
        // Generalized eigenspaces for the distinct roots form a direct sum.
        for root in &factor.roots {
            for chain in &chains {
                for (offset, vector) in chain.iter().enumerate() {
                    crate::check_cancelled()?;
                    blocks.push((column, column, root.clone()));
                    if offset != 0 {
                        blocks.push((column - 1, column, Expr::integer(1)));
                    }
                    basis.extend(
                        vector
                            .iter()
                            .enumerate()
                            .filter(|(_, entry)| !entry.is_zero())
                            .map(|(row, entry)| (row, column, embed(entry, root))),
                    );
                    column += 1;
                }
            }
        }
    }
    assert_eq!(
        column, dimension,
        "Jordan chains span the generalized eigenspaces"
    );
    Ok((basis, blocks))
}

pub(super) struct RationalEigenspace {
    pub(super) roots: Vec<Expr>,
    pub(super) multiplicity: usize,
    pub(super) basis: Vec<Vec<AlgExtElem>>,
    pub(super) generator: AlgExtElem,
}

pub(super) fn rational_eigenspaces(
    dimension: usize,
    entries: &[RationalEntry<'_>],
    work: &mut FieldWork,
) -> Result<Vec<RationalEigenspace>, SymbolicMatrixError> {
    rational_spectral_factors(dimension, entries, work)?
        .into_iter()
        .map(|factor| {
            let generator = factor.field.generator();
            let shifted = ShiftedMatrix::new(dimension, entries, factor.field, work)?;
            Ok(RationalEigenspace {
                roots: factor.roots,
                multiplicity: factor.multiplicity,
                basis: shifted.kernel(work)?,
                generator,
            })
        })
        .collect()
}

struct RationalSpectralFactor {
    field: AlgebraicExtension,
    roots: Vec<Expr>,
    multiplicity: usize,
}

fn rational_spectral_factors(
    dimension: usize,
    entries: &[RationalEntry<'_>],
    work: &mut FieldWork,
) -> Result<Vec<RationalSpectralFactor>, SymbolicMatrixError> {
    super::check_storage::<AlgExtElem>(dimension, dimension)?;
    let variable = Symbol::new("t");
    let characteristic =
        rational_characteristic(dimension, entries, work)?.to_polynomial(&variable);
    let factor_limits = FactorizationLimits {
        max_degree: dimension,
        max_recombination_subsets: work.remaining(),
        ..FactorizationLimits::default()
    };
    let factors = match factor_univariate_polynomial_with_limits(&characteristic, factor_limits)? {
        FactorizationOutcome::Complete(factors) => factors,
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(SymbolicMatrixError::JordanFactorizationLimit {
                resource: limit.resource,
                limit: limit.limit,
            });
        }
        FactorizationOutcome::Zero | FactorizationOutcome::Unsupported(_) => {
            unreachable!("characteristic polynomial is monic and univariate")
        }
    };
    factors
        .factors()
        .iter()
        .map(|factor| {
            crate::check_cancelled()?;
            let polynomial =
                UniPolynomial::from_polynomial(factor.polynomial(), &variable, dimension).expect(
                    "a characteristic factor is univariate and bounded by the matrix order",
                );
            let coefficients = polynomial.coefficients().to_vec();
            let roots = conjugates(&coefficients)?;
            let field = AlgebraicExtension::new(coefficients, roots[0].clone())?;
            Ok(RationalSpectralFactor {
                field,
                roots,
                multiplicity: factor.multiplicity() as usize,
            })
        })
        .collect()
}

pub(super) fn conjugates(coefficients: &[BigRational]) -> Result<Vec<Expr>, SymbolicMatrixError> {
    let degree = coefficients.len() - 1;
    if degree <= 2 {
        let expressions = coefficients
            .iter()
            .cloned()
            .map(Expr::from_normalized_rational)
            .collect::<Vec<_>>();
        let roots = radical_roots(&expressions).expect("rational linear and quadratic roots exist");
        assert_eq!(
            roots.len(),
            degree,
            "irreducible factors over Q are separable"
        );
        return Ok(roots.into_iter().map(|(root, _)| root).collect());
    }
    let mut roots = Vec::with_capacity(degree);
    for index in 0..degree {
        crate::check_cancelled()?;
        match AlgebraicRoot::new(coefficients.iter().cloned(), index) {
            Ok(root) => roots.push(root.to_expr()),
            Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
            Err(error) => return Err(error.into()),
        }
    }
    for index in 0..degree - roots.len() {
        crate::check_cancelled()?;
        roots.push(ComplexAlgebraicRoot::new(coefficients.iter().cloned(), index)?.to_expr());
    }
    Ok(roots)
}

pub(super) fn embed(entry: &AlgExtElem, root: &Expr) -> Expr {
    Expr::add((0..entry.field().degree()).filter_map(|power| {
        let coefficient = entry.coefficient(power);
        if coefficient.is_zero() {
            return None;
        }
        let coefficient = Expr::from_normalized_rational(coefficient);
        Some(if power == 0 {
            coefficient
        } else {
            Expr::mul([
                coefficient,
                Expr::pow(root.clone(), power).expect("positive power"),
            ])
        })
    }))
}

type Vector = Vec<AlgExtElem>;

struct ShiftedMatrix {
    field: AlgebraicExtension,
    dimension: usize,
    entries: Vec<(usize, usize, AlgExtElem)>,
}

impl ShiftedMatrix {
    fn new(
        dimension: usize,
        source: &[RationalEntry<'_>],
        field: AlgebraicExtension,
        work: &mut FieldWork,
    ) -> Result<Self, SymbolicMatrixError> {
        let alpha = field.generator();
        let mut diagonal = vec![alpha.neg(); dimension];
        let mut entries = Vec::new();
        for &(row, column, value) in source {
            crate::check_cancelled()?;
            let value = field.from_rational(value.clone());
            if row == column {
                work.charge(1)?;
                diagonal[row] = value.sub(&alpha)?;
            } else {
                entries.push((row, column, value));
            }
        }
        entries.extend(
            diagonal
                .into_iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
                .map(|(index, value)| (index, index, value)),
        );
        Ok(Self {
            field,
            dimension,
            entries,
        })
    }

    fn kernel(&self, work: &mut FieldWork) -> Result<Vec<Vector>, SymbolicMatrixError> {
        let mut columns = vec![BTreeMap::new(); self.dimension];
        for (row, column, value) in &self.entries {
            crate::check_cancelled()?;
            columns[*column].insert(*row, value.clone());
        }
        self.column_relations(columns, work)
    }

    // Recording each dependent column against earlier independent ones gives
    // the canonical kernel vectors in increasing order of free coordinates.
    fn column_relations(
        &self,
        columns: impl IntoIterator<Item = BTreeMap<usize, AlgExtElem>>,
        work: &mut FieldWork,
    ) -> Result<Vec<Vector>, SymbolicMatrixError> {
        let mut basis = OnlineBasis::new(self.field.clone(), PivotDirection::Ascending);
        let mut pivots = Vec::new();
        let mut relations = Vec::new();
        for (index, column) in columns.into_iter().enumerate() {
            let coordinates = metered_basis(work, |meter| {
                basis.insert_with_coordinates_metered(column, meter)
            })?;
            if let Some(coordinates) = coordinates {
                let mut relation = unit_vector(&self.field, self.dimension, index);
                for (i, coefficient) in coordinates {
                    relation[pivots[i]] = coefficient.neg();
                }
                relations.push(relation);
            } else {
                pivots.push(index);
            }
        }
        Ok(relations)
    }

    fn jordan_chains(
        &self,
        multiplicity: usize,
        work: &mut FieldWork,
    ) -> Result<Vec<Vec<Vector>>, SymbolicMatrixError> {
        let mut powers = (0..self.dimension)
            .map(|index| unit_vector(&self.field, self.dimension, index))
            .collect::<Vec<_>>();
        let mut kernels = Vec::new();
        for _ in 0..multiplicity {
            for column in &mut powers {
                crate::check_cancelled()?;
                *column = self.apply(column, work)?;
            }
            let kernel = self.column_relations(powers.iter().map(|column| sparse(column)), work)?;
            let complete = kernel.len() == multiplicity;
            kernels.push(kernel);
            if complete {
                break;
            }
        }

        // Extend the nested spaces N^(k-1) ker(N^k) from longest chains to shortest.
        // Independent bottoms imply independent chains, by applying powers of N.
        let mut bottoms = OnlineBasis::rank_only(self.field.clone(), PivotDirection::Ascending);
        let mut chains = Vec::new();
        let mut columns = 0;
        for (steps, kernel) in kernels.into_iter().enumerate().rev() {
            for top in kernel {
                crate::check_cancelled()?;
                let mut chain = vec![top];
                for step in 0..steps {
                    chain.push(self.apply(&chain[step], work)?);
                }
                let bottom = sparse(&chain[steps]);
                if metered_basis(work, |meter| bottoms.insert_metered(bottom, meter))?.is_some() {
                    chain.reverse();
                    columns += chain.len();
                    chains.push(chain);
                    if columns == multiplicity {
                        return Ok(chains);
                    }
                }
            }
        }
        unreachable!("generalized kernels span the eigenspace with the certified multiplicity")
    }

    fn apply(
        &self,
        vector: &[AlgExtElem],
        work: &mut FieldWork,
    ) -> Result<Vector, SymbolicMatrixError> {
        let mut image = vec![self.field.zero(); self.dimension];
        for (row, column, value) in &self.entries {
            crate::check_cancelled()?;
            if !vector[*column].is_zero() {
                work.charge(2)?;
                image[*row] = image[*row].add(&value.mul(&vector[*column])?)?;
            }
        }
        Ok(image)
    }
}

fn sparse(vector: &[AlgExtElem]) -> BTreeMap<usize, AlgExtElem> {
    vector
        .iter()
        .enumerate()
        .filter(|(_, x)| !x.is_zero())
        .map(|(i, x)| (i, x.clone()))
        .collect()
}

fn metered_basis<T>(
    work: &mut FieldWork,
    operation: impl FnOnce(&mut FieldMeter<'_>) -> Result<T, FieldError<ExtensionError>>,
) -> Result<T, SymbolicMatrixError> {
    work.metered(operation, |error| match error {
        ExtensionError::Cancelled(reason) => reason.into(),
        error => error.into(),
    })
}

fn unit_vector(field: &AlgebraicExtension, dimension: usize, index: usize) -> Vector {
    let mut vector = vec![field.zero(); dimension];
    vector[index] = field.one();
    vector
}

#[cfg(test)]
mod tests {
    use super::super::SymbolicMatrixResource;
    use super::*;
    use num_traits::One;

    #[test]
    fn column_witnesses_keep_free_indices_and_work_limit_errors() {
        let field =
            AlgebraicExtension::new([BigRational::zero(), BigRational::one()], Expr::integer(0))
                .unwrap();
        // Column 0 is free, and column 2 repeats column 1.
        let shifted = ShiftedMatrix {
            entries: vec![(2, 1, field.one()), (2, 2, field.one())],
            dimension: 3,
            field,
        };
        let mut work = FieldWork::new(SymbolicMatrixLimits::unbounded());
        let basis = shifted.kernel(&mut work).unwrap();
        let f = &shifted.field;
        assert_eq!(
            basis,
            vec![
                vec![f.one(), f.zero(), f.zero()],
                vec![f.zero(), f.one().neg(), f.one()]
            ]
        );
        let mut limited =
            FieldWork::new(SymbolicMatrixLimits::unbounded().with_max_polynomial_operations(0));
        assert_eq!(
            shifted.kernel(&mut limited),
            Err(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::PolynomialOperations,
                limit: 0,
            })
        );
    }
}
