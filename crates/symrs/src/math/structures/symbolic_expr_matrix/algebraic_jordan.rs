use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError,
};

use super::field::FieldWork;
use super::{SymbolicMatrixError, SymbolicMatrixLimits};
use crate::math::reasoning::radical_roots::radical_roots;
use crate::{
    Expr, FactorizationLimits, FactorizationOutcome, FactorizationResource, Symbol,
    factor_univariate_polynomial_with_limits,
};

type RationalEntry<'a> = (usize, usize, &'a BigRational);
type Triplets = Vec<(usize, usize, Expr)>;

pub(super) fn rational_jordan_entries(
    dimension: usize,
    entries: &[RationalEntry<'_>],
    limits: SymbolicMatrixLimits,
) -> Result<(Triplets, Triplets), SymbolicMatrixError> {
    let mut work = FieldWork::new(limits);
    let variable = Symbol::new("t");
    let factor_limits = FactorizationLimits::default();
    if dimension > factor_limits.max_degree {
        return Err(SymbolicMatrixError::JordanFactorizationLimit {
            resource: FactorizationResource::Degree,
            limit: factor_limits.max_degree as u64,
        });
    }
    let characteristic =
        rational_characteristic(dimension, entries, &mut work)?.to_polynomial(&variable);
    let factor_limits = FactorizationLimits {
        max_recombination_subsets: factor_limits
            .max_recombination_subsets
            .min(work.remaining()),
        ..factor_limits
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
    let mut basis = Vec::new();
    let mut blocks = Vec::new();
    let mut column = 0;
    for factor in factors.factors() {
        let polynomial = UniPolynomial::from_polynomial(factor.polynomial(), &variable, dimension)
            .expect("a characteristic factor is univariate and bounded by the matrix order");
        let degree = polynomial
            .degree()
            .expect("an irreducible factor is nonconstant");
        let coefficients = (0..=degree)
            .map(|power| polynomial.coefficient(power))
            .collect::<Vec<_>>();
        let roots = conjugates(&coefficients)?;
        let field = AlgebraicExtension::new(coefficients, roots[0].clone())?;
        let shifted = ShiftedMatrix::new(dimension, entries, field, &mut work)?;
        let chains = shifted.jordan_chains(factor.multiplicity() as usize, &mut work)?;
        // Each embedding preserves the chain identities and independence.
        // Generalized eigenspaces for the distinct roots form a direct sum.
        for root in &roots {
            for chain in &chains {
                for (offset, vector) in chain.iter().enumerate() {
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

fn rational_characteristic(
    order: usize,
    entries: &[RationalEntry<'_>],
    work: &mut FieldWork,
) -> Result<UniPolynomial, SymbolicMatrixError> {
    let mut previous = vec![vec![BigRational::zero(); order]; order];
    for (index, row) in previous.iter_mut().enumerate() {
        row[index] = BigRational::one();
    }
    let mut coefficients = vec![BigRational::one(); order + 1];
    // Faddeev–LeVerrier: B_0 = I, c_k = -tr(A B_{k-1})/k, B_k = A B_{k-1} + c_k I.
    for k in 1..=order {
        work.charge(2 * order * (entries.len() + 1) + 1)?;
        let mut next = vec![vec![BigRational::zero(); order]; order];
        for &(row, column, value) in entries {
            for (target, source) in next[row].iter_mut().zip(&previous[column]) {
                if !source.is_zero() {
                    *target += value * source;
                }
            }
        }
        let trace: BigRational = next.iter().enumerate().map(|(i, row)| &row[i]).sum();
        let coefficient = -trace / BigRational::from_integer(k.into());
        for (index, row) in next.iter_mut().enumerate() {
            row[index] += &coefficient;
        }
        previous = next;
        coefficients[order - k] = coefficient;
    }
    Ok(UniPolynomial::from_coefficients(coefficients))
}

fn conjugates(coefficients: &[BigRational]) -> Result<Vec<Expr>, ExtensionError> {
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
        match AlgebraicRoot::new(coefficients.iter().cloned(), index) {
            Ok(root) => roots.push(root.to_expr()),
            Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
            Err(error) => return Err(error),
        }
    }
    for index in 0..degree - roots.len() {
        roots.push(ComplexAlgebraicRoot::new(coefficients.iter().cloned(), index)?.to_expr());
    }
    Ok(roots)
}

fn embed(entry: &AlgExtElem, root: &Expr) -> Expr {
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
                *column = self.apply(column, work)?;
            }
            let mut rows = EchelonBasis::new(self.dimension);
            for row in 0..self.dimension {
                rows.insert(
                    powers.iter().map(|column| column[row].clone()).collect(),
                    work,
                )?;
            }
            let kernel = rows.nullspace(&self.field, work)?;
            let complete = kernel.len() == multiplicity;
            kernels.push(kernel);
            if complete {
                break;
            }
        }

        // Extend the nested spaces N^(k-1) ker(N^k) from longest chains to shortest.
        // Independent bottoms imply independent chains, by applying powers of N.
        let mut bottoms = EchelonBasis::new(self.dimension);
        let mut chains = Vec::new();
        let mut columns = 0;
        for (steps, kernel) in kernels.into_iter().enumerate().rev() {
            for top in kernel {
                let mut chain = vec![top];
                for step in 0..steps {
                    chain.push(self.apply(&chain[step], work)?);
                }
                if bottoms.insert(chain[steps].clone(), work)? {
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
            if !vector[*column].is_zero() {
                work.charge(2)?;
                image[*row] = image[*row].add(&value.mul(&vector[*column])?)?;
            }
        }
        Ok(image)
    }
}

struct EchelonBasis {
    rows: Vec<Option<Vector>>,
}

impl EchelonBasis {
    fn new(dimension: usize) -> Self {
        Self {
            rows: vec![None; dimension],
        }
    }

    fn insert(
        &mut self,
        mut vector: Vector,
        work: &mut FieldWork,
    ) -> Result<bool, SymbolicMatrixError> {
        for (column, pivot) in self.rows.iter_mut().enumerate() {
            let factor = vector[column].clone();
            if factor.is_zero() {
                continue;
            }
            let tail = &mut vector[column + 1..];
            if let Some(row) = pivot {
                for (value, coefficient) in tail.iter_mut().zip(&row[column + 1..]) {
                    if !coefficient.is_zero() {
                        work.charge(2)?;
                        *value = value.sub(&factor.mul(coefficient)?)?;
                    }
                }
                vector[column] = factor.field().zero();
            } else {
                work.charge(1 + tail.len())?;
                let reciprocal = factor.inverse()?;
                for value in tail {
                    *value = value.mul(&reciprocal)?;
                }
                vector[column] = factor.field().one();
                *pivot = Some(vector);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn nullspace(
        &self,
        field: &AlgebraicExtension,
        work: &mut FieldWork,
    ) -> Result<Vec<Vector>, SymbolicMatrixError> {
        let mut basis = Vec::new();
        for (free, row) in self.rows.iter().enumerate() {
            if row.is_some() {
                continue;
            }
            let mut vector = unit_vector(field, self.rows.len(), free);
            for (column, row) in self.rows[..free].iter().enumerate().rev() {
                if let Some(row) = row {
                    let mut sum = field.zero();
                    for (coefficient, value) in row[column + 1..=free]
                        .iter()
                        .zip(&vector[column + 1..=free])
                    {
                        if !coefficient.is_zero() && !value.is_zero() {
                            work.charge(2)?;
                            sum = sum.add(&coefficient.mul(value)?)?;
                        }
                    }
                    vector[column] = sum.neg();
                }
            }
            basis.push(vector);
        }
        Ok(basis)
    }
}

fn unit_vector(field: &AlgebraicExtension, dimension: usize, index: usize) -> Vector {
    let mut vector = vec![field.zero(); dimension];
    vector[index] = field.one();
    vector
}
