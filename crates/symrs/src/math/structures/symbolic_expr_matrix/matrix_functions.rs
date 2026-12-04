use std::collections::{BTreeMap, BTreeSet};

use super::algebraic_jordan::rational_jordan_entries;
use super::elimination::PivotDomain;
use super::field::FieldWork;
use super::polynomial::conditions_contain_symbol;
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, extend_conditions,
    is_algebraic_zero,
};
use crate::{DomainCondition, Expr, RationalFunctionError, Symbol};

impl SymbolicExprMatrix {
    /// Returns `(P, J)` with `A P = P J` and nonsingular `P` over the retained domain.
    ///
    /// Each Jordan block has ones on its superdiagonal. Rational matrices may
    /// have algebraic eigenvalues, rendered as exact radicals or indexed roots.
    /// Other nondiagonal inputs need a spectrum in the rational-function field.
    pub fn jordan_form(&self) -> Result<(Self, Self), SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        if self.is_diagonal() {
            let mut identity = Self::identity_with_limits(self.rows, limits)?;
            identity.domain_conditions = self.domain_conditions.clone();
            return Ok((identity, self.clone()));
        }
        if let Some(entries) = self
            .iter_stored()
            .map(|(row, col, entry)| Some((row, col, entry.as_rational()?)))
            .collect::<Option<Vec<_>>>()
        {
            let (basis, jordan) = rational_jordan_entries(self.rows, &entries, limits)?;
            let to_matrix = |entries: Vec<_>| {
                Self::from_decomposition_entries(
                    self.rows,
                    self.columns,
                    entries,
                    &self.domain_conditions,
                    limits,
                )
            };
            return Ok((to_matrix(basis)?, to_matrix(jordan)?));
        }
        let spectrum = self.split_field_spectrum(limits)?;
        let mut columns = Vec::new();
        let mut jordan_entries = Vec::new();
        for (root, multiplicity) in spectrum {
            let shifted = self.shift_by(&root, limits)?;
            for chain in shifted.jordan_chains(multiplicity, limits)? {
                let start = columns.len();
                for index in start..start + chain.len() {
                    jordan_entries.push((index, index, root.clone()));
                    if index != start {
                        jordan_entries.push((index - 1, index, Expr::integer(1)));
                    }
                }
                columns.extend(chain);
            }
        }
        let mut basis = Self::from_columns(self.rows, &columns, limits)?;
        let reduction = basis.reduce(None, PivotDomain::Determinant, limits)?;
        debug_assert_eq!(reduction.pivots.len(), self.rows);
        basis.domain_conditions = reduction.conditions.into_iter().collect();
        let jordan = Self::from_decomposition_entries(
            self.rows,
            self.columns,
            jordan_entries,
            &basis.domain_conditions,
            limits,
        )?;
        Ok((basis, jordan))
    }

    /// Returns `exp(t A)` with symbolic `t`, or `exp(A)` if `param` is `None`.
    /// The time symbol must not already occur in the matrix or its domain conditions.
    ///
    /// For nondiagonal matrices, the spectrum must be available from exact
    /// eigenvalue extraction; repeated roots are treated by confluent interpolation.
    /// Divided differences retain nonzero guards if eigenvalues can coincide
    /// at a parameter specialization.
    pub fn matrix_exp(&self, param: Option<&Symbol>) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        if let Some(time) = param
            && (conditions_contain_symbol(&self.domain_conditions, time)
                || self
                    .iter_stored()
                    .any(|(_, _, entry)| entry.contains_symbol(time)))
        {
            return Err(SymbolicMatrixError::ExponentialParameterConflict(
                time.name().to_owned(),
            ));
        }
        let time = param.map_or_else(|| Expr::integer(1), |time| Expr::symbol(time.name()));
        if self.is_diagonal() {
            let entries = (0..self.rows).map(|row| {
                let value = self.entries[row]
                    .get(&row)
                    .map_or_else(|| Expr::integer(1), |entry| exponential_at(entry, &time));
                (row, row, value)
            });
            return Self::from_decomposition_entries(
                self.rows,
                self.columns,
                entries,
                &self.domain_conditions,
                limits,
            );
        }
        let roots: Vec<_> = self
            .eigenvalues_with_limits(&self.spectral_variable(), limits)?
            .into_iter()
            .flat_map(|(root, count)| std::iter::repeat_n(root, count))
            .collect();
        let coefficients = confluent_exp_coefficients(&roots, &time)?;
        let mut product = Self::identity_with_limits(self.rows, limits)?;
        let mut result = Self::zeros_with_limits(self.rows, self.columns, limits)?;
        result.domain_conditions = self.domain_conditions.clone();
        for (index, coefficient) in coefficients.into_iter().enumerate() {
            let entries = product.iter_stored().map(|(row, col, value)| {
                (row, col, Expr::mul([value.clone(), coefficient.clone()]))
            });
            let term = Self::from_decomposition_entries(
                self.rows,
                self.columns,
                entries,
                product
                    .domain_conditions
                    .iter()
                    .chain(coefficient.domain_conditions()),
                limits,
            )?;
            result = result.add_with_limits(&term, limits)?;
            if index + 1 < roots.len() {
                product =
                    product.mul_with_limits(&self.shift_by(&roots[index], limits)?, limits)?;
            }
        }
        Ok(result)
    }

    fn is_diagonal(&self) -> bool {
        self.iter_stored().all(|(row, column, _)| row == column)
    }

    fn spectral_variable(&self) -> Symbol {
        let symbols: BTreeSet<_> = self
            .iter_stored()
            .flat_map(|(_, _, entry)| entry.free_symbols_iter().cloned())
            .collect();
        // The temporary variable must be fresh in both values and stored guards.
        (0..)
            .map(|index| Symbol::new(format!("__matrix_lambda_{index}")))
            .find(|symbol| {
                !symbols.contains(symbol)
                    && !conditions_contain_symbol(&self.domain_conditions, symbol)
            })
            .expect("a finite matrix has finitely many symbols")
    }

    fn split_field_spectrum(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
        let mut work = FieldWork::new(limits);
        let mut spectrum = BTreeMap::<Expr, (usize, BTreeSet<DomainCondition>)>::new();
        for (root, multiplicity) in
            self.eigenvalues_with_limits(&self.spectral_variable(), limits)?
        {
            let canonical = match work.parse(&root) {
                Ok(value) => value.to_expr()?,
                Err(SymbolicMatrixError::RationalFunction(
                    RationalFunctionError::UnsupportedExpression(_),
                )) => {
                    return Err(SymbolicMatrixError::JordanEigenvaluesOutsideField);
                }
                Err(error) => return Err(error),
            };
            let (count, conditions) = spectrum.entry(canonical).or_default();
            *count += multiplicity;
            extend_conditions(conditions, root.domain_conditions(), limits)?;
        }
        Ok(spectrum
            .into_iter()
            .map(|(root, (count, conditions))| (root.with_conditions(conditions), count))
            .collect())
    }

    fn shift_by(
        &self,
        root: &Expr,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let diagonal = (0..self.rows).map(|index| (index, index, neg(root)));
        let shift = Self::from_decomposition_entries(
            self.rows,
            self.columns,
            diagonal,
            root.domain_conditions(),
            limits,
        )?;
        self.add_with_limits(&shift, limits)
    }

    fn jordan_chains(
        &self,
        multiplicity: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Vec<SymbolicExprMatrix>>, SymbolicMatrixError> {
        let mut kernels = Vec::new();
        let mut power = self.clone();
        for length in 1..=multiplicity {
            let kernel = power.nullspace_with_limits(limits)?;
            let complete = kernel.len() == multiplicity;
            kernels.push(kernel);
            if complete || length == multiplicity {
                break;
            }
            power = power.mul_with_limits(self, limits)?;
        }
        let mut eigenvectors = Vec::new();
        let mut chains = Vec::new();
        let mut vectors = 0;
        // For length k, extend the already selected bottoms with independent
        // vectors in N^(k-1) ker(N^k); each new bottom contributes an entire chain.
        for (index, kernel) in kernels.into_iter().enumerate().rev() {
            for top in kernel {
                let mut chain = vec![top];
                for step in 0..index {
                    chain.push(self.mul_with_limits(&chain[step], limits)?);
                }
                eigenvectors.push(chain[index].clone());
                let candidates = Self::from_columns(self.rows, &eigenvectors, limits)?;
                let reduction = candidates.reduce(None, PivotDomain::Generic, limits)?;
                if reduction.pivots.len() < eigenvectors.len() {
                    eigenvectors.pop();
                    continue;
                }
                chain.reverse();
                chain[0].domain_conditions = reduction.conditions.into_iter().collect();
                vectors += chain.len();
                chains.push(chain);
                if vectors == multiplicity {
                    return Ok(chains);
                }
            }
        }
        unreachable!(
            "generalized kernels span the eigenspace with the given algebraic multiplicity"
        )
    }

    fn from_columns(
        rows: usize,
        columns: &[Self],
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let entries = columns.iter().enumerate().flat_map(|(column, vector)| {
            vector
                .iter_stored()
                .map(move |(row, _, value)| (row, column, value.clone()))
        });
        Self::from_decomposition_entries(
            rows,
            columns.len(),
            entries,
            columns.iter().flat_map(Self::domain_conditions),
            limits,
        )
    }
}

fn confluent_exp_coefficients(
    roots: &[Expr],
    time: &Expr,
) -> Result<Vec<Expr>, SymbolicMatrixError> {
    let values: Vec<_> = roots
        .iter()
        .map(|root| exponential_at(root, time))
        .collect();
    let mut differences = values.clone();
    let mut coefficients = Vec::with_capacity(roots.len());
    let mut derivative_scale = Expr::integer(1);
    for order in 0..roots.len() {
        coefficients.push(differences[0].clone());
        let next = order + 1;
        derivative_scale = Expr::mul([
            derivative_scale,
            time.clone(),
            Expr::from_normalized_rational(num_rational::BigRational::new(1.into(), next.into())),
        ]);
        for start in 0..roots.len() - next {
            let (left, right) = (&roots[start], &roots[start + next]);
            differences[start] = if left == right {
                Expr::mul([values[start].clone(), derivative_scale.clone()])
            } else {
                let numerator =
                    Expr::add([differences[start + 1].clone(), neg(&differences[start])]);
                let denominator = Expr::add([right.clone(), neg(left)]);
                let inverse = Expr::pow(denominator, -1).map_err(RationalFunctionError::from)?;
                Expr::mul([numerator, inverse])
            };
        }
    }
    Ok(coefficients)
}

fn exponential_at(root: &Expr, time: &Expr) -> Expr {
    if is_algebraic_zero(root) {
        Expr::integer(1).with_conditions(root.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [Expr::mul([time.clone(), root.clone()])])
    }
}

fn neg(expression: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression.clone()])
}
