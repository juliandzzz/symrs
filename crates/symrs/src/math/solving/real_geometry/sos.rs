//! Exact rational Gram certificates for polynomial sums of squares.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::{Polynomial, Symbol};

use super::algebraic::distinct_variables;
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{from_terms, scale};

/// A rational Gram matrix on a named monomial basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SosCertificate {
    variables: Vec<Symbol>,
    monomials: Vec<Vec<u32>>,
    gram: Vec<Vec<BigRational>>,
}

impl SosCertificate {
    /// Constructs a candidate for `z^T Q z`. Each exponent vector is a
    /// monomial in `variables` order. Valid shape does not certify positivity.
    pub fn from_gram(
        variables: Vec<Symbol>,
        monomials: Vec<Vec<u32>>,
        mut gram: Vec<Vec<BigRational>>,
        limits: CadLimits,
    ) -> Result<Self, GeometryError> {
        for value in gram.iter_mut().flatten() {
            if value.denom().is_zero() {
                return Err(GeometryError::InvalidGramCoefficient);
            }
            *value = BigRational::new(value.numer().clone(), value.denom().clone());
        }
        let certificate = Self {
            variables,
            monomials,
            gram,
        };
        certificate.validate(&Work::new(limits))?;
        Ok(certificate)
    }

    /// Number of monomials in the certificate basis.
    pub fn basis_size(&self) -> usize {
        self.monomials.len()
    }

    /// Verifies exact reconstruction and positive semidefiniteness with default limits.
    pub fn verify(&self, polynomial: &Polynomial) -> Result<bool, GeometryError> {
        verify_sos_certificate(polynomial, self, CadLimits::default())
    }

    /// Extracts the exact positive-weight squares from a PSD Gram form.
    /// An indefinite or nonsymmetric candidate has no such factorization.
    pub fn weighted_squares(
        &self,
        limits: CadLimits,
    ) -> Result<Option<Vec<(BigRational, Polynomial)>>, GeometryError> {
        let mut work = Work::new(limits);
        self.validate(&work)?;
        if !self.is_symmetric() {
            return Ok(None);
        }
        let mut squares = Vec::new();
        let psd = ldl(&self.gram, &mut work, |k, pivot, tail, work| {
            let mut terms = vec![(&self.monomials[k], BigRational::one())];
            for (monomial, entry) in self.monomials.iter().skip(k + 1).zip(tail) {
                work.step(1)?;
                let value = entry / pivot;
                validate_rational(&value, work)?;
                terms.push((monomial, value));
            }
            squares.push((pivot.clone(), from_terms(&self.variables, terms)));
            Ok(())
        })?;
        Ok(psd.then_some(squares))
    }

    fn is_symmetric(&self) -> bool {
        self.gram.iter().enumerate().all(|(i, row)| {
            row.iter()
                .enumerate()
                .take(i)
                .all(|(j, value)| value == &self.gram[j][i])
        })
    }

    fn validate(&self, work: &Work) -> Result<(), GeometryError> {
        let size = self.basis_size();
        work.validate_variables(self.variables.len())?;
        work.validate_matrix(size)?;
        distinct_variables(self.variables.iter().cloned())?;
        if self.gram.len() != size
            || self.gram.iter().any(|row| row.len() != size)
            || self
                .monomials
                .iter()
                .any(|x| x.len() != self.variables.len())
            || self.monomials.iter().collect::<BTreeSet<_>>().len() != size
        {
            return Err(GeometryError::InvalidGramShape);
        }
        for row in &self.gram {
            for value in row {
                validate_rational(value, work)?;
            }
        }
        for powers in &self.monomials {
            for &power in powers {
                super::limits::check(
                    power as usize,
                    work.algebraic().max_degree,
                    super::limits::GeometryResource::Degree,
                )?;
            }
        }
        Ok(())
    }

    fn expand(&self, work: &mut Work) -> Result<Polynomial, GeometryError> {
        let mut terms: BTreeMap<Vec<u32>, BigRational> = BTreeMap::new();
        for (i, row) in self.gram.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                work.step(1)?;
                if value.is_zero() {
                    continue;
                }
                *terms
                    .entry(add_exponents(&self.monomials[i], &self.monomials[j])?)
                    .or_default() += value;
            }
        }
        work.validate_terms(terms.len())?;
        let polynomial = from_terms(&self.variables, terms);
        work.validate_polynomial(&polynomial)?;
        Ok(polynomial)
    }
}

/// The outcome of bounded exact SOS decomposition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SosDecomposition {
    /// A verified rational Gram certificate.
    Certified(SosCertificate),
    /// A necessary condition for any real Gram certificate failed.
    NotSos,
    /// Feasibility was not decided by the bounded rational search.
    Undetermined,
}

/// Verifies symmetry, exact polynomial reconstruction and rational LDLᵀ
/// positive semidefiniteness. No numerical eigenvalue tolerances are used.
pub fn verify_sos_certificate(
    polynomial: &Polynomial,
    certificate: &SosCertificate,
    limits: CadLimits,
) -> Result<bool, GeometryError> {
    verify(polynomial, certificate, &mut Work::new(limits))
}

/// Searches for an exact rational SOS certificate, extracting repeated
/// univariate factors before solving the residual Gram equations.
pub fn try_decompose_sos(
    polynomial: &Polynomial,
    limits: CadLimits,
) -> Result<SosDecomposition, GeometryError> {
    let mut work = Work::new(limits);
    work.validate_polynomial(polynomial)?;
    let polynomial = scale(polynomial, &BigRational::one());
    let result = search::decompose(&polynomial, limits, &mut work)?;
    if let SosDecomposition::Certified(certificate) = &result
        && !verify(&polynomial, certificate, &mut work)?
    {
        return Err(GeometryError::Invariant(
            "constructed SOS certificate did not verify",
        ));
    }
    Ok(result)
}

// On the affine monomial basis every quadratic coefficient fixes one Gram entry.
// PSD therefore decides global quadratic nonnegativity without grid search.
pub(super) fn is_nonnegative_quadratic(
    polynomial: &Polynomial,
    work: &mut Work,
) -> Result<bool, GeometryError> {
    if polynomial
        .terms()
        .any(|(powers, _)| powers.iter().map(|&d| u64::from(d)).sum::<u64>() > 2)
    {
        return Ok(false);
    }
    Ok(matches!(
        search::gram(polynomial, work)?,
        SosDecomposition::Certified(_)
    ))
}

fn verify(
    polynomial: &Polynomial,
    certificate: &SosCertificate,
    work: &mut Work,
) -> Result<bool, GeometryError> {
    work.validate_polynomial(polynomial)?;
    certificate.validate(work)?;
    if !certificate.is_symmetric() {
        return Ok(false);
    }
    if !positive_semidefinite(&certificate.gram, work)? {
        return Ok(false);
    }
    Ok(scale(polynomial, &BigRational::one()) == certificate.expand(work)?)
}

fn positive_semidefinite(
    matrix: &[Vec<BigRational>],
    work: &mut Work,
) -> Result<bool, GeometryError> {
    ldl(matrix, work, |_, _, _, _| Ok(()))
}

fn ldl(
    matrix: &[Vec<BigRational>],
    work: &mut Work,
    mut record: impl FnMut(usize, &BigRational, &[BigRational], &mut Work) -> Result<(), GeometryError>,
) -> Result<bool, GeometryError> {
    let mut matrix = matrix.to_vec();
    let size = matrix.len();
    for k in 0..size {
        work.step(size - k)?;
        let pivot = matrix[k][k].clone();
        if pivot.is_negative() {
            return Ok(false);
        }
        if pivot.is_zero() {
            if matrix[k][k + 1..].iter().any(|value| !value.is_zero()) {
                return Ok(false);
            }
            continue;
        }
        record(k, &pivot, &matrix[k][k + 1..], work)?;
        for i in k + 1..size {
            if matrix[k][i].is_zero() {
                continue;
            }
            let multiplier = &matrix[k][i] / &pivot;
            validate_rational(&multiplier, work)?;
            for j in i..size {
                work.step(1)?;
                let correction = &multiplier * &matrix[k][j];
                matrix[i][j] -= correction;
                validate_rational(&matrix[i][j], work)?;
            }
        }
    }
    Ok(true)
}

fn add_exponents(left: &[u32], right: &[u32]) -> Result<Vec<u32>, GeometryError> {
    left.iter()
        .zip(right)
        .map(|(&l, &r)| {
            l.checked_add(r)
                .ok_or(crate::PolynomialError::ExponentOverflow.into())
        })
        .collect()
}

fn validate_rational(value: &BigRational, work: &Work) -> Result<(), GeometryError> {
    work.validate_bits(value.numer().bits().max(value.denom().bits()))
}

mod search {
    use std::collections::{BTreeMap, BTreeSet};

    use num_rational::BigRational;
    use num_traits::{One, Signed, Zero};
    use symrs_algebra::square_free_factorization;

    use crate::math::solving::linear_program::{
        LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
    };
    use crate::{Polynomial, Symbol};

    use super::super::limits::{CadLimits, GeometryError, Work};
    use super::super::polynomials::{constant, dense, multiply, power};
    use super::super::sturm_habicht::count_real_roots;
    use super::{
        SosCertificate, SosDecomposition, add_exponents, positive_semidefinite, validate_rational,
    };

    pub(super) fn decompose(
        polynomial: &Polynomial,
        limits: CadLimits,
        work: &mut Work,
    ) -> Result<SosDecomposition, GeometryError> {
        if let [variable] = polynomial.variables() {
            return univariate(polynomial, variable, limits, work);
        }
        gram(polynomial, work)
    }

    fn univariate(
        polynomial: &Polynomial,
        variable: &Symbol,
        limits: CadLimits,
        work: &mut Work,
    ) -> Result<SosDecomposition, GeometryError> {
        let d = dense(polynomial, variable, work)?
            .degree()
            .expect("nonconstant input");
        work.step((d + 1).saturating_pow(3))?;
        let factors = square_free_factorization(polynomial, variable)?;
        if factors.unit.is_negative() || d % 2 == 1 {
            return Ok(SosDecomposition::NotSos);
        }
        let mut residual = constant(factors.unit);
        let mut square_root = Polynomial::one();
        for factor in factors.factors {
            if factor.multiplicity % 2 == 1 {
                if count_real_roots(&factor.factor, variable, limits)? > 0 {
                    return Ok(SosDecomposition::NotSos);
                }
                residual = multiply(&residual, &factor.factor, work)?;
            }
            if factor.multiplicity >= 2 {
                let repeated = power(&factor.factor, factor.multiplicity / 2, work)?;
                square_root = multiply(&square_root, &repeated, work)?;
            }
        }
        match gram(&residual, work)? {
            SosDecomposition::Certified(certificate) if square_root != Polynomial::one() => {
                Ok(SosDecomposition::Certified(lift(
                    &certificate,
                    &square_root,
                    variable,
                    d / 2,
                    work,
                )?))
            }
            result => Ok(result),
        }
    }

    fn lift(
        certificate: &SosCertificate,
        factor: &Polynomial,
        variable: &Symbol,
        degree: usize,
        work: &mut Work,
    ) -> Result<SosCertificate, GeometryError> {
        work.validate_matrix(degree + 1)?;
        let mut result = vec![vec![BigRational::zero(); degree + 1]; degree + 1];
        let factor = dense(factor, variable, work)?;
        let expansion: Vec<Vec<_>> = certificate
            .monomials
            .iter()
            .map(|powers| {
                let exponent = powers.first().copied().unwrap_or(0) as usize;
                (0..=degree)
                    .map(|d| {
                        d.checked_sub(exponent)
                            .map_or_else(BigRational::zero, |d| factor.coefficient(d))
                    })
                    .collect()
            })
            .collect();
        for (i, row) in certificate.gram.iter().enumerate() {
            for (j, value) in row.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                for (k, output) in result.iter_mut().enumerate() {
                    for (l, output) in output.iter_mut().enumerate() {
                        work.step(1)?;
                        *output += &expansion[i][k] * value * &expansion[j][l];
                        validate_rational(output, work)?;
                    }
                }
            }
        }
        Ok(SosCertificate {
            variables: vec![variable.clone()],
            monomials: (0..=degree).map(|d| vec![d as u32]).collect(),
            gram: result,
        })
    }

    pub(super) fn gram(
        polynomial: &Polynomial,
        work: &mut Work,
    ) -> Result<SosDecomposition, GeometryError> {
        let vars = polynomial.variables();
        work.validate_variables(vars.len())?;
        let target: BTreeMap<_, _> = polynomial
            .terms()
            .map(|(powers, coefficient)| (powers.to_vec(), coefficient.clone()))
            .collect();
        let degree_of = |powers: &[u32]| powers.iter().map(|&d| u64::from(d)).sum::<u64>();
        let maximum = target
            .keys()
            .map(|powers| degree_of(powers))
            .max()
            .unwrap_or(0);
        if maximum % 2 == 1 {
            return Ok(SosDecomposition::NotSos);
        }
        let half = usize::try_from(maximum / 2).map_err(|_| GeometryError::InvalidGramShape)?;
        let homogeneous = target.keys().all(|powers| degree_of(powers) == maximum);
        let mut monomials = Vec::new();
        generate_basis(
            vars.len(),
            half,
            homogeneous,
            &mut Vec::new(),
            &mut monomials,
            work,
        )?;
        let Some(groups) = prune(&mut monomials, &target, work)? else {
            return Ok(SosDecomposition::NotSos);
        };
        let n = monomials.len();
        let mut matrix = vec![vec![BigRational::zero(); n]; n];
        let mut directions = Vec::new();
        let mut scale = BigRational::one();
        for (powers, entries) in &groups {
            let value = target.get(powers).cloned().unwrap_or_default();
            scale = scale.max(value.abs());
            let preferred = if value.is_negative() {
                entries.iter().find(|(i, j)| i != j)
            } else {
                entries.iter().find(|(i, j)| i == j)
            };
            let pivot = preferred.copied().unwrap_or(entries[0]);
            write_entry(&mut matrix, pivot, value);
            directions.extend(
                entries
                    .iter()
                    .copied()
                    .filter(|pair| *pair != pivot)
                    .map(|pair| (pivot, pair)),
            );
        }
        let (candidates, height) = work.sos_search();
        let has_direction = !directions.is_empty();
        let found = if positive_semidefinite(&matrix, work)? {
            true
        } else if has_direction
            && let Some(diagonal) = binomial_gram(n, &groups, &target, candidates, work)?
        {
            matrix = diagonal;
            true
        } else if has_direction {
            Grid {
                directions: &directions,
                scale,
                remaining: candidates,
                height,
            }
            .search(&mut matrix, work)?
        } else {
            false
        };
        Ok(if found {
            SosDecomposition::Certified(SosCertificate {
                variables: vars.to_vec(),
                monomials,
                gram: matrix,
            })
        } else if has_direction {
            SosDecomposition::Undetermined
        } else {
            SosDecomposition::NotSos
        })
    }

    // Nonnegative weights on the generators m_i² and (m_i ± m_j)²
    // parametrize diagonally dominant Gram matrices. This subcone gives an
    // exact linear feasibility search before the general rational-grid search.
    fn binomial_gram(
        size: usize,
        groups: &Groups,
        target: &BTreeMap<Vec<u32>, BigRational>,
        candidates: usize,
        work: &mut Work,
    ) -> Result<Option<Vec<Vec<BigRational>>>, GeometryError> {
        let limits = LinearProgramLimits {
            max_variables: 128,
            max_pivots: candidates.min(128),
            max_coefficient_bits: work.algebraic().max_coefficient_bits,
            ..LinearProgramLimits::default()
        };
        let columns = size.saturating_mul(size);
        if candidates == 0
            || columns > limits.max_variables
            || groups.len() > limits.max_constraints
        {
            return Ok(None);
        }
        work.step(columns * groups.len())?;
        let mut row_of = vec![vec![0; size]; size];
        for (row, entries) in groups.values().enumerate() {
            for &(i, j) in entries {
                row_of[i][j] = row;
            }
        }
        let mut matrix = vec![vec![BigRational::zero(); columns]; groups.len()];
        for i in 0..size {
            matrix[row_of[i][i]][i] = BigRational::one();
        }
        let mut column = size;
        for i in 0..size {
            for j in i + 1..size {
                for sign in [2, -2] {
                    matrix[row_of[i][i]][column] += BigRational::one();
                    matrix[row_of[j][j]][column] += BigRational::one();
                    matrix[row_of[i][j]][column] += BigRational::from_integer(sign.into());
                    column += 1;
                }
            }
        }
        let rhs = groups
            .keys()
            .map(|powers| target.get(powers).cloned().unwrap_or_default())
            .collect();
        let lp = StandardFormLinearProgram::new(matrix, rhs, vec![BigRational::zero(); columns])?;
        let weights = match lp.solve_with_limits(limits) {
            Ok(LinearProgramOutcome::Optimal(solution)) => solution.primal,
            Ok(LinearProgramOutcome::Infeasible(_))
            | Err(LinearProgramError::ResourceLimit { .. }) => return Ok(None),
            Ok(LinearProgramOutcome::Unbounded(_)) => {
                return Err(GeometryError::Invariant("unbounded zero SOS objective"));
            }
            Err(error) => return Err(error.into()),
        };
        let mut gram = vec![vec![BigRational::zero(); size]; size];
        for (i, weight) in weights[..size].iter().enumerate() {
            gram[i][i] = weight.clone();
        }
        let (weights, tail) = weights[size..].as_chunks::<2>();
        assert!(tail.is_empty(), "two weights per monomial pair");
        let mut weights = weights.iter();
        for i in 0..size {
            for j in i + 1..size {
                let pair = weights.next().expect("two weights per monomial pair");
                let diagonal = &pair[0] + &pair[1];
                gram[i][i] += &diagonal;
                gram[j][j] += diagonal;
                let off_diagonal = &pair[0] - &pair[1];
                gram[i][j] = off_diagonal.clone();
                gram[j][i] = off_diagonal;
            }
        }
        Ok(Some(gram))
    }

    fn generate_basis(
        variables: usize,
        degree: usize,
        homogeneous: bool,
        path: &mut Vec<u32>,
        result: &mut Vec<Vec<u32>>,
        work: &mut Work,
    ) -> Result<(), GeometryError> {
        if path.len() == variables {
            if !homogeneous || degree == 0 {
                work.validate_matrix(result.len() + 1)?;
                result.push(path.clone());
            }
            return Ok(());
        }
        let first = if homogeneous && path.len() + 1 == variables {
            degree
        } else {
            0
        };
        for exponent in first..=degree {
            work.step(1)?;
            path.push(
                u32::try_from(exponent).map_err(|_| crate::PolynomialError::ExponentOverflow)?,
            );
            generate_basis(
                variables,
                degree - exponent,
                homogeneous,
                path,
                result,
                work,
            )?;
            path.pop();
        }
        Ok(())
    }

    type Entry = (usize, usize);
    type Groups = BTreeMap<Vec<u32>, Vec<Entry>>;

    fn prune(
        basis: &mut Vec<Vec<u32>>,
        target: &BTreeMap<Vec<u32>, BigRational>,
        work: &mut Work,
    ) -> Result<Option<Groups>, GeometryError> {
        loop {
            // In a PSD matrix, a forced zero diagonal makes its entire row zero.
            let mut groups: Groups = BTreeMap::new();
            for (i, a) in basis.iter().enumerate() {
                for (j, b) in basis.iter().enumerate().skip(i) {
                    work.step(1)?;
                    groups.entry(add_exponents(a, b)?).or_default().push((i, j));
                }
            }
            if target.keys().any(|powers| !groups.contains_key(powers)) {
                return Ok(None);
            }
            let mut remove = vec![false; basis.len()];
            for (powers, entries) in &groups {
                if let [(i, j)] = entries.as_slice()
                    && i == j
                {
                    match target.get(powers) {
                        None => remove[*i] = true,
                        Some(c) if c.is_negative() => return Ok(None),
                        Some(_) => {}
                    }
                }
            }
            if !remove.contains(&true) {
                return Ok(Some(groups));
            }
            let mut keep = remove.into_iter().map(|value| !value);
            basis.retain(|_| keep.next().expect("one decision per basis monomial"));
        }
    }

    fn write_entry(matrix: &mut [Vec<BigRational>], (i, j): Entry, contribution: BigRational) {
        if i == j {
            matrix[i][i] = contribution;
        } else {
            let value = contribution / BigRational::from_integer(2.into());
            matrix[i][j] = value.clone();
            matrix[j][i] = value;
        }
    }

    fn read_entry(matrix: &[Vec<BigRational>], (i, j): Entry) -> BigRational {
        if i == j {
            matrix[i][i].clone()
        } else {
            &matrix[i][j] + &matrix[i][j]
        }
    }

    struct Grid<'a> {
        directions: &'a [(Entry, Entry)],
        scale: BigRational,
        remaining: usize,
        height: u32,
    }

    impl Grid<'_> {
        fn search(
            &mut self,
            matrix: &mut [Vec<BigRational>],
            work: &mut Work,
        ) -> Result<bool, GeometryError> {
            let mut choices = Vec::new();
            let mut seen = BTreeSet::new();
            for height in 1..=self.height {
                if self.remaining == 0 {
                    break;
                }
                let start = choices.len();
                for (numerator, denominator) in (1..=height)
                    .map(|d| (height, d))
                    .chain((1..height).map(|n| (n, height)))
                {
                    work.step(1)?;
                    let value =
                        &self.scale * BigRational::new(numerator.into(), denominator.into());
                    if seen.insert(value.clone()) {
                        choices.extend([value.clone(), -value]);
                    }
                }
                let quota = self.remaining.div_ceil((self.height - height + 1) as usize);
                let reserve = self.remaining - quota;
                self.remaining = quota;
                if self.search_height(matrix, &choices, start, work)? {
                    return Ok(true);
                }
                self.remaining += reserve;
            }
            Ok(false)
        }

        fn search_height(
            &mut self,
            matrix: &mut [Vec<BigRational>],
            choices: &[BigRational],
            start: usize,
            work: &mut Work,
        ) -> Result<bool, GeometryError> {
            // Cheap one-coordinate moves precede enumeration of combined shifts.
            for &direction in self.directions {
                for delta in &choices[start..] {
                    if self.remaining == 0 {
                        return Ok(false);
                    }
                    let saved = Self::adjust(matrix, direction, delta);
                    if self.accept(matrix, work)? {
                        return Ok(true);
                    }
                    Self::restore(matrix, direction, saved);
                }
            }
            self.neighborhood(matrix, 0, choices, work)
        }

        fn neighborhood(
            &mut self,
            matrix: &mut [Vec<BigRational>],
            i: usize,
            deltas: &[BigRational],
            work: &mut Work,
        ) -> Result<bool, GeometryError> {
            if self.remaining == 0 {
                return Ok(false);
            }
            let Some(&direction) = self.directions.get(i) else {
                return self.accept(matrix, work);
            };
            if self.neighborhood(matrix, i + 1, deltas, work)? {
                return Ok(true);
            }
            for delta in deltas {
                let saved = Self::adjust(matrix, direction, delta);
                if self.neighborhood(matrix, i + 1, deltas, work)? {
                    return Ok(true);
                }
                Self::restore(matrix, direction, saved);
            }
            Ok(false)
        }

        fn accept(
            &mut self,
            matrix: &[Vec<BigRational>],
            work: &mut Work,
        ) -> Result<bool, GeometryError> {
            if self.remaining == 0 {
                return Ok(false);
            }
            self.remaining -= 1;
            positive_semidefinite(matrix, work)
        }

        fn adjust(
            matrix: &mut [Vec<BigRational>],
            (pivot, entry): (Entry, Entry),
            delta: &BigRational,
        ) -> (BigRational, BigRational) {
            let a = read_entry(matrix, pivot);
            let b = read_entry(matrix, entry);
            write_entry(matrix, pivot, &a - delta);
            write_entry(matrix, entry, &b + delta);
            (a, b)
        }

        fn restore(
            matrix: &mut [Vec<BigRational>],
            (pivot, entry): (Entry, Entry),
            (a, b): (BigRational, BigRational),
        ) {
            write_entry(matrix, pivot, a);
            write_entry(matrix, entry, b);
        }
    }
}
