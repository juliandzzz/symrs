//! Exact rational Gram certificates for polynomial sums of squares.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::linear::{
    CheckedRational,
    exact_field::FieldError,
    exact_ldl::{self, LdlMode},
    normal_forms::DenseMatrix,
};

use crate::{Polynomial, Symbol};

use super::algebraic::distinct_variables;
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{add, constant, from_terms, multiply, scale};

/// An exact SOS witness on a monomial basis. The default form is a Gram
/// candidate; [`FactoredSos`] carries only positive-weight squares.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SosCertificate<Form = Gram> {
    basis_size: usize,
    form: Form,
}

impl<Form> SosCertificate<Form> {
    /// Number of basis monomials before factorization or splitting into blocks.
    pub const fn basis_size(&self) -> usize {
        self.basis_size
    }
}

/// One term `weight * polynomial²` of a rational SOS identity.
pub type WeightedSquare = (BigRational, Polynomial);

/// A positive-weight decomposition, including singular and empty Gram forms.
pub type FactoredSos = SosCertificate<Vec<WeightedSquare>>;

/// A rational Gram matrix on a named monomial basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gram {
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
            crate::check_cancelled()?;
            if value.denom().is_zero() {
                return Err(GeometryError::InvalidGramCoefficient);
            }
            *value = BigRational::new(value.numer().clone(), value.denom().clone());
        }
        let certificate = Self::gram(variables, monomials, gram);
        certificate.form.validate(&Work::new(limits))?;
        Ok(certificate)
    }

    fn gram(variables: Vec<Symbol>, monomials: Vec<Vec<u32>>, gram: Vec<Vec<BigRational>>) -> Self {
        Self {
            basis_size: monomials.len(),
            form: Gram {
                variables,
                monomials,
                gram,
            },
        }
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
    ) -> Result<Option<Vec<WeightedSquare>>, GeometryError> {
        Ok(self.factor(limits)?.map(FactoredSos::into_weighted_squares))
    }

    /// Returns a factored certificate if and only if the Gram candidate is PSD.
    pub fn factor(&self, limits: CadLimits) -> Result<Option<FactoredSos>, GeometryError> {
        let mut work = Work::new(limits);
        self.form.validate(&work)?;
        let gram = dense_gram(&self.form.gram, &mut work)?;
        let Some(factors) =
            exact_ldl::factor_ldl(&gram_field(&mut work), &gram, LdlMode::PositiveSemidefinite)
                .map_err(gram_error)?
        else {
            return Ok(None);
        };
        let mut squares = Vec::new();
        for (k, pivot) in factors.diagonal.into_iter().enumerate() {
            if pivot.is_zero() {
                continue;
            }
            work.step(self.basis_size() - k)?;
            let terms = self
                .form
                .monomials
                .iter()
                .enumerate()
                .skip(k)
                .map(|(i, monomial)| (monomial, factors.lower[(i, k)].clone()));
            squares.push((pivot, from_terms(&self.form.variables, terms)));
        }
        Ok(Some(SosCertificate {
            basis_size: self.basis_size,
            form: squares,
        }))
    }
}

impl SosCertificate<Vec<WeightedSquare>> {
    /// Constructs a factored witness. The basis size records the search space,
    /// not the rank; [`Self::verify`] checks the identity against a target.
    pub fn from_weighted_squares(
        basis_size: usize,
        squares: Vec<WeightedSquare>,
    ) -> Result<Self, GeometryError> {
        crate::check_cancelled()?;
        for (weight, base) in &squares {
            crate::check_cancelled()?;
            if !weight.denom().is_positive() || !weight.is_positive() {
                return Err(GeometryError::Invariant("SOS weights must be positive"));
            }
            if base.terms().any(|(_, c)| !c.denom().is_positive()) {
                return Err(GeometryError::InvalidGramCoefficient);
            }
        }
        Ok(Self {
            basis_size,
            form: squares,
        })
    }

    /// Borrows the positive-weight squares without repeating the factorization.
    pub fn weighted_squares(&self) -> &[WeightedSquare] {
        &self.form
    }

    /// Moves the factors out of a block for sparse certificate assembly.
    pub fn into_weighted_squares(self) -> Vec<WeightedSquare> {
        self.form
    }

    /// Checks the weighted-square identity exactly.
    pub fn verify(&self, polynomial: &Polynomial) -> Result<bool, GeometryError> {
        let mut work = Work::new(CadLimits::unbounded());
        crate::check_cancelled()?;
        if polynomial.terms().any(|(_, c)| !c.denom().is_positive()) {
            return Err(GeometryError::InvalidGramCoefficient);
        }
        let mut sum = Polynomial::zero();
        for (weight, base) in &self.form {
            let square = multiply(base, base, &mut work)?;
            let term = multiply(&square, &constant(weight.clone()), &mut work)?;
            sum = add(&sum, &term, &mut work)?;
        }
        Ok((&sum - polynomial).is_zero())
    }
}

impl Gram {
    fn validate(&self, work: &Work) -> Result<(), GeometryError> {
        let size = self.monomials.len();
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
pub fn decompose_sos(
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

/// Exact polynomial identity `p = weight * base² + remainder`.
/// The weight and remainder are not assumed to be nonnegative.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuadraticCompletion {
    pub weight: Polynomial,
    pub base: Polynomial,
    pub remainder: Polynomial,
}

impl QuadraticCompletion {
    /// Complete a quadratic over the polynomial coefficient ring without introducing poles.
    /// Returns `None` when the required division would not be exact.
    pub fn extract(
        polynomial: &Polynomial,
        variable: &Symbol,
        limits: CadLimits,
    ) -> Result<Option<Self>, GeometryError> {
        let mut work = Work::new(limits);
        work.validate_variables(polynomial.variables().len())?;
        work.validate_polynomial(polynomial)?;
        Self::extract_with_work(polynomial, variable, &mut work)
    }

    pub(super) fn extract_with_work(
        polynomial: &Polynomial,
        variable: &Symbol,
        work: &mut Work,
    ) -> Result<Option<Self>, GeometryError> {
        use super::polynomials::{add, coefficients, degree, multiply, reduced_ratio};

        if degree(polynomial, variable) != 2 {
            return Ok(None);
        }
        let coeffs = coefficients(polynomial, variable);
        let (Some(a), Some(b), Some(c)) = (coeffs.get(&2), coeffs.get(&1), coeffs.get(&0)) else {
            return Ok(None);
        };
        // For b/(2c) = m/l in lowest terms, a x² + b x + c equals
        // (c/l²)(l + mx)² + (a - (c/l²)m²)x², even at zeros of c.
        let ratio = reduced_ratio(b, &scale(c, &BigRational::from_integer(2.into())), work)?;
        let (m, l) = (ratio.numerator(), ratio.denominator());
        let square = multiply(l, l, work)?;
        let Ok(weight) = reduced_ratio(c, &square, work)?.to_polynomial() else {
            return Ok(None);
        };
        let x = from_terms([variable.clone()], [([1], BigRational::one())]);
        let base = add(l, &multiply(m, &x, work)?, work)?;
        let leading = multiply(&weight, &multiply(m, m, work)?, work)?;
        let residual = add(a, &scale(&leading, &-BigRational::one()), work)?;
        let remainder = multiply(&residual, &multiply(&x, &x, work)?, work)?;
        Ok(Some(Self {
            weight,
            base,
            remainder,
        }))
    }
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
    let certificate = &certificate.form;
    certificate.validate(work)?;
    if !positive_semidefinite(&certificate.gram, work)? {
        return Ok(false);
    }
    Ok(scale(polynomial, &BigRational::one()) == certificate.expand(work)?)
}

fn positive_semidefinite(
    matrix: &[Vec<BigRational>],
    work: &mut Work,
) -> Result<bool, GeometryError> {
    let gram = dense_gram(matrix, work)?;
    exact_ldl::is_positive_semidefinite(&gram_field(work), &gram).map_err(gram_error)
}

fn dense_gram(
    matrix: &[Vec<BigRational>],
    work: &mut Work,
) -> Result<DenseMatrix<BigRational>, GeometryError> {
    work.step(matrix.len())?;
    DenseMatrix::from_fn(matrix.len(), matrix.len(), |i, j| matrix[i][j].clone())
        .map_err(|_| GeometryError::InvalidGramShape)
}

fn gram_field(
    work: &mut Work,
) -> impl exact_ldl::OrderedFieldContext<BigRational, Error = GeometryError> {
    CheckedRational::new(move |value| {
        work.step(1)?;
        validate_rational(value, work)
    })
}

fn gram_error(error: FieldError<GeometryError>) -> GeometryError {
    match error {
        FieldError::Cancelled(e) => GeometryError::Cancelled(e),
        FieldError::Shape(_) => GeometryError::InvalidGramShape,
        FieldError::Arithmetic(e) => e,
        FieldError::NonUnit => GeometryError::Invariant("a positive Gram pivot has no inverse"),
    }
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

    use crate::math::solving::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};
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
            .form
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
        for (i, row) in certificate.form.gram.iter().enumerate() {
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
        Ok(SosCertificate::gram(
            vec![variable.clone()],
            (0..=degree).map(|d| vec![d as u32]).collect(),
            result,
        ))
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
        generate_basis(vars.len(), half, homogeneous, &mut monomials, work)?;
        let Some(groups) = prune(&mut monomials, &target, work)? else {
            return Ok(SosDecomposition::NotSos);
        };
        let n = monomials.len();
        let mut matrix = vec![vec![BigRational::zero(); n]; n];
        let mut directions = Vec::new();
        let mut scale = BigRational::one();
        for (powers, entries) in &groups {
            crate::check_cancelled()?;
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
        } else if has_direction && let Some(diagonal) = binomial_gram(n, &groups, &target, work)? {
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
            SosDecomposition::Certified(SosCertificate::gram(vars.to_vec(), monomials, matrix))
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
        work: &mut Work,
    ) -> Result<Option<Vec<Vec<BigRational>>>, GeometryError> {
        let limits = work.sos_lp_limits();
        if limits.max_pivots == 0 {
            return Ok(None);
        }
        let columns = size
            .checked_mul(size)
            .ok_or(GeometryError::InvalidGramShape)?;
        limits.check_dimensions(columns, groups.len())?;
        work.step(columns.saturating_mul(groups.len()))?;
        let mut row_of = vec![vec![0; size]; size];
        for (row, entries) in groups.values().enumerate() {
            for &(i, j) in entries {
                crate::check_cancelled()?;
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
                crate::check_cancelled()?;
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
        let weights = match lp.solve_with_limits(limits)? {
            LinearProgramOutcome::Optimal(solution) => solution.primal,
            LinearProgramOutcome::Infeasible(_) => return Ok(None),
            LinearProgramOutcome::Unbounded(_) => {
                return Err(GeometryError::Invariant("unbounded zero SOS objective"));
            }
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
        result: &mut Vec<Vec<u32>>,
        work: &mut Work,
    ) -> Result<(), GeometryError> {
        let mut path = vec![0u32; variables];
        let mut remaining = degree;
        let mut depth = 0;
        loop {
            if depth == variables {
                if !homogeneous || remaining == 0 {
                    work.validate_matrix(result.len().saturating_add(1))?;
                    result.push(path.clone());
                }
            } else {
                work.step(1)?;
                if homogeneous && depth + 1 == variables {
                    path[depth] = u32::try_from(remaining)
                        .map_err(|_| crate::PolynomialError::ExponentOverflow)?;
                    remaining = 0;
                }
                depth += 1;
                continue;
            }
            // Advance the rightmost exponent with room left in the degree budget.
            loop {
                if depth == 0 {
                    return Ok(());
                }
                depth -= 1;
                if remaining > 0 {
                    work.step(1)?;
                    path[depth] = path[depth]
                        .checked_add(1)
                        .ok_or(crate::PolynomialError::ExponentOverflow)?;
                    remaining -= 1;
                    depth += 1;
                    break;
                }
                remaining += path[depth] as usize;
                path[depth] = 0;
            }
        }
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
            // Enumerate shifts as mixed-radix digits. Apply and undo in stack order
            // because several directions may share a pivot.
            let mut digits = vec![0; self.directions.len()];
            let mut saved = Vec::new();
            while self.remaining > 0 {
                if self.accept(matrix, work)? {
                    return Ok(true);
                }
                let mut carry = true;
                for (digit, &direction) in digits.iter_mut().zip(self.directions).rev() {
                    crate::check_cancelled()?;
                    if *digit != 0 {
                        Self::restore(
                            matrix,
                            direction,
                            saved.pop().expect("an active shift has a saved entry"),
                        );
                    }
                    if self.remaining > 0
                        && let Some(delta) = choices.get(*digit)
                    {
                        saved.push(Self::adjust(matrix, direction, delta));
                        *digit += 1;
                        carry = false;
                        break;
                    }
                    *digit = 0;
                }
                if carry {
                    break;
                }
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
            crate::check_cancelled()?;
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::math::solving::linear_program::LinearProgramError;

        #[test]
        fn height_quota_restores_the_original_gram_before_the_next_round() {
            let directions = [((0, 0), (1, 1))];
            let mut grid = Grid {
                directions: &directions,
                scale: BigRational::one(),
                remaining: 3,
                height: 2,
            };
            let mut matrix = vec![
                vec![-BigRational::one(), BigRational::zero()],
                vec![BigRational::zero(), -BigRational::one()],
            ];
            let initial = matrix.clone();
            let mut work = Work::new(CadLimits::default());
            assert!(
                !grid
                    .search_height(&mut matrix, &[BigRational::one()], 0, &mut work)
                    .unwrap()
            );
            assert_eq!(matrix, initial);
        }

        #[test]
        fn binomial_lp_accepts_more_than_128_columns_and_honors_tableau_storage() {
            let limits = CadLimits::unbounded().with_sos_search(512, 0);
            let mut work = Work::new(limits);
            let mut basis = Vec::new();
            generate_basis(2, 11, true, &mut basis, &mut work).unwrap();
            let target = BTreeMap::from([
                (vec![22, 0], BigRational::one()),
                (vec![11, 11], BigRational::from_integer((-2).into())),
                (vec![0, 22], BigRational::one()),
            ]);
            let groups = prune(&mut basis, &target, &mut work).unwrap().unwrap();
            assert_eq!(basis.len(), 12);
            let gram = binomial_gram(basis.len(), &groups, &target, &mut work)
                .unwrap()
                .unwrap();
            let vars = vec![Symbol::new("x"), Symbol::new("y")];
            let polynomial = super::super::from_terms(&vars, target.clone());
            let certificate = SosCertificate::from_gram(vars, basis.clone(), gram, limits).unwrap();
            assert!(certificate.verify(&polynomial).unwrap());
            let mut tight = Work::new(limits.with_max_sos_tableau_cells(1));
            assert!(matches!(
                binomial_gram(basis.len(), &groups, &target, &mut tight),
                Err(GeometryError::LinearProgram(
                    LinearProgramError::ResourceLimit { .. }
                ))
            ));
        }
    }
}
