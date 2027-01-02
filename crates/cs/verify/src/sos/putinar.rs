//! Increasing truncations of a quadratic module or square-free preordering.

use std::collections::BTreeSet;

use symrs::{Polynomial, Symbol};

use crate::polynomial::{ExpansionError, Work};

use super::basis::{
    Terms, bounded, degree, homogeneous, polynomial_degree, supported_diagonals, terms_in,
    validate_polynomial, validate_variables,
};
use super::gram::Problem;
use super::sparsity::Multiplier;
use super::{
    Result, SosCertificate, SosError, SosOptions, attempt, new_work, same_polynomial,
    validate_options,
};

/// A bounded-degree identity `p = sigma0 + sum_I sigma_I prod_{i in I} g_i + sum_k lambda_k h_k`.
/// It proves `p >= 0` wherever all `g_i >= 0` and all `h_k = 0`. By default
/// only singleton sets occur. Preordering adds square-free products.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutinarCertificate {
    max_degree: u32,
    sigma0: SosCertificate,
    inequalities: Vec<SosCertificate>,
    products: Vec<(Vec<usize>, SosCertificate)>,
    equalities: Vec<Polynomial>,
}

impl PutinarCertificate {
    pub fn sigma0(&self) -> &SosCertificate {
        &self.sigma0
    }

    /// SOS multipliers in the input inequality order.
    pub fn inequality_multipliers(&self) -> &[SosCertificate] {
        &self.inequalities
    }

    /// Nonzero SOS multipliers of products of two or more inequalities. Each
    /// index list is strictly increasing and zero-based in the original input.
    pub fn product_multipliers(&self) -> &[(Vec<usize>, SosCertificate)] {
        &self.products
    }

    /// Unrestricted rational polynomial multipliers in the input equality order.
    pub fn equality_multipliers(&self) -> &[Polynomial] {
        &self.equalities
    }

    /// The first successful relaxation degree, possibly below the requested ceiling.
    pub fn degree_bound(&self) -> u32 {
        self.max_degree
    }

    /// Checks the identity and degree bound for the supplied ordered constraints.
    pub fn verify(
        &self,
        polynomial: &Polynomial,
        inequalities: &[Polynomial],
        equalities: &[Polynomial],
    ) -> Result<bool> {
        self.verify_with_work(polynomial, inequalities, equalities, &mut new_work())
    }

    fn verify_with_work(
        &self,
        polynomial: &Polynomial,
        inequalities: &[Polynomial],
        equalities: &[Polynomial],
        work: &mut Work,
    ) -> Result<bool> {
        if self.inequalities.len() != inequalities.len()
            || self.equalities.len() != equalities.len()
        {
            return Ok(false);
        }
        validate_polynomial(polynomial, work)?;
        let mut sum = super::expand_sos(&self.sigma0, work)?;
        if polynomial_degree(&sum) > self.max_degree {
            return Ok(false);
        }
        for (sigma, g) in self.inequalities.iter().zip(inequalities) {
            validate_polynomial(g, work)?;
            let multiplier = super::expand_sos(sigma, work)?;
            let term = work.mul(&multiplier, g)?;
            if polynomial_degree(&term) > self.max_degree {
                return Ok(false);
            }
            sum = work.add(&sum, &term)?;
        }
        for (indices, sigma) in &self.products {
            let mut term = super::expand_sos(sigma, work)?;
            for &i in indices {
                term = work.mul(&term, &inequalities[i])?;
            }
            if polynomial_degree(&term) > self.max_degree {
                return Ok(false);
            }
            sum = work.add(&sum, &term)?;
        }
        for (lambda, h) in self.equalities.iter().zip(equalities) {
            validate_polynomial(h, work)?;
            let term = work.mul(lambda, h)?;
            if polynomial_degree(&term) > self.max_degree {
                return Ok(false);
            }
            sum = work.add(&sum, &term)?;
        }
        same_polynomial(polynomial, &sum, work)
    }
}

/// Searches successive degree bounds from the degree of the target through
/// `max_degree`. A higher ceiling never discards an earlier witness.
/// `Ok(None)` means no certificate was found, not a proof of negativity.
pub fn putinar_certificate(
    polynomial: &Polynomial,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
    max_degree: u32,
    options: SosOptions,
) -> Result<Option<PutinarCertificate>> {
    search(
        polynomial,
        inequalities,
        equalities,
        max_degree,
        options,
        None,
    )
}

/// Prove nonnegativity of a symmetric or Hermitian matrix on the constraint set.
/// Pass its [`super::matrix::quadratic_form`] to certificate replay. Keeping the fresh vector
/// coordinates distinct from unconstrained parameters permits polynomial Grams.
pub fn putinar_matrix_certificate(
    matrix: &symrs::SymbolicExprMatrix,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
    max_degree: u32,
    options: SosOptions,
) -> Result<Option<PutinarCertificate>> {
    let (form, vector) =
        super::matrix::quadratic_form_with_coordinates(matrix, inequalities, equalities)?;
    search(
        &form,
        inequalities,
        equalities,
        max_degree,
        options,
        Some(&vector),
    )
}

fn search(
    polynomial: &Polynomial,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
    max_degree: u32,
    options: SosOptions,
    vector: Option<&[Symbol]>,
) -> Result<Option<PutinarCertificate>> {
    validate_options(options)?;

    let mut work = options.work();
    let mut variables = BTreeSet::new();
    for p in std::iter::once(polynomial)
        .chain(inequalities)
        .chain(equalities)
    {
        validate_polynomial(p, &mut work)?;
        variables.extend(p.variables().iter().cloned());
    }
    let variables: Vec<_> = variables.into_iter().collect();
    validate_variables(&variables)?;
    let degree = polynomial_degree(polynomial);
    if degree > max_degree {
        return Ok(None);
    }
    let unconstrained = inequalities.is_empty() && equalities.is_empty();
    let claim = Claim {
        polynomial,
        inequalities,
        equalities,
        variables,
        options,
    };
    let free = match vector {
        Some(vector) => vector.iter().collect(),
        None => claim.free_variables(),
    };
    let coordinates: Vec<_> = claim.variables.iter().map(|v| free.contains(v)).collect();
    if !unconstrained && !polynomial.is_zero() && (vector.is_some() || claim.quadratic_in(&free)?) {
        if let Some(cert) =
            attempt(claim.factored_matrix(degree, &coordinates, &mut options.work()))?
        {
            return Ok(Some(cert));
        }
        if let Some(cert) =
            attempt(claim.relax(degree, Basis::Matrix(&coordinates), &mut options.work()))?
        {
            return Ok(Some(cert));
        }
        match super::quadratic::refuted(
            polynomial,
            inequalities,
            equalities,
            &claim.variables,
            &coordinates,
            &mut options.work(),
        ) {
            Ok(true) => return Ok(None),
            Ok(false)
            | Err(SosError::Expansion(ExpansionError::Limit(_)) | SosError::AllocationLimit) => {}
            Err(error) => return Err(error),
        }
    }
    if !unconstrained
        && equalities.is_empty()
        && options.sparsity == super::SosSparsity::Auto
        && let Some(cert) = attempt(claim.supported_certificate(degree, &mut options.work()))?
    {
        return Ok(Some(cert));
    }
    if equalities.is_empty()
        && let Some(cert) =
            attempt(claim.relax(degree, Basis::Schur(&coordinates), &mut options.work()))?
    {
        return Ok(Some(cert));
    }
    if unconstrained {
        return Ok(
            super::decompose_sos(polynomial, options)?.map(|sigma0| PutinarCertificate {
                max_degree: degree,
                sigma0,
                inequalities: Vec::new(),
                products: Vec::new(),
                equalities: Vec::new(),
            }),
        );
    }
    for bound in degree..=max_degree {
        symrs_core::check_cancelled()?;
        if let Some(cert) = claim.relax(bound, Basis::Full, &mut options.work())? {
            return Ok(Some(cert));
        }
    }
    Ok(None)
}

enum Basis<'a> {
    Full,
    Matrix(&'a [bool]),
    Schur(&'a [bool]),
}

struct Claim<'a> {
    polynomial: &'a Polynomial,
    inequalities: &'a [Polynomial],
    equalities: &'a [Polynomial],
    variables: Vec<Symbol>,
    options: SosOptions,
}

impl Claim<'_> {
    fn supported_certificate(
        &self,
        degree: u32,
        work: &mut Work,
    ) -> Result<Option<PutinarCertificate>> {
        let Some(rows) = super::binomial::search(
            &self.variables,
            self.polynomial,
            self.inequalities,
            self.options,
            work,
        )?
        else {
            return Ok(None);
        };
        self.fixed_certificate(degree, rows, work)
    }

    fn fixed_certificate(
        &self,
        degree: u32,
        grams: Vec<SosCertificate>,
        work: &mut Work,
    ) -> Result<Option<PutinarCertificate>> {
        let mut grams = grams.into_iter();
        let certificate = PutinarCertificate {
            max_degree: degree,
            sigma0: grams.next().expect("completion includes the free SOS"),
            inequalities: grams.collect(),
            products: Vec::new(),
            equalities: Vec::new(),
        };
        let valid = certificate.verify_with_work(
            self.polynomial,
            self.inequalities,
            self.equalities,
            work,
        )?;
        Ok(valid.then_some(certificate))
    }

    fn factored_matrix(
        &self,
        degree: u32,
        axes: &[bool],
        work: &mut Work,
    ) -> Result<Option<PutinarCertificate>> {
        let Some((indices, sigma)) = super::quadratic::factor(
            self.polynomial,
            self.inequalities,
            &self.variables,
            axes,
            self.options,
            work,
        )?
        else {
            return Ok(None);
        };
        let zero = SosCertificate::from_weighted_squares(0, Vec::new())?;
        let mut certificate = PutinarCertificate {
            max_degree: degree,
            inequalities: vec![zero.clone(); self.inequalities.len()],
            sigma0: zero,
            products: Vec::new(),
            equalities: vec![Polynomial::zero(); self.equalities.len()],
        };
        if let [index] = indices.as_slice() {
            certificate.inequalities[*index] = sigma;
        } else {
            certificate.products.push((indices, sigma));
        }
        let valid = certificate.verify_with_work(
            self.polynomial,
            self.inequalities,
            self.equalities,
            work,
        )?;
        Ok(valid.then_some(certificate))
    }

    fn free_variables(&self) -> BTreeSet<&Symbol> {
        let constrained: BTreeSet<_> = self
            .inequalities
            .iter()
            .chain(self.equalities)
            .flat_map(Polynomial::variables)
            .collect();
        self.variables
            .iter()
            .filter(|v| !constrained.contains(*v))
            .collect()
    }

    // Detect y^T M(x) y by homogeneity, not by the spelling of fresh symbols.
    // This is an inner relaxation: M may also need x-dependent Gram factors.
    fn quadratic_in(&self, free: &BTreeSet<&Symbol>) -> Result<bool> {
        let axes: Vec<_> = self
            .polynomial
            .variables()
            .iter()
            .enumerate()
            .filter_map(|(i, v)| free.contains(v).then_some(i))
            .collect();
        for (powers, _) in self.polynomial.terms() {
            symrs_core::check_cancelled()?;
            if axes.iter().map(|&i| powers[i]).sum::<u32>() != 2 {
                return Ok(false);
            }
        }
        Ok(!axes.is_empty())
    }

    fn relax(
        &self,
        bound: u32,
        basis: Basis<'_>,
        work: &mut Work,
    ) -> Result<Option<PutinarCertificate>> {
        let variables = &self.variables;
        let options = self.options;
        let target = terms_in(self.polynomial, variables);
        let (target, fixed, coordinates, factor_bound) = match basis {
            Basis::Full => (target, None, None, bound),
            Basis::Matrix(axes) => (target, None, Some(axes), bound - 2),
            Basis::Schur(axes) => {
                let completion = super::completion::Completion::new(
                    variables,
                    self.inequalities,
                    options.max_columns,
                );
                let fixed = completion.fixed_rows(target, axes, work)?;
                if !self.inequalities.is_empty()
                    && !options.preordering
                    && fixed.as_ref().is_none_or(|(_, r)| !r.is_empty())
                    && let Some(rows) = completion.reverse(self.polynomial, axes, work)?
                {
                    return self.fixed_certificate(bound, rows, work);
                }
                let Some((rows, residual)) = fixed else {
                    return Ok(None);
                };
                if residual.is_empty() {
                    return self.fixed_certificate(bound, rows, work);
                }
                let degree = degree(&residual);
                (residual, Some(rows), None, degree)
            }
        };
        let mut multipliers = Vec::new();
        let mut remaining = options.max_columns;
        let support = fixed.as_ref().map(|_| target.keys().cloned().collect());
        let mut add = |g: &Polynomial, work: &mut Work| -> Result<()> {
            let factor = terms_in(g, variables);
            let basis = if let Some(support) = &support {
                supported_diagonals(support, &factor, remaining, work)?
            } else {
                self.multiplier_basis(&factor, factor_bound, 2, coordinates, work)?
            };
            remaining = remaining
                .checked_sub(basis.len())
                .ok_or(SosError::ColumnLimit(options.max_columns))?;
            multipliers.push(Multiplier { basis, factor });
            Ok(())
        };
        add(&Polynomial::one(), work)?;
        for g in self.inequalities {
            add(g, work)?;
        }
        let products = if options.preordering {
            square_free_products(
                self.inequalities,
                factor_bound,
                options.max_columns,
                work,
                add,
            )?
        } else {
            Vec::new()
        };
        let mut problem = Problem::new(variables, target, options);
        // Pivot unrestricted multipliers before projecting onto the Gram cone.
        for h in self.equalities {
            symrs_core::check_cancelled()?;
            let factor = terms_in(h, variables);
            let basis = self.multiplier_basis(&factor, factor_bound, 1, coordinates, work)?;
            problem.add_free(basis, &factor, work)?;
        }
        problem.solve_weighted(multipliers, work, |solution, work| {
            let (mut grams, equalities) = solution.into_parts();
            if let Some(blocks) = &fixed {
                for (sigma, rows) in grams.iter_mut().zip(blocks) {
                    let size = sigma
                        .basis_size()
                        .checked_add(rows.basis_size())
                        .ok_or(SosError::AllocationLimit)?;
                    let mut squares = sigma.weighted_squares().to_vec();
                    squares.extend_from_slice(rows.weighted_squares());
                    *sigma = SosCertificate::from_weighted_squares(size, squares)?;
                }
            }
            let mut grams = grams.into_iter();
            let sigma0 = grams.next().expect("Putinar constant Gram block");
            let inequalities = grams.by_ref().take(self.inequalities.len()).collect();
            let products = products
                .iter()
                .zip(grams)
                .filter(|(_, s)| !s.weighted_squares().is_empty())
                .map(|(indices, sigma)| (indices.clone(), sigma))
                .collect();
            let certificate = PutinarCertificate {
                max_degree: bound,
                sigma0,
                inequalities,
                products,
                equalities,
            };
            assert!(
                certificate.verify_with_work(
                    self.polynomial,
                    self.inequalities,
                    self.equalities,
                    work
                )?,
                "Putinar affine matching produced a different polynomial"
            );
            Ok(certificate)
        })
    }

    fn multiplier_basis(
        &self,
        factor: &Terms,
        factor_bound: u32,
        divisor: u32,
        coordinates: Option<&[bool]>,
        work: &mut Work,
    ) -> Result<Vec<Vec<u32>>> {
        let limit = self.options.max_columns;
        if factor.is_empty() {
            return Ok(Vec::new());
        }
        let Some(remaining) = factor_bound.checked_sub(degree(factor)) else {
            return Ok(Vec::new());
        };
        match coordinates {
            Some(axes) => homogeneous(axes, 2 / divisor, limit, work),
            None => bounded(self.variables.len(), 0, remaining / divisor, limit, work),
        }
    }
}

/// Each nonzero product needs a column in the full relaxation. Apply the
/// same enumeration budget when a Schur support test rejects its whole block.
fn square_free_products(
    inequalities: &[Polynomial],
    bound: u32,
    limit: usize,
    work: &mut Work,
    mut add: impl FnMut(&Polynomial, &mut Work) -> Result<()>,
) -> Result<Vec<Vec<usize>>> {
    let degrees: Vec<_> = inequalities.iter().map(polynomial_degree).collect();
    let mut products = Vec::new();
    for (first, g) in inequalities.iter().enumerate() {
        if g.is_zero() || degrees[first] > bound {
            continue;
        }
        let mut stack = vec![(vec![first], g.clone(), bound - degrees[first])];
        while let Some((prefix, factor, remaining)) = stack.pop() {
            symrs_core::check_cancelled()?;
            let start = prefix.last().expect("nonempty product") + 1;
            for i in start..inequalities.len() {
                work.charge(1)?;
                if degrees[i] > remaining || inequalities[i].is_zero() {
                    continue;
                }
                if products.len() == limit {
                    return Err(SosError::ColumnLimit(limit));
                }
                let product = work.mul(&factor, &inequalities[i])?;
                add(&product, work)?;
                let mut indices = prefix.clone();
                indices.push(i);
                if i + 1 < inequalities.len() {
                    stack.push((indices.clone(), product, remaining - degrees[i]));
                }
                products.push(indices);
            }
        }
    }
    Ok(products)
}
