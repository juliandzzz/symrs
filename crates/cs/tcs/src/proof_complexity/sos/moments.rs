use std::borrow::Cow;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use crate::{TcsError, TcsLimits};

use super::super::algebra::{
    AlgebraWork, MonomialKind, degree, monomial_basis, monomial_count, multilinearize,
    polynomial_degree, positions, rational, search_cost, zero_matrix,
};
use super::{LdlCertificate, SosConstraints, ldl::factor_symmetric};

/// Candidate degree-`d` pseudoexpectation in the indicated rational polynomial ring.
/// Unlisted monomial moments are zero. Construction does not certify feasibility.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Pseudoexpectation {
    variables: Vec<Symbol>,
    kind: MonomialKind,
    degree: u32,
    moments: BTreeMap<Monomial, BigRational>,
}

/// Exact PSD witnesses for the moment matrix and every required localizing matrix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PseudoexpectationCertificate {
    moment: LdlCertificate,
    localizing: Vec<Option<LdlCertificate>>,
}

/// The moment matrix with monomial labels shared by both axes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MomentMatrix {
    basis: Vec<Monomial>,
    entries: Vec<Vec<BigRational>>,
}

impl MomentMatrix {
    /// The monomials in lexicographic exponent-vector order.
    pub fn basis(&self) -> &[Monomial] {
        &self.basis
    }

    /// Rows of `E[m_i * m_j]`, in the order of [`Self::basis`].
    pub fn entries(&self) -> &[Vec<BigRational>] {
        &self.entries
    }
}

impl Pseudoexpectation {
    /// Defines a candidate by its moments in a sorted, distinct list of variables.
    ///
    /// # Errors
    /// Returns an error for an invalid ring, moment, truncation or resource limit.
    pub fn new(
        variables: Vec<Symbol>,
        degree_bound: u32,
        moments: BTreeMap<Monomial, BigRational>,
        limits: TcsLimits,
    ) -> Result<Self, TcsError> {
        Self::with_kind(
            variables,
            degree_bound,
            moments,
            MonomialKind::Ordinary,
            limits,
        )
    }

    /// Defines a Boolean quotient candidate using squarefree moment keys.
    /// Powers are reduced using `x_i^2 = x_i`, including when evaluating
    /// polynomials or forming moment and localizing matrices.
    ///
    /// # Errors
    /// Returns an error for an invalid ring, moment, truncation or resource limit.
    pub fn new_boolean(
        variables: Vec<Symbol>,
        degree_bound: u32,
        moments: BTreeMap<Monomial, BigRational>,
        limits: TcsLimits,
    ) -> Result<Self, TcsError> {
        Self::with_kind(
            variables,
            degree_bound,
            moments,
            MonomialKind::Squarefree,
            limits,
        )
    }

    fn with_kind(
        variables: Vec<Symbol>,
        degree_bound: u32,
        moments: BTreeMap<Monomial, BigRational>,
        kind: MonomialKind,
        limits: TcsLimits,
    ) -> Result<Self, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.ring(&variables)?;
        work.states(moments.len())?;
        work.charge(&[moments.len(), variables.len().max(1)])?;
        for (powers, value) in &moments {
            if powers.0.len() != variables.len() || degree(&powers.0)? > u64::from(degree_bound) {
                return Err(TcsError::InvalidInput(
                    "moment is outside the truncated ring",
                ));
            }
            if kind == MonomialKind::Squarefree && powers.0.iter().any(|&power| power > 1) {
                return Err(TcsError::InvalidInput(
                    "Boolean moment keys must be squarefree",
                ));
            }
            rational(value)?;
        }
        Ok(Self {
            variables,
            degree: degree_bound,
            kind,
            moments,
        })
    }

    /// Applies this candidate linear functional to a polynomial within its truncation.
    ///
    /// # Errors
    /// Returns an error for a malformed polynomial, wrong ring, degree above
    /// the truncation, or exhausted resources.
    pub fn expectation(
        &self,
        polynomial: &Polynomial,
        limits: TcsLimits,
    ) -> Result<BigRational, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.states(self.variables.len())?;
        let polynomial = self.prepare(polynomial, &mut work)?;
        if polynomial_degree(&polynomial)? > u64::from(self.degree) {
            return Err(TcsError::InvalidInput(
                "polynomial is outside the moment truncation",
            ));
        }
        let positions = positions(&polynomial, &self.variables);
        let shift = Monomial(vec![0; self.variables.len()].into_boxed_slice());
        let mut key = shift.clone();
        self.shifted_expectation(&polynomial, &positions, &shift, &mut key, &mut work)
    }

    /// Constructs the exact moment matrix without requiring positivity or normalization.
    /// The labels are all monomials (squarefree for Boolean candidates) of degree
    /// at most `floor(d/2)`, where `d` is the truncation degree, ordered
    /// lexicographically in the declared variables.
    ///
    /// # Errors
    /// Returns an error when the basis, matrix, or work budget is exceeded.
    pub fn moment_matrix(&self, limits: TcsLimits) -> Result<MomentMatrix, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.states(self.variables.len())?;
        work.states(self.moments.len())?;
        self.build_matrix(&Polynomial::one(), self.degree / 2, &mut work)
    }

    /// Checks normalization, equality constraints, and PSD of the moment and
    /// inequality-localizing matrices. Returns `None` if any check fails.
    ///
    /// For degree `d` and nonzero `h = 0`, check `E[h*m] = 0` for all monomials
    /// of degree at most `d - deg(h)`. For nonzero `g >= 0`, check
    /// `E[g*q^2] >= 0` for all `q` of degree at most `floor((d - deg(g))/2)`.
    /// Constraints of degree greater than `d` impose no truncated conditions.
    /// Boolean candidates reduce the constraints before computing their degrees,
    /// use squarefree monomial bases, and reduce products in the same quotient.
    ///
    /// # Errors
    /// Returns an error for a malformed polynomial, wrong ring, or exhausted resources.
    pub fn certify(
        &self,
        constraints: SosConstraints<'_>,
        limits: TcsLimits,
    ) -> Result<Option<PseudoexpectationCertificate>, TcsError> {
        let mut moment = None;
        let mut localizing = Vec::new();
        let feasible = self.audit(constraints, limits, |block, work| match block {
            MomentBlock::Moment(matrix) => {
                moment = factor_symmetric(matrix, work)?;
                Ok(moment.is_some())
            }
            MomentBlock::Localizing(_, None) => {
                localizing.push(None);
                Ok(true)
            }
            MomentBlock::Localizing(_, Some(matrix)) => {
                let factor = factor_symmetric(matrix, work)?;
                let psd = factor.is_some();
                localizing.push(factor);
                Ok(psd)
            }
        })?;
        if feasible {
            Ok(Some(PseudoexpectationCertificate {
                moment: moment.expect("a successful audit checked the moment matrix"),
                localizing,
            }))
        } else {
            Ok(None)
        }
    }

    fn audit(
        &self,
        constraints: SosConstraints<'_>,
        limits: TcsLimits,
        mut check: impl FnMut(MomentBlock, &mut AlgebraWork) -> Result<bool, TcsError>,
    ) -> Result<bool, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.states(self.variables.len())?;
        work.states(self.moments.len())?;
        work.states(constraints.equalities.len())?;
        work.states(constraints.inequalities.len())?;
        work.charge(&[self.variables.len().max(1)])?;
        work.charge(&[constraints.equalities.len()])?;
        work.charge(&[constraints.inequalities.len()])?;
        let constant = Monomial(vec![0; self.variables.len()].into_boxed_slice());
        if !self.moments.get(&constant).is_some_and(One::is_one) {
            return Ok(false);
        }
        let mut key = constant.clone();
        for equality in constraints.equalities {
            let equality = self.prepare(equality, &mut work)?;
            if let Some(bound) = self.constraint_bound(&equality)? {
                let count = monomial_count(self.kind, self.variables.len(), bound, &mut work)?;
                let basis =
                    monomial_basis(self.kind, self.variables.len(), bound, count, &mut work)?;
                let indices = positions(&equality, &self.variables);
                for shift in &basis {
                    if !self
                        .shifted_expectation(&equality, &indices, shift, &mut key, &mut work)?
                        .is_zero()
                    {
                        return Ok(false);
                    }
                }
            }
        }
        let moment = self
            .build_matrix(&Polynomial::one(), self.degree / 2, &mut work)?
            .entries;
        if !check(MomentBlock::Moment(moment), &mut work)? {
            return Ok(false);
        }
        for (i, inequality) in constraints.inequalities.iter().enumerate() {
            let inequality = self.prepare(inequality, &mut work)?;
            let matrix = match self.constraint_bound(&inequality)? {
                Some(bound) => Some(
                    self.build_matrix(&inequality, bound / 2, &mut work)?
                        .entries,
                ),
                None => None,
            };
            if !check(MomentBlock::Localizing(i, matrix), &mut work)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn prepare<'a>(
        &self,
        polynomial: &'a Polynomial,
        work: &mut AlgebraWork,
    ) -> Result<Cow<'a, Polynomial>, TcsError> {
        work.polynomial(polynomial, Some(&self.variables))?;
        match self.kind {
            MonomialKind::Ordinary => Ok(Cow::Borrowed(polynomial)),
            MonomialKind::Squarefree => Ok(Cow::Owned(multilinearize(polynomial, work)?)),
        }
    }

    fn constraint_bound(&self, poly: &Polynomial) -> Result<Option<u32>, TcsError> {
        if poly.is_zero() {
            return Ok(None);
        }
        let degree = polynomial_degree(poly)?;
        Ok(u32::try_from(degree)
            .ok()
            .and_then(|d| self.degree.checked_sub(d)))
    }

    fn build_matrix(
        &self,
        factor: &Polynomial,
        basis_degree: u32,
        work: &mut AlgebraWork,
    ) -> Result<MomentMatrix, TcsError> {
        let size = monomial_count(self.kind, self.variables.len(), basis_degree, work)?;
        work.matrix(size, size)?;
        work.charge(&[size, size, self.variables.len().max(1)])?;
        let basis = monomial_basis(self.kind, self.variables.len(), basis_degree, size, work)?;
        let indices = positions(factor, &self.variables);
        let mut matrix = zero_matrix(size, size, work)?;
        let mut shift = Monomial(vec![0; self.variables.len()].into_boxed_slice());
        let mut key = shift.clone();
        for (i, left) in basis.iter().enumerate() {
            for (j, right) in basis[..=i].iter().enumerate() {
                for ((power, &a), &b) in shift.0.iter_mut().zip(&left.0).zip(&right.0) {
                    *power = self.kind.product_power(a, b)?;
                }
                let value = self.shifted_expectation(factor, &indices, &shift, &mut key, work)?;
                if i != j {
                    matrix[j][i] = value.clone();
                }
                matrix[i][j] = value;
            }
        }
        Ok(MomentMatrix {
            basis,
            entries: matrix,
        })
    }

    fn shifted_expectation(
        &self,
        polynomial: &Polynomial,
        positions: &[usize],
        shift: &Monomial,
        key: &mut Monomial,
        work: &mut AlgebraWork,
    ) -> Result<BigRational, TcsError> {
        work.charge(&[
            polynomial.term_count(),
            self.variables.len().max(1),
            search_cost(self.moments.len()),
        ])?;
        key.0.copy_from_slice(&shift.0);
        let mut value = BigRational::zero();
        for (powers, coefficient) in polynomial {
            for (&index, &exponent) in positions.iter().zip(powers) {
                key.0[index] = self.kind.product_power(shift.0[index], exponent)?;
            }
            if let Some(moment) = self.moments.get(key) {
                value += moment * coefficient;
            }
            for &index in positions {
                key.0[index] = shift.0[index];
            }
        }
        Ok(value)
    }
}

impl PseudoexpectationCertificate {
    /// Assembles a candidate. `localizing` is in inequality order, with `None`
    /// for constraints that vanish in the candidate ring or exceed its truncation.
    pub fn from_factors(moment: LdlCertificate, localizing: Vec<Option<LdlCertificate>>) -> Self {
        Self { moment, localizing }
    }

    /// Returns the moment and inequality-localizing LDL certificates.
    pub fn factors(&self) -> (&LdlCertificate, &[Option<LdlCertificate>]) {
        (&self.moment, &self.localizing)
    }

    /// Checks all constraints and independently reconstructs all indicated PSD factors.
    ///
    /// # Errors
    /// Returns an error for malformed polynomial or factor data, a wrong ring,
    /// or exhausted resources.
    pub fn verify(
        &self,
        functional: &Pseudoexpectation,
        constraints: SosConstraints<'_>,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        if self.localizing.len() != constraints.inequalities.len() {
            return Ok(false);
        }
        functional.audit(constraints, limits, |block, work| match block {
            MomentBlock::Moment(matrix) => self.moment.reconstructs(&matrix, work),
            MomentBlock::Localizing(index, matrix) => match (&self.localizing[index], matrix) {
                (None, None) => Ok(true),
                (Some(proof), Some(matrix)) => proof.reconstructs(&matrix, work),
                _ => Ok(false),
            },
        })
    }
}

enum MomentBlock {
    Moment(Vec<Vec<BigRational>>),
    Localizing(usize, Option<Vec<Vec<BigRational>>>),
}
