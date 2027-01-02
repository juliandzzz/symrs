use num_traits::Signed;
use symrs::Polynomial;
pub use symrs::math::real_geometry::sos::WeightedSquare;

use crate::polynomial::{PolynomialLimits, Work};
use crate::sos::{PutinarCertificate, SosCertificate};

use super::{CertificateError, Result, validate_polynomial, validate_rational};

/// An exact identity proving `target >= 0` where all the supplied constraints hold.
///
/// The identity is
/// `target = sigma0 + sum(sigma_i * g_i) + sum(sigma_S * prod_{i in S} g_i) + sum(lambda_j * h_j)`.
/// The `sigma` polynomials are positively weighted sums of squares; the
/// assumptions are `g_i >= 0` and `h_j = 0`. Each preordering product entry
/// pairs a strictly increasing list of at least two zero-based indices into
/// `inequalities` with its weighted-square multiplier. An unconstrained SOS
/// proof has empty inequality, product, and equality lists.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PositivstellensatzSosCertificate {
    pub target: Polynomial,
    /// Weighted squares of `sigma0`.
    pub squares: Vec<WeightedSquare>,
    /// Each pair gives a nonnegative constraint and its weighted-square multiplier.
    pub inequalities: Vec<(Polynomial, Vec<WeightedSquare>)>,
    /// Preordering product multipliers: strictly increasing indices (at least two)
    /// into `inequalities` paired with their weighted-square multipliers.
    pub products: Vec<(Vec<usize>, Vec<WeightedSquare>)>,
    /// Each pair gives a vanishing constraint and its unrestricted multiplier.
    pub equalities: Vec<(Polynomial, Polynomial)>,
}

impl PositivstellensatzSosCertificate {
    /// Binds a solver-produced SOS decomposition to its claimed target and rechecks it.
    ///
    /// # Errors
    ///
    /// Returns an error if the certificate does not prove `target` or replay exhausts its limits.
    pub fn from_sos(target: &Polynomial, certificate: &SosCertificate) -> Result<Self> {
        let proof = Self {
            target: target.clone(),
            squares: certificate.weighted_squares().to_vec(),
            inequalities: Vec::new(),
            products: Vec::new(),
            equalities: Vec::new(),
        };
        proof.check(&mut Work::new(PolynomialLimits::unbounded()))?;
        Ok(proof)
    }

    /// Binds a solver-produced Putinar or preordering decomposition to its ordered claim
    /// and rechecks it. The synthesis degree bound and Gram basis sizes are not part of
    /// the positivity claim.
    ///
    /// # Errors
    ///
    /// Rejects mismatched constraint counts, malformed product indices, invalid identities,
    /// or exhausted replay limits.
    pub fn from_putinar(
        target: &Polynomial,
        inequalities: &[Polynomial],
        equalities: &[Polynomial],
        certificate: &PutinarCertificate,
    ) -> Result<Self> {
        if inequalities.len() != certificate.inequality_multipliers().len()
            || equalities.len() != certificate.equality_multipliers().len()
        {
            return Err(CertificateError::ConstraintCount);
        }

        let proof = Self {
            target: target.clone(),
            squares: certificate.sigma0().weighted_squares().to_vec(),
            inequalities: inequalities
                .iter()
                .cloned()
                .zip(
                    certificate
                        .inequality_multipliers()
                        .iter()
                        .map(|sigma| sigma.weighted_squares().to_vec()),
                )
                .collect(),
            products: certificate
                .product_multipliers()
                .iter()
                .map(|(indices, sigma)| (indices.clone(), sigma.weighted_squares().to_vec()))
                .collect(),
            equalities: equalities
                .iter()
                .cloned()
                .zip(certificate.equality_multipliers().iter().cloned())
                .collect(),
        };
        proof.check(&mut Work::new(PolynomialLimits::unbounded()))?;
        Ok(proof)
    }

    pub(super) fn check(&self, work: &mut Work) -> Result<()> {
        validate_polynomial(&self.target, work)?;
        let mut sum = expand_squares(&self.squares, work)?;
        for (constraint, squares) in &self.inequalities {
            validate_polynomial(constraint, work)?;
            let multiplier = expand_squares(squares, work)?;
            let term = work.mul(constraint, &multiplier)?;
            sum = work.add(&sum, &term)?;
        }
        for (indices, squares) in &self.products {
            if indices.len() < 2
                || indices.windows(2).any(|pair| pair[0] >= pair[1])
                || indices
                    .iter()
                    .any(|&index| index >= self.inequalities.len())
            {
                return Err(CertificateError::InvalidProductIndex);
            }
            let mut product = self.inequalities[indices[0]].0.clone();
            for &index in &indices[1..] {
                product = work.mul(&product, &self.inequalities[index].0)?;
            }
            let multiplier = expand_squares(squares, work)?;
            let term = work.mul(&product, &multiplier)?;
            sum = work.add(&sum, &term)?;
        }
        for (constraint, multiplier) in &self.equalities {
            validate_polynomial(constraint, work)?;
            validate_polynomial(multiplier, work)?;
            let term = work.mul(constraint, multiplier)?;
            sum = work.add(&sum, &term)?;
        }
        if !work.sub(&self.target, &sum)?.is_zero() {
            return Err(CertificateError::IdentityMismatch);
        }
        Ok(())
    }
}

fn expand_squares(squares: &[WeightedSquare], work: &mut Work) -> Result<Polynomial> {
    let mut sum = Polynomial::zero();
    for (weight, base) in squares {
        validate_rational(weight)?;
        if !weight.is_positive() {
            return Err(CertificateError::NonPositiveSquareWeight);
        }
        validate_polynomial(base, work)?;
        let square = work.mul(base, base)?;
        let term = work.scale(&square, weight.clone())?;
        sum = work.add(&sum, &term)?;
    }
    Ok(sum)
}
