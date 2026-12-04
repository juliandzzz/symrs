//! Exact local symplectic, Poisson, and contact calculations in real coordinate charts.
//! Identities are certified on the returned common domain, with smoothness on that
//! domain assumed. These APIs do not infer domains, find charts, or construct global quotients.

use symrs::{DomainCondition, Expr, ExprError, Symbol};
use thiserror::Error;

use super::{DifferentialForm, FormError, Terms};
use crate::GeometryError;
use crate::metric::Chart;
use crate::scalar::{is_zero, negate, normalize, partial, scale};

mod chart_map;
mod poisson;
mod reduction;

pub use chart_map::ChartMap;
pub use poisson::PoissonBivector;
pub use reduction::{LocalQuotient, LocalReduction, MomentMap};

/// Failure to certify a local geometric structure or map.
#[derive(Debug, Error)]
pub enum SymplecticError {
    #[error(transparent)]
    Form(#[from] FormError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error("expected a form of degree {expected}, got {actual}")]
    FormDegree { expected: isize, actual: isize },
    #[error("symplectic coordinates must have even dimension, got {0}")]
    SymplecticDimension(usize),
    #[error("contact coordinates must have odd dimension, got {0}")]
    ContactDimension(usize),
    #[error("could not certify that the symplectic form is closed")]
    NotClosed,
    #[error("the symplectic top exterior power vanishes identically")]
    DegenerateSymplecticForm,
    #[error("the contact volume form vanishes identically")]
    DegenerateContactForm,
    #[error("could not certify the Poisson Jacobi identity at indices ({0}, {1}, {2})")]
    Jacobi(usize, usize, usize),
    #[error("the two forms were not certified equal under pullback")]
    PullbackMismatch,
    #[error("coordinate {0:?} would be treated as a parameter in a different chart")]
    CoordinateCapture(Symbol),
    #[error("a domain restriction is identically violated")]
    EmptyDomain,
    #[error("the moment map target must have a homogeneous linear Lie–Poisson bivector")]
    NotLiePoisson,
    #[error("could not certify infinitesimal equivariance at indices ({0}, {1})")]
    NotEquivariant(usize, usize),
    #[error("a moment level must be independent of coordinate {0:?}")]
    CoordinateDependentLevel(Symbol),
    #[error("the level chart must have dimension {expected}, got {actual}")]
    LevelDimension { expected: usize, actual: usize },
    #[error("could not certify that the level map has the specified moment value at index {0}")]
    LevelMismatch(usize),
    #[error("could not certify that the moment map is regular along the level chart")]
    NonregularLevel,
    #[error("could not certify that the level map is an immersion")]
    NotImmersion,
    #[error("could not certify that the quotient projection is a submersion")]
    NotSubmersion,
    #[error("could not certify that the restricted form descends through the quotient projection")]
    NoDescent,
}

type Result<T> = std::result::Result<T, SymplecticError>;

impl From<ExprError> for SymplecticError {
    fn from(error: ExprError) -> Self {
        GeometryError::from(error).into()
    }
}

/// A closed two-form, nondegenerate on its recorded domain.
#[derive(Clone, Debug)]
pub struct SymplecticForm {
    form: DifferentialForm,
    poisson: PoissonBivector,
}

impl SymplecticForm {
    /// Certifies closure and restricts to the locus where the top wedge power is nonzero.
    ///
    /// # Errors
    /// Rejects the wrong degree or dimension, unproved closure, an identically
    /// degenerate form, or failure of exact symbolic arithmetic.
    pub fn new(mut form: DifferentialForm) -> Result<Self> {
        require_degree(&form, 2)?;
        let dimension = even_dimension(form.chart())?;
        let derivative = form.exterior_derivative()?;
        if !derivative.is_zero() {
            return Err(SymplecticError::NotClosed);
        }
        form.domain.extend(derivative.domain);
        let order = dimension / 2;
        let lower = wedge_power(&form, order - 1)?;
        let top = lower.wedge(&form)?;
        let volume = top_coefficient(&top);
        if is_zero(&volume) {
            return Err(SymplecticError::DegenerateSymplecticForm);
        }
        let volume = restrict_nonzero(volume);
        form.domain
            .extend(volume.domain_conditions().iter().cloned());
        check_domain(&form.domain)?;
        let poisson = inverse_bivector(&form, &lower, volume, order)?;
        // Normalizing inverse entries can carry additional arithmetic restrictions.
        form.domain.extend(poisson.domain_conditions().cloned());
        Ok(Self { form, poisson })
    }

    /// Constructs Σ dqᵢ ∧ dpᵢ for coordinates ordered `(q₁,…,qₙ,p₁,…,pₙ)`.
    ///
    /// # Errors
    /// Returns an error for an odd-dimensional chart.
    pub fn canonical(chart: Chart) -> Result<Self> {
        let form = poisson::canonical_components(chart)?;
        let poisson = PoissonBivector::from_verified_components(form.clone());
        Ok(Self { form, poisson })
    }

    /// The two-form with its common regular-domain restrictions.
    pub fn form(&self) -> &DifferentialForm {
        &self.form
    }

    /// The Poisson bivector Π = −Ω⁻¹ for Ωᵢⱼ = ω(∂ᵢ, ∂ⱼ).
    pub fn poisson_bivector(&self) -> &PoissonBivector {
        &self.poisson
    }

    /// Returns the coordinate components of X_H defined by i_X ω = dH.
    ///
    /// # Errors
    /// Returns an error for a proven domain violation or exact symbolic failure.
    pub fn hamiltonian_vector_field(&self, hamiltonian: &Expr) -> Result<Vec<Expr>> {
        let gradient = gradient(hamiltonian, self.form.chart())?;
        let vector = self.poisson.sharp(&gradient)?;
        let domain: std::collections::BTreeSet<_> =
            vector.iter().flat_map(Expr::domain_conditions).collect();
        check_domain(domain)?;
        Ok(vector)
    }
}

/// A one-form α satisfying α ∧ (dα)ⁿ ≠ 0 on its recorded domain.
#[derive(Clone, Debug)]
pub struct ContactForm {
    form: DifferentialForm,
    reeb: Vec<Expr>,
}

impl ContactForm {
    /// Certifies the contact condition and computes the unique Reeb vector field.
    ///
    /// # Errors
    /// Rejects the wrong degree, even dimension, an identically vanishing contact
    /// volume, or failure of exact symbolic arithmetic.
    pub fn new(mut form: DifferentialForm) -> Result<Self> {
        require_degree(&form, 1)?;
        let dimension = form.chart().dimension();
        if dimension.is_multiple_of(2) {
            return Err(SymplecticError::ContactDimension(dimension));
        }
        let derivative = form.exterior_derivative()?;
        let power = wedge_power(&derivative, dimension / 2)?;
        let top = form.wedge(&power)?;
        let volume = top_coefficient(&top);
        if is_zero(&volume) {
            return Err(SymplecticError::DegenerateContactForm);
        }
        let reciprocal = Expr::pow(restrict_nonzero(volume), -1)?;
        let reeb = (0..dimension)
            .map(|i| {
                let blade: Vec<_> = (0..dimension).filter(|&j| j != i).collect();
                let coefficient = power.coefficient(&blade)?;
                let value = Expr::mul([coefficient, reciprocal.clone()]);
                normalize(if i.is_multiple_of(2) {
                    value
                } else {
                    negate(value)
                })
                .map_err(Into::into)
            })
            .collect::<Result<Vec<_>>>()?;
        form.domain.extend(
            reeb.iter()
                .flat_map(|value| value.domain_conditions().iter().cloned()),
        );
        check_domain(&form.domain)?;
        let reeb = reeb.into_iter().map(|value| form.guard(value)).collect();
        Ok(Self { form, reeb })
    }

    /// The contact one-form with its common regular-domain restrictions.
    pub fn form(&self) -> &DifferentialForm {
        &self.form
    }

    /// The coordinate components of R, normalized by α(R) = 1 and i_R dα = 0.
    pub fn reeb_vector_field(&self) -> &[Expr] {
        &self.reeb
    }
}

fn inverse_bivector(
    form: &DifferentialForm,
    lower: &DifferentialForm,
    volume: Expr,
    order: usize,
) -> Result<PoissonBivector> {
    let dimension = form.chart().dimension();
    let reciprocal = Expr::pow(volume, -1)?;
    let mut result = form.accumulator();
    result.include(reciprocal.domain_conditions());
    // Pfaffian cofactors of Ω give −Ω⁻¹. The factor `order` accounts for
    // the different factorials relating the two wedge powers to Pfaffians.
    for i in 0..dimension {
        for j in i + 1..dimension {
            let blade: Vec<_> = (0..dimension).filter(|&k| k != i && k != j).collect();
            if let Some(coefficient) = lower.terms.get(&blade) {
                let order = order as i64;
                let signed_order = if (i + j).is_multiple_of(2) {
                    -order
                } else {
                    order
                };
                let numerator = scale(coefficient.clone(), signed_order, 1);
                result.push(vec![i, j], Expr::mul([numerator, reciprocal.clone()]));
            }
        }
    }
    let components = result.finish(form.chart().clone(), 2)?;
    check_domain(&components.domain)?;
    Ok(PoissonBivector::from_verified_components(components))
}

fn wedge_power(form: &DifferentialForm, power: usize) -> Result<DifferentialForm> {
    if power == 0 {
        let mut unit = Terms::default();
        unit.push(Vec::new(), Expr::integer(1));
        return Ok(unit.finish(form.chart().clone(), 0)?);
    }
    (1..power).try_fold(form.clone(), |product, _| Ok(product.wedge(form)?))
}

fn top_coefficient(form: &DifferentialForm) -> Expr {
    form.guard(
        form.terms
            .values()
            .next()
            .cloned()
            .unwrap_or_else(|| Expr::integer(0)),
    )
}

fn require_degree(form: &DifferentialForm, expected: isize) -> Result<()> {
    if form.degree() != expected {
        return Err(SymplecticError::FormDegree {
            expected,
            actual: form.degree(),
        });
    }
    Ok(())
}

fn even_dimension(chart: &Chart) -> Result<usize> {
    let dimension = chart.dimension();
    if !dimension.is_multiple_of(2) {
        return Err(SymplecticError::SymplecticDimension(dimension));
    }
    Ok(dimension)
}

fn require_count(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(GeometryError::Shape { expected, actual }.into());
    }
    Ok(())
}

fn gradient(value: &Expr, chart: &Chart) -> Result<Vec<Expr>> {
    chart
        .coordinates()
        .iter()
        .map(|coordinate| {
            let derivative = partial(value, coordinate)?;
            Ok(derivative.with_conditions(value.domain_conditions().iter().cloned()))
        })
        .collect()
}

fn difference(left: Expr, right: Expr) -> Result<Expr> {
    Ok(normalize(Expr::add([left, negate(right)]))?)
}

fn restrict_nonzero(value: Expr) -> Expr {
    if value.as_rational().is_some() {
        value
    } else {
        value.with_domain_condition(DomainCondition::NonZero(value.without_conditions()))
    }
}

fn check_domain<'a>(domain: impl IntoIterator<Item = &'a DomainCondition>) -> Result<()> {
    for condition in domain {
        if let DomainCondition::NonZero(value) = condition
            && is_zero(&normalize(value.clone())?)
        {
            return Err(SymplecticError::EmptyDomain);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
