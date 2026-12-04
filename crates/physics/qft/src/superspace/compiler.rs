//! Polynomial 4D N=1 component actions in Wess–Zumino gauge for at most one U(1).
//! Inputs are specialized exact rational charges/couplings/FI parameters and Gaussian-
//! rational polynomial and constant gauge kinetic coefficients; these are not symbolic
//! coupling variables. Matter fermion jets represent `ψ_input = √2 ψ_phys`.

mod auxiliary;

use std::collections::BTreeSet;

use num_rational::BigRational;
use thiserror::Error;

use super::{
    ComponentParity, ComponentPolynomial, Gaussian, Jet, LorentzIndex, SpinorIndex,
    SuperspacePolynomial, antichiral, chiral, epsilon_upper, rational, vector_wz, w_alpha,
    wbar_dot,
};

pub use auxiliary::{LocalizedPolynomial, OnShellAction};

/// An Abelian charge and a name used to generate distinct component jets.
#[derive(Clone, Debug)]
pub struct ChiralMultiplet {
    name: String,
    charge: BigRational,
}

/// Components of an off-shell chiral multiplet and its conjugate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChiralComponent {
    Scalar,
    Antiscalar,
    Fermion(SpinorIndex),
    Antifermion(SpinorIndex),
    Auxiliary,
    AntiAuxiliary,
}

/// U(1) sector with a common coupling, constant gauge kinetic coefficient and FI parameter.
#[derive(Clone, Debug)]
pub struct AbelianGauge {
    name: String,
    coupling: BigRational,
    kinetic_coefficient: Gaussian,
    fi: BigRational,
}

/// Components of an Abelian vector multiplet in Wess–Zumino gauge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorComponent {
    Potential(LorentzIndex),
    Gaugino(SpinorIndex),
    Antigaugino(SpinorIndex),
    Auxiliary,
}

/// A polynomial monomial: a coefficient and factors with nonnegative powers.
#[derive(Clone, Debug)]
pub struct PolynomialTerm<V> {
    coefficient: Gaussian,
    factors: Vec<(V, usize)>,
}

/// Kähler potential variables indexed by position in the chiral multiplet slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KahlerFactor {
    Antichiral(usize),
    CovariantChiral(usize),
}

/// Off-shell component Lagrangian density, without integrations by parts.
#[derive(Clone, Debug)]
pub struct OffShellAction {
    lagrangian: ComponentPolynomial,
    matter_scalars: BTreeSet<Jet>,
    auxiliaries: Vec<Jet>,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum CompilerError {
    #[error("duplicate chiral multiplet name {0:?}")]
    DuplicateMultiplet(String),
    #[error("unknown chiral multiplet index {0}")]
    UnknownMultiplet(usize),
    #[error("gauge coupling, charge or Fayet–Iliopoulos coefficient has zero denominator")]
    InvalidRationalGaugeParameter,
    #[error("auxiliary equations have an identically singular Hessian")]
    SingularAuxiliaryHessian,
    #[error(
        "auxiliary elimination requires an undifferentiated quadratic auxiliary form with a scalar-dependent Hessian"
    )]
    UnsupportedAuxiliaryForm,
}

impl ChiralMultiplet {
    pub fn new(name: impl Into<String>, charge: BigRational) -> Self {
        Self {
            name: name.into(),
            charge,
        }
    }

    pub fn jet(&self, component: ChiralComponent) -> Jet {
        let (prefix, parity) = match component {
            ChiralComponent::Scalar => ("phi", ComponentParity::Even),
            ChiralComponent::Antiscalar => ("phibar", ComponentParity::Even),
            ChiralComponent::Fermion(SpinorIndex::One) => ("psi1", ComponentParity::Odd),
            ChiralComponent::Fermion(SpinorIndex::Two) => ("psi2", ComponentParity::Odd),
            ChiralComponent::Antifermion(SpinorIndex::One) => ("psibar1", ComponentParity::Odd),
            ChiralComponent::Antifermion(SpinorIndex::Two) => ("psibar2", ComponentParity::Odd),
            ChiralComponent::Auxiliary => ("F", ComponentParity::Even),
            ChiralComponent::AntiAuxiliary => ("Fbar", ComponentParity::Even),
        };
        Jet::new(format!("{prefix}[{}]", self.name), parity)
    }
}

impl AbelianGauge {
    /// A canonically normalized vector with no Fayet–Iliopoulos term.
    pub fn new(name: impl Into<String>, coupling: BigRational) -> Self {
        Self {
            name: name.into(),
            coupling,
            kinetic_coefficient: Gaussian::one(),
            fi: BigRational::default(),
        }
    }

    /// Multiply the chiral gauge kinetic integrand by a constant complex coefficient.
    pub fn with_kinetic_coefficient(mut self, coefficient: Gaussian) -> Self {
        self.kinetic_coefficient = coefficient;
        self
    }

    /// Add `2 * parameter * V` to the full-superspace integrand.
    pub fn with_fayet_iliopoulos(mut self, parameter: BigRational) -> Self {
        self.fi = parameter;
        self
    }

    pub fn jet(&self, component: VectorComponent) -> Jet {
        let (prefix, parity) = match component {
            VectorComponent::Potential(LorentzIndex::Time) => ("v0", ComponentParity::Even),
            VectorComponent::Potential(LorentzIndex::X) => ("v1", ComponentParity::Even),
            VectorComponent::Potential(LorentzIndex::Y) => ("v2", ComponentParity::Even),
            VectorComponent::Potential(LorentzIndex::Z) => ("v3", ComponentParity::Even),
            VectorComponent::Gaugino(SpinorIndex::One) => ("lambda1", ComponentParity::Odd),
            VectorComponent::Gaugino(SpinorIndex::Two) => ("lambda2", ComponentParity::Odd),
            VectorComponent::Antigaugino(SpinorIndex::One) => ("lambdabar1", ComponentParity::Odd),
            VectorComponent::Antigaugino(SpinorIndex::Two) => ("lambdabar2", ComponentParity::Odd),
            VectorComponent::Auxiliary => ("D", ComponentParity::Even),
        };
        Jet::new(format!("{prefix}[{}]", self.name), parity)
    }
}

impl<V> PolynomialTerm<V> {
    pub fn new(coefficient: Gaussian, factors: impl Into<Vec<(V, usize)>>) -> Self {
        Self {
            coefficient,
            factors: factors.into(),
        }
    }
}

impl OffShellAction {
    pub fn lagrangian(&self) -> &ComponentPolynomial {
        &self.lagrangian
    }

    /// Solve the undifferentiated auxiliary equations and substitute the solutions.
    ///
    /// # Errors
    /// Returns an error if the Hessian is identically singular or the auxiliary
    /// terms are outside the scalar-dependent quadratic form supported by the solver.
    pub fn eliminate_auxiliaries(&self) -> Result<OnShellAction, CompilerError> {
        auxiliary::eliminate(&self.lagrangian, &self.matter_scalars, &self.auxiliaries)
    }
}

/// Project `K(Φbar, exp(2gqV)Φ) + 2ξV` and `W(Φ) + κ W^α W_α / 4`
/// plus the conjugate of the chiral integral to components.
///
/// With no vector, covariant chiral arguments are ordinary chiral fields. The
/// compiler treats `K` as the supplied formal polynomial: its physical reality
/// and gauge invariance, and the neutrality of `W`, are caller requirements.
///
/// # Errors
/// Returns an error for duplicate multiplet names, out-of-range field indices,
/// or invalid raw rational gauge parameters.
pub fn compile_action(
    matter: &[ChiralMultiplet],
    kahler: &[PolynomialTerm<KahlerFactor>],
    superpotential: &[PolynomialTerm<usize>],
    gauge: Option<&AbelianGauge>,
) -> Result<OffShellAction, CompilerError> {
    let mut names = BTreeSet::new();
    for multiplet in matter {
        if !names.insert(&multiplet.name) {
            return Err(CompilerError::DuplicateMultiplet(multiplet.name.clone()));
        }
    }
    let (chiral_fields, antichiral_fields): (Vec<_>, Vec<_>) =
        matter.iter().map(matter_superfields).unzip();
    let vector = gauge.map(|gauge| (gauge, vector_superfield(gauge)));
    let covariant = vector
        .as_ref()
        .map(|(gauge, vector)| dress(matter, &chiral_fields, gauge, vector))
        .transpose()?;
    let covariant = covariant
        .as_deref()
        .map_or(chiral_fields.as_slice(), |fields| fields);
    let kahler = evaluate(
        kahler,
        |factor| match *factor {
            KahlerFactor::Antichiral(i) => field_at(&antichiral_fields, i),
            KahlerFactor::CovariantChiral(i) => field_at(covariant, i),
        },
        Gaussian::clone,
    )?;
    let w = evaluate(
        superpotential,
        |&i| field_at(&chiral_fields, i),
        Gaussian::clone,
    )?;
    let wbar = evaluate(
        superpotential,
        |&i| field_at(&antichiral_fields, i),
        Gaussian::conjugate,
    )?;
    let mut lagrangian = &kahler.berezin() + &w.berezin_theta().body();
    lagrangian += &wbar.berezin_bar_theta().body();
    if let Some((gauge, vector)) = &vector {
        lagrangian += &project_gauge(gauge, vector)?;
    }

    Ok(OffShellAction {
        lagrangian,
        matter_scalars: matter
            .iter()
            .flat_map(|m| {
                [
                    m.jet(ChiralComponent::Scalar),
                    m.jet(ChiralComponent::Antiscalar),
                ]
            })
            .collect(),
        auxiliaries: matter
            .iter()
            .flat_map(|m| {
                [
                    m.jet(ChiralComponent::Auxiliary),
                    m.jet(ChiralComponent::AntiAuxiliary),
                ]
            })
            .chain(gauge.map(|g| g.jet(VectorComponent::Auxiliary)))
            .collect(),
    })
}

fn matter_superfields(m: &ChiralMultiplet) -> (SuperspacePolynomial, SuperspacePolynomial) {
    let p = |component| ComponentPolynomial::jet(m.jet(component));
    let spinors = SpinorIndex::ALL;
    (
        chiral(
            &p(ChiralComponent::Scalar),
            &spinors.map(|spin| p(ChiralComponent::Fermion(spin))),
            &p(ChiralComponent::Auxiliary),
        ),
        antichiral(
            &p(ChiralComponent::Antiscalar),
            &spinors.map(|spin| p(ChiralComponent::Antifermion(spin))),
            &p(ChiralComponent::AntiAuxiliary),
        ),
    )
}

fn vector_superfield(gauge: &AbelianGauge) -> SuperspacePolynomial {
    let p = |component| ComponentPolynomial::jet(gauge.jet(component));
    let spinors = SpinorIndex::ALL;
    let lorentz = LorentzIndex::ALL;
    vector_wz(
        &lorentz.map(|mu| p(VectorComponent::Potential(mu))),
        &spinors.map(|spin| p(VectorComponent::Gaugino(spin))),
        &spinors.map(|spin| p(VectorComponent::Antigaugino(spin))),
        &p(VectorComponent::Auxiliary),
    )
}

fn dress(
    matter: &[ChiralMultiplet],
    chiral: &[SuperspacePolynomial],
    gauge: &AbelianGauge,
    vector: &SuperspacePolynomial,
) -> Result<Vec<SuperspacePolynomial>, CompilerError> {
    let coupling = exact_real(&gauge.coupling)?;
    // V begins at Grassmann degree two, so the exponential ends at V².
    let square = vector * vector;
    matter
        .iter()
        .zip(chiral)
        .map(|(multiplet, field)| {
            let gq = coupling.clone() * exact_real(&multiplet.charge)?;
            let twice = gq.clone() + gq.clone();
            let correction = &vector.scale(&twice) + &square.scale(&(twice * gq));
            let exponential = &SuperspacePolynomial::one() + &correction;
            Ok(&exponential * field)
        })
        .collect()
}

fn exact_real(value: &BigRational) -> Result<Gaussian, CompilerError> {
    Gaussian::from_rational(value.clone()).map_err(|_| CompilerError::InvalidRationalGaugeParameter)
}

fn field_at(
    fields: &[SuperspacePolynomial],
    index: usize,
) -> Result<&SuperspacePolynomial, CompilerError> {
    fields
        .get(index)
        .ok_or(CompilerError::UnknownMultiplet(index))
}

fn evaluate<'a, V>(
    terms: &[PolynomialTerm<V>],
    variable: impl Fn(&V) -> Result<&'a SuperspacePolynomial, CompilerError>,
    coefficient: impl Fn(&Gaussian) -> Gaussian,
) -> Result<SuperspacePolynomial, CompilerError> {
    let mut polynomial = SuperspacePolynomial::zero();
    for term in terms {
        let mut monomial = SuperspacePolynomial::constant(coefficient(&term.coefficient));
        for (factor, exponent) in &term.factors {
            monomial = &monomial * &variable(factor)?.pow(*exponent);
        }
        polynomial += &monomial;
    }
    Ok(polynomial)
}

fn project_gauge(
    gauge: &AbelianGauge,
    vector: &SuperspacePolynomial,
) -> Result<ComponentPolynomial, CompilerError> {
    use SpinorIndex::{One, Two};

    let twice_epsilon = Gaussian::from_integer(2 * epsilon_upper(One, Two));
    let w2 = (&w_alpha(vector, One) * &w_alpha(vector, Two)).scale(&-twice_epsilon.clone());
    let wbar2 = (&wbar_dot(vector, One) * &wbar_dot(vector, Two)).scale(&twice_epsilon);
    let kinetic = gauge.kinetic_coefficient.clone() * rational(1, 4);
    let chiral = w2.berezin_theta().body().scale(&kinetic);
    let antichiral = wbar2.berezin_bar_theta().body().scale(&kinetic.conjugate());
    let fi = exact_real(&gauge.fi)?;
    let fi_density = vector.berezin().scale(&(fi.clone() + fi));
    Ok(&(&chiral + &antichiral) + &fi_density)
}

#[cfg(test)]
mod tests;
