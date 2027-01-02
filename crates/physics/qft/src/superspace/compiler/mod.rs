//! Polynomial 4D N=1 component actions in Wess–Zumino gauge for at most one U(1).
//! Inputs are specialized exact rational charges/couplings/FI parameters and Gaussian-
//! rational polynomial and constant gauge kinetic coefficients; these are not symbolic
//! coupling variables. Matter fermion jets represent `ψ_input = √2 ψ_phys`.

mod auxiliary;

use std::collections::BTreeSet;
use std::convert::Infallible;

use num_rational::BigRational;
use symrs_algebra::linear::exact_field::FieldError;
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
    #[error(transparent)]
    AuxiliaryMatrix(#[from] FieldError<Infallible>),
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
mod tests {
    use super::*;
    use ChiralComponent::{Antifermion, Antiscalar, Auxiliary, Fermion, Scalar};
    use KahlerFactor::{Antichiral, CovariantChiral};
    use SpinorIndex::{One, Two};

    #[test]
    fn wess_zumino_compiles_complex_yukawa_and_f_potential() {
        let field = matter("z", 0);
        let action = compile_action(
            std::slice::from_ref(&field),
            &[canonical_kahler(0)],
            &[
                term(1, [(0, 2)]),
                PolynomialTerm::new(Gaussian::imaginary_unit(), [(0, 3)]),
            ],
            None,
        )
        .expect("valid action");
        let on_shell = action.eliminate_auxiliaries().expect("canonical metric");
        let z = component(field.jet(Scalar));
        let zbar = component(field.jet(Antiscalar));
        let three_i = Gaussian::imaginary_unit() * Gaussian::from_integer(3);
        let w_prime = &z.scale(&Gaussian::from_integer(2)) + &z.pow(2).scale(&three_i);
        let wbar_prime =
            &zbar.scale(&Gaussian::from_integer(2)) + &zbar.pow(2).scale(&three_i.conjugate());

        let fermions = [field.jet(Fermion(One)), field.jet(Fermion(Two))];
        let antifermions = [field.jet(Antifermion(One)), field.jet(Antifermion(Two))];
        let kept: BTreeSet<_> = fermions
            .iter()
            .chain(&antifermions)
            .cloned()
            .chain([field.jet(Scalar), field.jet(Antiscalar)])
            .collect();
        // ε^12 = +1 and ψ_input = √2 ψ_phys give ψ_phys^α ψ_phys,α = -ψ_input,1 ψ_input,2.
        let psi_phys_squared =
            -&(&component(fermions[0].clone()) * &component(fermions[1].clone()));
        let psi_bar_phys_squared =
            &component(antifermions[0].clone()) * &component(antifermions[1].clone());
        let w_second = w_prime.jet_derivative(&field.jet(Scalar));
        let wbar_second = wbar_prime.jet_derivative(&field.jet(Antiscalar));
        let chiral_yukawa = &(&w_second * &psi_phys_squared).scale(&rational(-1, 2));
        let antichiral_yukawa = &(&wbar_second * &psi_bar_phys_squared).scale(&rational(-1, 2));
        let potential = &w_prime * &wbar_prime;
        let expected = &(chiral_yukawa + antichiral_yukawa) - &potential;
        assert_eq!(
            keep_only(on_shell.lagrangian().numerator(), &kept),
            expected
        );
        assert_eq!(
            on_shell.scalar_potential().denominator(),
            &ComponentPolynomial::one()
        );
        assert_eq!(on_shell.scalar_potential().numerator(), &potential);
        assert_eq!(
            on_shell
                .solution(&field.jet(Auxiliary))
                .expect("F solution")
                .numerator(),
            &-&wbar_prime
        );
        assert_stationarity(&action, &on_shell);
    }

    #[test]
    fn sqed_compiles_charge_signed_d_potential_and_minimal_vector_coupling() {
        let fields = [matter("plus", 1), matter("minus", -1)];
        let gauge = AbelianGauge::new("em", integer(2))
            .with_kinetic_coefficient(Gaussian::from_integer(3))
            .with_fayet_iliopoulos(BigRational::new(7.into(), 5.into()));
        let action = compile_action(
            &fields,
            &[canonical_kahler(0), canonical_kahler(1)],
            &[],
            Some(&gauge),
        )
        .expect("valid action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("nonsingular auxiliary Hessian");
        let plus = scalar_norm(&fields[0]);
        let minus = scalar_norm(&fields[1]);
        let moment = &(&plus - &minus).scale(&Gaussian::from_integer(2))
            + &ComponentPolynomial::constant(rational(7, 5));
        let expected = moment.pow(2).scale(&rational(1, 6));
        assert_eq!(
            on_shell.scalar_potential().denominator(),
            &ComponentPolynomial::one()
        );
        assert_eq!(on_shell.scalar_potential().numerator(), &expected);
        assert_eq!(
            on_shell
                .solution(&gauge.jet(VectorComponent::Auxiliary))
                .expect("D solution")
                .numerator(),
            &moment.scale(&rational(-1, 3)),
        );
        let v0 = gauge.jet(VectorComponent::Potential(LorentzIndex::Time));
        let phi = fields[0].jet(Scalar);
        let bar = fields[0].jet(Antiscalar);
        let dt_phi = phi.derivative(LorentzIndex::Time);
        let keep = BTreeSet::from([v0.clone(), phi, bar.clone(), dt_phi.clone()]);
        let quadratic = &component(v0.clone()).pow(2) * &plus.scale(&Gaussian::from_integer(4));
        let linear = (&component(v0) * &(&component(bar) * &component(dt_phi)))
            .scale(&(Gaussian::from_integer(-2) * Gaussian::imaginary_unit()));
        assert_eq!(keep_only(action.lagrangian(), &keep), &quadratic + &linear);
        assert_stationarity(&action, &on_shell);
    }

    #[test]
    fn vector_kinetic_action_projects_the_minkowski_maxwell_norm() {
        let gauge = AbelianGauge::new("pure", integer(1));
        let action = compile_action(&[], &[], &[], Some(&gauge)).expect("valid pure gauge action");
        let mut keep = BTreeSet::new();
        let mut maxwell = ComponentPolynomial::zero();
        for (i, mu) in LorentzIndex::ALL.into_iter().enumerate() {
            for nu in LorentzIndex::ALL.into_iter().skip(i + 1) {
                let d_mu_v_nu = gauge.jet(VectorComponent::Potential(nu)).derivative(mu);
                let d_nu_v_mu = gauge.jet(VectorComponent::Potential(mu)).derivative(nu);
                keep.extend([d_mu_v_nu.clone(), d_nu_v_mu.clone()]);
                let f = &component(d_mu_v_nu) - &component(d_nu_v_mu);
                maxwell += &f
                    .pow(2)
                    .scale(&rational(if mu == LorentzIndex::Time { 1 } else { -1 }, 2));
            }
        }
        assert_eq!(keep_only(action.lagrangian(), &keep), maxwell);
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("nonzero D kinetic term");
        assert!(on_shell.scalar_potential().numerator().is_zero());
    }

    #[test]
    fn nonconstant_kahler_metric_retains_domain_and_fermionic_auxiliary_sources() {
        let field = matter("curved", 0);
        let action = compile_action(
            std::slice::from_ref(&field),
            &[
                canonical_kahler(0),
                term(1, [(Antichiral(0), 2), (CovariantChiral(0), 2)]),
            ],
            &[term(1, [(0, 1)])],
            None,
        )
        .expect("valid action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("generically nonzero metric");
        let metric =
            &ComponentPolynomial::one() + &scalar_norm(&field).scale(&Gaussian::from_integer(4));
        let potential = on_shell.scalar_potential();
        assert_ne!(potential.denominator(), &ComponentPolynomial::one());
        assert_eq!(&(potential.numerator() * &metric), potential.denominator());

        let f_solution = on_shell
            .solution(&field.jet(Auxiliary))
            .expect("F solution");
        let fermion_pair =
            &component(field.jet(Fermion(One))) * &component(field.jet(Fermion(Two)));
        let source = &ComponentPolynomial::one()
            + &(&component(field.jet(Antiscalar)) * &fermion_pair)
                .scale(&Gaussian::from_integer(2));
        assert_eq!(
            &(f_solution.numerator() * &metric),
            &-&(f_solution.denominator() * &source)
        );
        assert_stationarity(&action, &on_shell);
    }

    #[test]
    fn mixed_quartic_kahler_potential_inverts_the_coupled_field_dependent_metric() {
        let fields = [matter("x", 0), matter("y", 0)];
        let quartic = term(
            1,
            [
                (Antichiral(0), 1),
                (CovariantChiral(0), 1),
                (Antichiral(1), 1),
                (CovariantChiral(1), 1),
            ],
        );
        let action = compile_action(
            &fields,
            &[canonical_kahler(0), canonical_kahler(1), quartic],
            &[term(2, [(0, 1)]), term(3, [(1, 1)])],
            None,
        )
        .expect("valid action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("generically invertible mixed metric");
        let rx = scalar_norm(&fields[0]);
        let ry = scalar_norm(&fields[1]);
        let one = ComponentPolynomial::one();
        let metric_det = &(&one + &rx) + &ry;
        let xbar_y = &component(fields[0].jet(Antiscalar)) * &component(fields[1].jet(Scalar));
        let ybar_x = &component(fields[1].jet(Antiscalar)) * &component(fields[0].jet(Scalar));
        let diagonal = &(&one + &rx).scale(&Gaussian::from_integer(4))
            + &(&one + &ry).scale(&Gaussian::from_integer(9));
        let expected_numerator = &diagonal - &(&xbar_y + &ybar_x).scale(&Gaussian::from_integer(6));
        let potential = on_shell.scalar_potential();
        assert_eq!(
            potential.numerator() * &metric_det,
            potential.denominator() * &expected_numerator
        );
        assert_stationarity(&action, &on_shell);
    }

    #[test]
    fn coupled_auxiliaries_solve_without_requiring_diagonal_metric_entries() {
        let fields = [matter("x", 0), matter("y", 0)];
        let action = compile_action(
            &fields,
            &[
                term(1, [(Antichiral(0), 1), (CovariantChiral(1), 1)]),
                term(1, [(Antichiral(1), 1), (CovariantChiral(0), 1)]),
            ],
            &[term(2, [(0, 1)]), term(3, [(1, 1)])],
            None,
        )
        .expect("valid action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("invertible antidiagonal metric");
        assert_eq!(
            on_shell.scalar_potential().numerator(),
            &ComponentPolynomial::constant(Gaussian::from_integer(12))
        );
        assert_eq!(
            on_shell.scalar_potential().denominator(),
            &ComponentPolynomial::one()
        );
        assert_stationarity(&action, &on_shell);
    }

    #[test]
    fn identically_singular_metrics_do_not_produce_an_on_shell_action() {
        let field = matter("nondynamical", 0);
        let action = compile_action(&[field], &[], &[term(1, [(0, 1)])], None)
            .expect("valid off-shell action");
        assert!(matches!(
            action.eliminate_auxiliaries(),
            Err(CompilerError::SingularAuxiliaryHessian)
        ));
    }

    #[test]
    fn unregistered_component_labels_are_rejected() {
        let field = matter("same", 0);
        assert!(matches!(
            compile_action(&[field.clone(), field.clone()], &[], &[], None),
            Err(CompilerError::DuplicateMultiplet(name)) if name == "same",
        ));
        assert!(matches!(
            compile_action(&[field], &[canonical_kahler(1)], &[], None),
            Err(CompilerError::UnknownMultiplet(1)),
        ));
    }

    #[test]
    fn empty_action_needs_no_auxiliary_localization() {
        let action = compile_action(&[], &[], &[], None).expect("empty action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("no equations to solve");
        assert!(on_shell.lagrangian().numerator().is_zero());
        assert_eq!(
            on_shell.lagrangian().denominator(),
            &ComponentPolynomial::one()
        );
    }

    #[test]
    fn vanishing_scalar_potential_does_not_restore_singular_metrics_to_the_domain() {
        let action = compile_action(
            &[matter("curved", 0)],
            &[term(1, [(Antichiral(0), 2), (CovariantChiral(0), 2)])],
            &[],
            None,
        )
        .expect("valid action");
        let on_shell = action
            .eliminate_auxiliaries()
            .expect("metric invertible away from zero");
        let potential = on_shell.scalar_potential();
        assert!(potential.numerator().is_zero());
        assert_ne!(potential.denominator(), &ComponentPolynomial::one());
        assert_stationarity(&action, &on_shell);
    }

    fn assert_stationarity(action: &OffShellAction, on_shell: &OnShellAction) {
        assert_reinsertion(action, on_shell);

        for auxiliary in &action.auxiliaries {
            let gradient = action.lagrangian().jet_derivative(auxiliary);
            let mut source = gradient.clone();
            let mut substituted = ComponentPolynomial::zero();
            for other in &action.auxiliaries {
                let hessian = gradient.jet_derivative(other);
                source = &source - &(&hessian * &component(other.clone()));
                let solution = on_shell
                    .solution(other)
                    .expect("each auxiliary has a solution");
                substituted += &(&hessian * solution.numerator());
            }
            substituted += &(&source * on_shell.lagrangian().denominator());
            assert!(
                substituted.is_zero(),
                "nonzero substituted gradient for {auxiliary:?}: {substituted:?}"
            );
        }
    }

    fn assert_reinsertion(action: &OffShellAction, on_shell: &OnShellAction) {
        let localized = on_shell.lagrangian();
        let mut substituted = ComponentPolynomial::zero();
        for (m, coefficient) in action.lagrangian().terms() {
            let mut numerator = ComponentPolynomial::constant(coefficient.clone());
            let mut auxiliary_degree = 0;
            for (jet, power) in m.factors() {
                let power = usize::try_from(power).expect("small test exponent");
                if let Some(solution) = on_shell.solution(jet) {
                    assert_eq!(solution.denominator(), localized.denominator());
                    numerator = &numerator * &solution.numerator().pow(power);
                    auxiliary_degree += power;
                } else {
                    numerator = &numerator * &component(jet.clone()).pow(power);
                }
            }
            substituted += &(&numerator * &localized.denominator().pow(2 - auxiliary_degree));
        }
        assert_eq!(substituted, localized.denominator() * localized.numerator());
    }

    fn keep_only(polynomial: &ComponentPolynomial, kept: &BTreeSet<Jet>) -> ComponentPolynomial {
        let mut result = ComponentPolynomial::zero();
        for (monomial, coefficient) in polynomial.terms() {
            if monomial.factors().all(|(jet, _)| kept.contains(jet)) {
                result += &ComponentPolynomial::from_term(coefficient.clone(), monomial.clone());
            }
        }
        result
    }

    fn scalar_norm(field: &ChiralMultiplet) -> ComponentPolynomial {
        &component(field.jet(Scalar)) * &component(field.jet(Antiscalar))
    }

    fn component(jet: Jet) -> ComponentPolynomial {
        ComponentPolynomial::jet(jet)
    }

    fn canonical_kahler(index: usize) -> PolynomialTerm<KahlerFactor> {
        term(1, [(Antichiral(index), 1), (CovariantChiral(index), 1)])
    }

    fn term<V, const N: usize>(coefficient: i64, factors: [(V, usize); N]) -> PolynomialTerm<V> {
        PolynomialTerm::new(Gaussian::from_integer(coefficient), factors)
    }

    fn matter(name: &str, charge: i64) -> ChiralMultiplet {
        ChiralMultiplet::new(name, integer(charge))
    }

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }
}
