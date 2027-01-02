use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;

use symrs_algebra::linear::{
    charpoly::determinant_and_adjugate_with, exact_field::FieldError, fraction_free::RingContext,
    normal_forms::DenseMatrix,
};

use super::{CompilerError, ComponentPolynomial, Gaussian, Jet, rational};

/// Exact on-shell component action on the locus where the auxiliary Hessian
/// is invertible. Every returned quotient uses the same localization.
#[derive(Clone, Debug)]
pub struct OnShellAction {
    denominator: ComponentPolynomial,
    lagrangian: ComponentPolynomial,
    scalar_potential: ComponentPolynomial,
    solutions: BTreeMap<Jet, ComponentPolynomial>,
}

/// A polynomial numerator and its scalar-polynomial denominator.
///
/// This represents a formal quotient, not a division in the component-jet
/// algebra. The domain excludes the zeros of the denominator, even when
/// the same factor also divides the numerator.
#[derive(Clone, Copy, Debug)]
pub struct LocalizedPolynomial<'a> {
    numerator: &'a ComponentPolynomial,
    denominator: &'a ComponentPolynomial,
}

impl OnShellAction {
    pub fn lagrangian(&self) -> LocalizedPolynomial<'_> {
        self.quotient(&self.lagrangian)
    }

    /// Minus the Lagrangian with only undifferentiated matter scalars retained.
    pub fn scalar_potential(&self) -> LocalizedPolynomial<'_> {
        self.quotient(&self.scalar_potential)
    }

    /// The exact algebraic solution for an auxiliary field of the action.
    pub fn solution(&self, auxiliary: &Jet) -> Option<LocalizedPolynomial<'_>> {
        self.solutions.get(auxiliary).map(|p| self.quotient(p))
    }

    fn quotient<'a>(&'a self, numerator: &'a ComponentPolynomial) -> LocalizedPolynomial<'a> {
        LocalizedPolynomial {
            numerator,
            denominator: &self.denominator,
        }
    }
}

impl<'a> LocalizedPolynomial<'a> {
    pub fn numerator(&self) -> &'a ComponentPolynomial {
        self.numerator
    }

    /// The nonvanishing-domain condition, or `1` for a constant nonsingular Hessian.
    pub fn denominator(&self) -> &'a ComponentPolynomial {
        self.denominator
    }
}

pub(super) fn eliminate(
    lagrangian: &ComponentPolynomial,
    scalars: &BTreeSet<Jet>,
    auxiliaries: &[Jet],
) -> Result<OnShellAction, CompilerError> {
    let QuadraticForm {
        free,
        sources,
        hessian,
    } = extract_quadratic(lagrangian, scalars, auxiliaries)?;
    let (mut denominator, adjugate) = determinant_and_adjugate_with(&ScalarHessianRing, &hessian)?
        .expect("one Hessian row and column per auxiliary");
    if denominator.is_zero() {
        return Err(CompilerError::SingularAuxiliaryHessian);
    }
    let normalizer = {
        let mut terms = denominator.terms();
        if terms.len() == 1 {
            terms
                .next()
                .filter(|(m, _)| m.factors().len() == 0)
                .map(|(_, c)| {
                    Gaussian::one()
                        .try_div(c)
                        .expect("nonzero constant determinant")
                })
        } else {
            None
        }
    };
    if normalizer.is_some() {
        denominator = ComponentPolynomial::one();
    }
    // For L = L₀ + JᵀA + AᵀHA/2, L_on = L₀ + JᵀA_on/2.
    let n = auxiliaries.len();
    let numerators: Vec<_> = (0..n)
        .map(|i| {
            let row = &adjugate.as_slice()[i * n..(i + 1) * n];
            let numerator = -&dot(row, &sources);
            match &normalizer {
                Some(inverse) => numerator.scale(inverse),
                None => numerator,
            }
        })
        .collect();
    let lagrangian = &(&denominator * &free) + &dot(&sources, &numerators).scale(&rational(1, 2));
    let scalar_potential = -&restrict(&lagrangian, |jet| scalars.contains(jet));
    let solutions = auxiliaries.iter().cloned().zip(numerators).collect();
    Ok(OnShellAction {
        denominator,
        lagrangian,
        scalar_potential,
        solutions,
    })
}

struct QuadraticForm {
    free: ComponentPolynomial,
    sources: Vec<ComponentPolynomial>,
    hessian: DenseMatrix<ComponentPolynomial>,
}

fn extract_quadratic(
    lagrangian: &ComponentPolynomial,
    scalars: &BTreeSet<Jet>,
    auxiliaries: &[Jet],
) -> Result<QuadraticForm, CompilerError> {
    symrs_core::check_cancelled_now().map_err(FieldError::<Infallible>::from)?;
    let auxiliary_names: BTreeSet<_> = auxiliaries.iter().map(Jet::name).collect();
    let physical = |jet: &Jet| !auxiliary_names.contains(jet.name());
    if lagrangian.terms().any(|(m, _)| {
        m.factors()
            .any(|(jet, _)| jet.has_derivatives() && !physical(jet))
    }) {
        return Err(CompilerError::UnsupportedAuxiliaryForm);
    }
    let free = restrict(lagrangian, physical);
    let mut sources = Vec::with_capacity(auxiliaries.len());
    let mut hessian = DenseMatrix::from_fn(auxiliaries.len(), auxiliaries.len(), |_, _| {
        ComponentPolynomial::zero()
    })
    .map_err(FieldError::<Infallible>::from)?;
    for (i, auxiliary) in auxiliaries.iter().enumerate() {
        let gradient = lagrangian.jet_derivative(auxiliary);
        sources.push(restrict(&gradient, physical));
        for (j, other) in auxiliaries.iter().enumerate().skip(i) {
            symrs_core::check_cancelled().map_err(FieldError::<Infallible>::from)?;
            let entry = gradient.jet_derivative(other);
            if entry
                .terms()
                .any(|(m, _)| m.factors().any(|(jet, _)| !scalars.contains(jet)))
            {
                return Err(CompilerError::UnsupportedAuxiliaryForm);
            }
            if i != j {
                hessian[(j, i)] = entry.clone();
            }
            hessian[(i, j)] = entry;
        }
    }
    Ok(QuadraticForm {
        free,
        sources,
        hessian,
    })
}

fn restrict(polynomial: &ComponentPolynomial, keep: impl Fn(&Jet) -> bool) -> ComponentPolynomial {
    let mut projection = ComponentPolynomial::zero();
    for (monomial, coefficient) in polynomial.terms() {
        if monomial.factors().all(|(jet, _)| keep(jet)) {
            projection += &ComponentPolynomial::from_term(coefficient.clone(), monomial.clone());
        }
    }
    projection
}

// extract_quadratic restricts Hessian entries to commuting scalar jets.
struct ScalarHessianRing;

impl RingContext<ComponentPolynomial> for ScalarHessianRing {
    type Error = Infallible;

    fn zero(&self) -> ComponentPolynomial {
        ComponentPolynomial::zero()
    }
    fn one(&self) -> ComponentPolynomial {
        ComponentPolynomial::one()
    }
    fn try_is_zero(&self, x: &ComponentPolynomial) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }
    fn add(
        &self,
        x: &ComponentPolynomial,
        y: &ComponentPolynomial,
    ) -> Result<ComponentPolynomial, Self::Error> {
        Ok(x + y)
    }
    fn sub(
        &self,
        x: &ComponentPolynomial,
        y: &ComponentPolynomial,
    ) -> Result<ComponentPolynomial, Self::Error> {
        Ok(x - y)
    }
    fn mul(
        &self,
        x: &ComponentPolynomial,
        y: &ComponentPolynomial,
    ) -> Result<ComponentPolynomial, Self::Error> {
        Ok(x * y)
    }
}

fn dot(lhs: &[ComponentPolynomial], rhs: &[ComponentPolynomial]) -> ComponentPolynomial {
    let mut result = ComponentPolynomial::zero();
    for (a, b) in lhs.iter().zip(rhs) {
        result += &(a * b);
    }
    result
}
