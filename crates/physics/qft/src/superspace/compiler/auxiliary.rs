use std::collections::{BTreeMap, BTreeSet};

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
    let (mut denominator, mut adjugate) = determinant_and_adjugate(&hessian);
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
    if let Some(inverse) = normalizer {
        for entry in adjugate.iter_mut().flatten() {
            *entry = entry.scale(&inverse);
        }
        denominator = ComponentPolynomial::one();
    }
    // For L = L₀ + JᵀA + AᵀHA/2, L_on = L₀ + JᵀA_on/2.
    let numerators: Vec<_> = adjugate.iter().map(|row| -&dot(row, &sources)).collect();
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
    hessian: Vec<Vec<ComponentPolynomial>>,
}

fn extract_quadratic(
    lagrangian: &ComponentPolynomial,
    scalars: &BTreeSet<Jet>,
    auxiliaries: &[Jet],
) -> Result<QuadraticForm, CompilerError> {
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
    let mut hessian = vec![vec![ComponentPolynomial::zero(); auxiliaries.len()]; auxiliaries.len()];
    for (i, auxiliary) in auxiliaries.iter().enumerate() {
        let gradient = lagrangian.jet_derivative(auxiliary);
        sources.push(restrict(&gradient, physical));
        for (j, other) in auxiliaries.iter().enumerate().skip(i) {
            let entry = gradient.jet_derivative(other);
            if entry
                .terms()
                .any(|(m, _)| m.factors().any(|(jet, _)| !scalars.contains(jet)))
            {
                return Err(CompilerError::UnsupportedAuxiliaryForm);
            }
            if i != j {
                hessian[j][i] = entry.clone();
            }
            hessian[i][j] = entry;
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

fn determinant_and_adjugate(
    matrix: &[Vec<ComponentPolynomial>],
) -> (ComponentPolynomial, Vec<Vec<ComponentPolynomial>>) {
    let n = matrix.len();
    let mut b = vec![vec![ComponentPolynomial::zero(); n]; n];
    for (i, row) in b.iter_mut().enumerate() {
        row[i] = ComponentPolynomial::one();
    }
    if n == 0 {
        return (ComponentPolynomial::one(), b);
    }

    // Faddeev–LeVerrier: B_k = H B_(k-1) - tr(H B_(k-1))/k I, with B_0 = I.
    for k in 1..n {
        b = multiply_symmetric(matrix, &b);
        let coefficient = characteristic_coefficient(&b, k);
        for (i, row) in b.iter_mut().enumerate() {
            row[i] += &coefficient;
        }
    }
    let coefficient = characteristic_coefficient(&multiply_symmetric(matrix, &b), n);
    if n.is_multiple_of(2) {
        for entry in b.iter_mut().flatten() {
            *entry = -&*entry;
        }
        (coefficient, b)
    } else {
        (-&coefficient, b)
    }
}

fn multiply_symmetric(
    lhs: &[Vec<ComponentPolynomial>],
    rhs: &[Vec<ComponentPolynomial>],
) -> Vec<Vec<ComponentPolynomial>> {
    lhs.iter()
        .map(|row| rhs.iter().map(|column| dot(row, column)).collect())
        .collect()
}

fn characteristic_coefficient(
    matrix: &[Vec<ComponentPolynomial>],
    k: usize,
) -> ComponentPolynomial {
    let mut trace = ComponentPolynomial::zero();
    for (i, row) in matrix.iter().enumerate() {
        trace += &row[i];
    }
    let factor = Gaussian::from_integer(-1)
        .try_div(&Gaussian::from_integer(k))
        .expect("positive characteristic coefficient index");
    trace.scale(&factor)
}

fn dot(lhs: &[ComponentPolynomial], rhs: &[ComponentPolynomial]) -> ComponentPolynomial {
    let mut result = ComponentPolynomial::zero();
    for (a, b) in lhs.iter().zip(rhs) {
        result += &(a * b);
    }
    result
}
