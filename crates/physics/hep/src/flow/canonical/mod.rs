//! Exact univariate Moser–Lee reduction over Q(x, ε).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
    UniPolynomial,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::{DifferentialEquationSystem, de_system::derivative_rational};
use crate::hyperlog::algebra::{HyperlogError, HyperlogExpr, HyperlogWord};

mod factor;
mod moser;
mod normalize;
mod poles;

/// A certified connection `dJ/dx = ε Σₐ Rₐ/(x − a) J` with `I = T J`.
#[derive(Clone, Debug)]
pub struct CanonicalSystem {
    parameter: Symbol,
    epsilon: Symbol,
    gauge: Vec<Vec<RationalFunction>>,
    residues: BTreeMap<BigRational, Vec<Vec<BigRational>>>,
}

/// A failure to construct or use a certified rational canonical form.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CanonicalError {
    #[error("unsupported canonical reduction: {0}")]
    Unsupported(String),
    #[error("Moser reduction failed: {0}")]
    Fuchsianization(String),
    #[error("Lee normalization failed: {0}")]
    Normalization(String),
    #[error("regulator factorization failed: {0}")]
    Factorization(String),
    #[error("the proposed canonical gauge failed its exact certificate")]
    Certification,
    #[error("invalid canonical boundary: {0}")]
    InvalidBoundary(String),
    #[error("canonical algebra failed: {0}")]
    Algebra(String),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Hyperlog(#[from] HyperlogError),
}

impl DifferentialEquationSystem {
    /// Attempts exact Moser–Lee reduction for a real connection with fixed rational poles.
    ///
    /// A successful result certifies the composed gauge against the original connection.
    /// Algebraic or regulator-dependent pole locations, irregular singular points, and
    /// systems that cannot be normalized by the available balances return errors.
    pub fn canonicalize(&self) -> Result<CanonicalSystem, CanonicalError> {
        if self.imaginary_matrix().is_some() {
            return Err(CanonicalError::Unsupported("complex connection".into()));
        }
        let original = Matrix::from_rows(self.matrix().to_vec())?;
        let mut stage = Reduction::new(original.clone(), self.parameter(), self.epsilon())?;
        moser::fuchsianize(&mut stage)?;
        normalize::normalize(&mut stage)?;
        let (constant_gauge, residues) = factor::factorize(&stage)?;
        stage.gauge = stage.gauge.mul(&constant_gauge)?;
        stage.certify(&original, &residues)?;
        Ok(CanonicalSystem {
            parameter: stage.parameter,
            epsilon: stage.epsilon,
            gauge: rows(&stage.gauge),
            residues,
        })
    }
}

impl CanonicalSystem {
    /// The kinematic variable of the original connection.
    pub fn parameter(&self) -> &Symbol {
        &self.parameter
    }

    /// The dimensional regulator of the original connection.
    pub fn epsilon(&self) -> &Symbol {
        &self.epsilon
    }

    /// The rational transformation from the canonical basis back to the original basis.
    pub fn gauge(&self) -> &[Vec<RationalFunction>] {
        &self.gauge
    }

    /// The constant residue matrices at nonzero-residue finite poles, in pole order.
    pub fn residues(&self) -> &BTreeMap<BigRational, Vec<Vec<BigRational>>> {
        &self.residues
    }

    /// The constant residue matrix in the local coordinate `1/x` at infinity.
    pub fn infinity_residue(&self) -> Vec<Vec<BigRational>> {
        let n = self.gauge.len();
        let mut infinity = vec![vec![BigRational::zero(); n]; n];
        for residue in self.residues.values() {
            for (row, finite) in infinity.iter_mut().zip(residue) {
                for (entry, finite) in row.iter_mut().zip(finite) {
                    *entry -= finite;
                }
            }
        }
        infinity
    }

    /// The nontrivial finite dlog letters `x − a`, in the same order as the residues.
    pub fn dlog_letters(&self) -> impl Iterator<Item = RationalFunction> + '_ {
        self.residues
            .keys()
            .map(|a| linear_letter(&self.parameter, a))
    }

    /// Expands the canonical solution through `max_eps_order` inclusively.
    ///
    /// Boundary and result are indexed `[epsilon_order][component]`, starting at order
    /// zero with omitted boundary orders treated as zero. Each returned hyperlog word
    /// uses endpoint `x − x0` and letters `a − x0`. The base point must be ordinary.
    pub fn expand_hyperlogs(
        &self,
        x0: &BigRational,
        boundary_at_x0: &[Vec<BigRational>],
        max_eps_order: usize,
    ) -> Result<Vec<Vec<HyperlogExpr>>, CanonicalError> {
        let n = self.gauge.len();
        if self.residues.contains_key(x0) {
            return Err(CanonicalError::InvalidBoundary(format!(
                "base point {x0} is a pole"
            )));
        }
        if boundary_at_x0.iter().any(|order| order.len() != n) {
            return Err(CanonicalError::InvalidBoundary(format!(
                "expected {n} boundary components per order"
            )));
        }
        let letters = self
            .residues
            .iter()
            .map(|(pole, residue)| Ok((rational_expr(pole - x0)?, residue.as_slice())))
            .collect::<Result<Vec<_>, CanonicalError>>()?;
        let mut result: Vec<Vec<HyperlogExpr>> = Vec::new();
        for order in 0..=max_eps_order {
            let mut coefficient = vec![HyperlogExpr::new(); n];
            if let Some(boundary) = boundary_at_x0.get(order) {
                for (entry, value) in coefficient.iter_mut().zip(boundary) {
                    entry.add_term(HyperlogWord::new([]), rational_expr(value.clone())?)?;
                }
            }
            if let Some(previous) = result.last() {
                prepend_integral(&mut coefficient, previous, &letters)?;
            }
            result.push(coefficient);
        }
        Ok(result)
    }
}

fn prepend_integral(
    coefficient: &mut [HyperlogExpr],
    previous: &[HyperlogExpr],
    letters: &[(Expr, &[Vec<BigRational>])],
) -> Result<(), CanonicalError> {
    for (letter, residue) in letters {
        for (entry, row) in coefficient.iter_mut().zip(*residue) {
            for (scalar, source) in row.iter().zip(previous) {
                if scalar.is_zero() {
                    continue;
                }
                let scalar = rational_expr(scalar.clone())?;
                for (word, factor) in source.terms() {
                    let word = HyperlogWord::new(
                        std::iter::once(letter.clone()).chain(word.letters().iter().cloned()),
                    );
                    entry.add_term(word, Expr::mul([scalar.clone(), factor.clone()]))?;
                }
            }
        }
    }
    Ok(())
}

fn rational_expr(value: BigRational) -> Result<Expr, CanonicalError> {
    Ok(RationalFunction::from_rational(value).to_expr()?)
}

type Matrix = RationalFunctionMatrix;
type ConstantResidues = BTreeMap<BigRational, Vec<Vec<BigRational>>>;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Pole {
    Finite(BigRational),
    Infinity,
}

#[derive(Clone)]
struct Reduction {
    parameter: Symbol,
    epsilon: Symbol,
    matrix: Matrix,
    gauge: Matrix,
    poles: BTreeSet<Pole>,
}

impl Reduction {
    fn new(matrix: Matrix, parameter: Symbol, epsilon: Symbol) -> Result<Self, CanonicalError> {
        let poles = poles::finite_poles(&matrix, &parameter, &epsilon)?
            .into_iter()
            .map(Pole::Finite)
            .chain([Pole::Infinity])
            .collect();
        let gauge = Matrix::identity(matrix.rows())?;
        Ok(Self {
            parameter,
            epsilon,
            matrix,
            gauge,
            poles,
        })
    }

    fn epsilon(&self) -> &Symbol {
        &self.epsilon
    }

    fn residues(&self) -> Result<BTreeMap<Pole, Matrix>, CanonicalError> {
        self.poles
            .iter()
            .map(|pole| {
                let local = poles::leading(&self.matrix, &self.parameter, pole)?;
                if local.order() > 1 {
                    return Err(CanonicalError::Fuchsianization(format!(
                        "higher-order pole at {pole:?}"
                    )));
                }
                Ok((pole.clone(), local.residue()?))
            })
            .collect()
    }

    fn balance(
        &mut self,
        denominator: &Pole,
        numerator: &Pole,
        projector: &Matrix,
    ) -> Result<(), CanonicalError> {
        assert_ne!(denominator, numerator);
        let factor = |point: &Pole| match point {
            Pole::Finite(a) => linear_letter(&self.parameter, a),
            Pole::Infinity => RationalFunction::one(),
        };
        let f = factor(numerator).div(&factor(denominator))?;
        let complement = Matrix::identity(projector.rows())?.sub(projector)?;
        let t = complement.add(&map_matrix(projector, |p| Ok(p.mul(&f)?))?)?;
        let inverse = complement.add(&map_matrix(projector, |p| Ok(p.div(&f)?))?)?;
        self.matrix = inverse.mul(&gauge_numerator(&self.matrix, &t, &self.parameter)?)?;
        self.gauge = self.gauge.mul(&t)?;
        self.poles.extend([denominator.clone(), numerator.clone()]);
        Ok(())
    }

    fn certify(
        &self,
        original: &Matrix,
        residues: &ConstantResidues,
    ) -> Result<(), CanonicalError> {
        let n = original.rows();
        let epsilon = RationalFunction::variable(self.epsilon.clone());
        let mut expected = Matrix::zeros(n, n)?;
        for (pole, residue) in residues {
            let dlog = epsilon.div(&linear_letter(&self.parameter, pole))?;
            let entries = residue
                .iter()
                .flatten()
                .map(|value| RationalFunction::from_rational(value.clone()).mul(&dlog))
                .collect::<Result<Vec<_>, _>>()?;
            expected = expected.add(&Matrix::new(n, n, entries)?)?;
        }
        let transformed =
            self.gauge
                .inverse()?
                .mul(&gauge_numerator(original, &self.gauge, &self.parameter)?)?;
        if transformed != expected {
            return Err(CanonicalError::Certification);
        }
        Ok(())
    }
}

fn linear_letter(parameter: &Symbol, point: &BigRational) -> RationalFunction {
    let polynomial = UniPolynomial::from_coefficients([-point, BigRational::one()]);
    RationalFunction::from_polynomial(polynomial.to_polynomial(parameter))
}

fn gauge_numerator(
    matrix: &Matrix,
    t: &Matrix,
    parameter: &Symbol,
) -> Result<Matrix, CanonicalError> {
    let derivative = map_matrix(t, |entry| Ok(derivative_rational(entry, parameter)?))?;
    Ok(matrix.mul(t)?.sub(&derivative)?)
}

fn rows(matrix: &Matrix) -> Vec<Vec<RationalFunction>> {
    matrix.iter_rows().map(<[_]>::to_vec).collect()
}

fn map_matrix(
    matrix: &Matrix,
    f: impl FnMut(&RationalFunction) -> Result<RationalFunction, CanonicalError>,
) -> Result<Matrix, CanonicalError> {
    let entries = matrix
        .entries()
        .iter()
        .map(f)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Matrix::new(matrix.rows(), matrix.columns(), entries)?)
}

fn evaluate(
    value: &RationalFunction,
    symbol: &Symbol,
    point: &BigRational,
) -> Result<RationalFunction, CanonicalError> {
    Ok(value.substitute(&HashMap::from([(
        symbol.clone(),
        RationalFunction::from_rational(point.clone()),
    )]))?)
}

fn internal_symbol(index: usize, reserved: &[&Symbol]) -> Symbol {
    let mut name = format!("__canonical_{index}");
    while reserved.iter().any(|symbol| symbol.name() == name) {
        name.push('_');
    }
    Symbol::new(name)
}

fn regular_point(poles: &BTreeSet<Pole>) -> Pole {
    let mut point = BigRational::zero();
    while poles.contains(&Pole::Finite(point.clone())) {
        point += BigInt::one();
    }
    Pole::Finite(point)
}
