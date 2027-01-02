//! Exact Moser–Lee reduction over the rational function field of the spectators.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::diffeq::gauge_numerator;
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::{
    DifferentialEquationSystem,
    de_system::{contains_symbol, derivative_rational, spectator::spectator_symbols},
};
use crate::hyperlog::algebra::{HyperlogError, HyperlogExpr, HyperlogWord};
use poles::Pole;

#[cfg(test)]
mod charts_tests;
mod cover;
mod factor;
mod moser;
mod normalize;
mod poles;

/// A certified connection `dJ/dx = ε Σₐ Rₐ/(x − a) J` with `I = T J`.
#[derive(Clone, Debug)]
pub struct CanonicalSystem {
    parameter: Symbol,
    epsilon: Symbol,
    variable_map: Option<RationalFunction>,
    spectator_map: BTreeMap<Symbol, RationalFunction>,
    gauge: Vec<Vec<RationalFunction>>,
    residues: ConstantResidues,
}

/// A failure to construct or use a certified rational canonical form.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CanonicalError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("unsupported canonical reduction: {0}")]
    Unsupported(String),
    #[error("Moser reduction failed: {0}")]
    Fuchsianization(String),
    #[error("Lee normalization failed: {0}")]
    Normalization(String),
    #[error(
        "half-integer offsets at finite poles [{points}] (infinity: {infinity}); a rational quadratic cover branches at only two points (four distinct branch points give genus one)",
        points = .finite.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
    )]
    HalfIntegerOffsets {
        finite: Vec<RationalFunction>,
        infinity: bool,
    },
    #[error("quadratic pullback by {map} failed: {source}")]
    QuadraticCover {
        map: String,
        source: Box<CanonicalError>,
    },
    #[error(
        "elliptic obstruction: the scalar Picard–Fuchs equation matches the equal-mass sunrise; a quadratic threshold substitution cannot remove its elliptic periods. Use a period basis (EqualMassSunrise). {0}"
    )]
    EllipticObstruction(#[source] Box<CanonicalError>),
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
    /// Apply `I = T J`, returning `J' = T⁻¹ (M T − T') J`. Only the flow
    /// coordinate is differentiated. A general gauge changes the IBP basis.
    pub fn gauge_transform(
        &self,
        gauge: Vec<Vec<RationalFunction>>,
    ) -> Result<Self, CanonicalError> {
        symrs_core::check_cancelled()?;
        let t = Matrix::from_rows(gauge)?;
        let inverse = t.inverse()?;
        let real = Matrix::from_rows(self.matrix().to_vec())?;
        let transformed = inverse.mul(&gauge_numerator(&real, &t, &self.parameter())?)?;
        let result = if let Some(imaginary) = self.imaginary_matrix() {
            let imag = inverse
                .mul(&Matrix::from_rows(imaginary.to_vec())?)?
                .mul(&t)?;
            Self::from_complex_matrices(
                self.parameter(),
                self.epsilon(),
                rows(&transformed),
                rows(&imag),
            )
        } else {
            Self::from_matrix(self.parameter(), self.epsilon(), rows(&transformed))
        };
        result.map_err(|error| match error {
            super::FlowError::Cancelled(e) => CanonicalError::Cancelled(e),
            other => CanonicalError::Algebra(other.to_string()),
        })
    }

    /// Whether `M = ε A` with `A` independent of ε (not a test for rational dlog letters).
    pub fn is_epsilon_form(&self) -> Result<bool, CanonicalError> {
        let epsilon = self.epsilon();
        let regulator = RationalFunction::variable(epsilon.clone());
        for (real, imaginary) in self.entries_with_imaginary() {
            symrs_core::check_cancelled()?;
            for entry in std::iter::once(real).chain(imaginary) {
                if contains_symbol(&entry.div(&regulator)?, &epsilon) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Exact finite poles in the flow coordinate. An irreducible nonlinear
    /// factor over the spectator and regulator field is reported, not omitted.
    pub fn singular_points(&self) -> Result<Vec<RationalFunction>, CanonicalError> {
        let entries = self
            .matrix()
            .iter()
            .flatten()
            .chain(self.imaginary_matrix().into_iter().flatten().flatten());
        let poles::FinitePoles::Split(points) = poles::finite_poles(entries, &self.parameter())?
        else {
            return Err(CanonicalError::Unsupported(
                "non-rational pole location".into(),
            ));
        };
        Ok(points
            .into_iter()
            .filter_map(|p| match p {
                Pole::Finite(point) => Some(point),
                Pole::Infinity => None,
            })
            .collect())
    }

    /// Exact coefficient of `(x − point)⁻¹`, including the regulator.
    pub fn residue_matrix(
        &self,
        point: &RationalFunction,
    ) -> Result<Vec<Vec<RationalFunction>>, CanonicalError> {
        let x = self.parameter();
        if contains_symbol(point, &x) {
            return Err(CanonicalError::Unsupported(
                "residue point depends on the flow parameter".into(),
            ));
        }
        if self.imaginary_matrix().is_some() {
            return Err(CanonicalError::Unsupported("complex connection".into()));
        }
        self.matrix()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| poles::residue(entry, &x, point))
                    .collect()
            })
            .collect()
    }

    /// Attempts exact Moser–Lee reduction for a real connection with ε-independent poles.
    ///
    /// Linear-in-spectator quadratics can be split by parametrizing a root. Half-integral
    /// offsets trigger a quadratic flow cover. Both substitutions and the Jacobian enter
    /// the exact gauge certificate; inspect [`CanonicalSystem::spectator_map`] and
    /// [`CanonicalSystem::variable_map`] before choosing boundary data.
    pub fn canonicalize(&self) -> Result<CanonicalSystem, CanonicalError> {
        symrs_core::check_cancelled()?;
        if self.imaginary_matrix().is_some() {
            return Err(CanonicalError::Unsupported("complex connection".into()));
        }
        let original = Matrix::from_rows(self.matrix().to_vec())?;
        let mut stage = Reduction::new(original.clone(), self.parameter(), self.epsilon())?;
        let result =
            match moser::fuchsianize(&mut stage).and_then(|()| normalize::normalize(&mut stage)) {
                Err(CanonicalError::HalfIntegerOffsets { finite, infinity }) => {
                    return cover::quadratic(stage, &original, finite, infinity);
                }
                other => other.and_then(|()| finish(stage, &original, &self.parameter())),
            };
        match result {
            Err(error @ (CanonicalError::Normalization(_) | CanonicalError::Factorization(_)))
                if cover::is_sunrise(&original, &self.parameter(), &self.epsilon())? =>
            {
                Err(CanonicalError::EllipticObstruction(Box::new(error)))
            }
            result => result,
        }
    }
}

impl CanonicalSystem {
    /// The canonical coordinate, fresh when a quadratic cover was needed.
    pub fn parameter(&self) -> &Symbol {
        &self.parameter
    }

    /// On a quadratic cover, the original variable `u = φ(x)` in the canonical
    /// coordinate `x`, such that `I(φ(x)) = T(x) J(x)`. Otherwise `None`.
    pub fn variable_map(&self) -> Option<&RationalFunction> {
        self.variable_map.as_ref()
    }

    /// Original spectators expressed in the rational coordinates of this chart.
    /// Apply these substitutions together with `variable_map` to the input system.
    pub fn spectator_map(&self) -> &BTreeMap<Symbol, RationalFunction> {
        &self.spectator_map
    }

    /// The dimensional regulator of the original connection.
    pub fn epsilon(&self) -> &Symbol {
        &self.epsilon
    }

    /// Spectators in the transformation, covering map, finite poles or residues.
    pub fn spectator_symbols(&self) -> Result<BTreeSet<Symbol>, symrs_core::Cancelled> {
        let entries =
            self.gauge
                .iter()
                .flatten()
                .chain(self.variable_map.iter())
                .chain(self.spectator_map.values())
                .chain(self.residues.iter().flat_map(|(point, matrix)| {
                    std::iter::once(point).chain(matrix.iter().flatten())
                }));
        spectator_symbols(
            entries,
            std::slice::from_ref(&self.parameter),
            &self.epsilon,
        )
    }

    /// The rational transformation from the canonical basis back to the original basis.
    pub fn gauge(&self) -> &[Vec<RationalFunction>] {
        &self.gauge
    }

    /// Regulator-stripped residues in pole order; both may depend on spectators.
    pub fn residues(&self) -> &[FiniteResidue] {
        &self.residues
    }

    /// The constant residue matrix in the local coordinate `1/x` at infinity.
    pub fn infinity_residue(&self) -> Result<Vec<Vec<RationalFunction>>, CanonicalError> {
        let n = self.gauge.len();
        let mut infinity = vec![vec![RationalFunction::zero(); n]; n];
        for (_, residue) in &self.residues {
            symrs_core::check_cancelled()?;
            for (row, finite) in infinity.iter_mut().zip(residue) {
                for (entry, finite) in row.iter_mut().zip(finite) {
                    *entry = entry.sub(finite)?;
                }
            }
        }
        Ok(infinity)
    }

    /// The nontrivial finite dlog letters `x − a`, in the same order as the residues.
    pub fn dlog_letters(&self) -> Result<Vec<RationalFunction>, CanonicalError> {
        let x = RationalFunction::variable(self.parameter.clone());
        self.residues.iter().map(|(a, _)| Ok(x.sub(a)?)).collect()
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
        symrs_core::check_cancelled()?;
        let n = self.gauge.len();
        let x0 = RationalFunction::from_rational(x0.clone());
        if self.residues.iter().any(|(point, _)| point == &x0) {
            return Err(CanonicalError::InvalidBoundary(format!(
                "base point {x0} is a pole"
            )));
        }
        if boundary_at_x0.iter().any(|order| order.len() != n) {
            return Err(CanonicalError::InvalidBoundary(format!(
                "expected {n} boundary components per order"
            )));
        }
        if !crate::fits_dense_buffer::<HyperlogExpr>(&[max_eps_order.saturating_add(1), n]) {
            return Err(CanonicalError::InvalidBoundary(
                "canonical expansion exceeds dense coefficient storage".into(),
            ));
        }
        let letters = self
            .residues
            .iter()
            .map(|(pole, residue)| Ok((pole.sub(&x0)?.to_expr()?, residue.as_slice())))
            .collect::<Result<Vec<_>, CanonicalError>>()?;
        let mut result: Vec<Vec<HyperlogExpr>> = Vec::new();
        for order in 0..=max_eps_order {
            symrs_core::check_cancelled()?;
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
    letters: &[(Expr, &[Vec<RationalFunction>])],
) -> Result<(), CanonicalError> {
    for (letter, residue) in letters {
        symrs_core::check_cancelled()?;
        for (entry, row) in coefficient.iter_mut().zip(*residue) {
            for (scalar, source) in row.iter().zip(previous) {
                if scalar.is_zero() {
                    continue;
                }
                let scalar = scalar.to_expr()?;
                for (word, factor) in source.terms() {
                    symrs_core::check_cancelled()?;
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
type FiniteResidue = (RationalFunction, Vec<Vec<RationalFunction>>);
type ConstantResidues = Vec<FiniteResidue>;

#[derive(Clone)]
struct Reduction {
    parameter: Symbol,
    epsilon: Symbol,
    matrix: Matrix,
    gauge: Matrix,
    poles: BTreeSet<Pole>,
    reserved: BTreeSet<Symbol>,
    variable_map: Option<RationalFunction>,
    spectator_map: BTreeMap<Symbol, RationalFunction>,
}

fn finish(
    mut stage: Reduction,
    original: &Matrix,
    variable: &Symbol,
) -> Result<CanonicalSystem, CanonicalError> {
    let (constant_gauge, residues) = factor::factorize(&stage)?;
    stage.gauge = stage.gauge.mul(&constant_gauge)?;
    stage.certify(original, variable, &residues)?;
    Ok(CanonicalSystem {
        parameter: stage.parameter,
        epsilon: stage.epsilon,
        variable_map: stage.variable_map,
        spectator_map: stage.spectator_map,
        gauge: rows(&stage.gauge),
        residues,
    })
}

impl Reduction {
    fn new(matrix: Matrix, parameter: Symbol, epsilon: Symbol) -> Result<Self, CanonicalError> {
        let mut reserved = spectator_symbols(matrix.entries().iter(), &[], &epsilon)?;
        reserved.extend([parameter.clone(), epsilon.clone()]);
        let mut stage = Self {
            parameter,
            epsilon,
            gauge: Matrix::identity(matrix.rows())?,
            matrix,
            poles: BTreeSet::new(),
            reserved,
            variable_map: None,
            spectator_map: BTreeMap::new(),
        };
        stage.resolve_poles()?;
        Ok(stage)
    }

    fn resolve_poles(&mut self) -> Result<(), CanonicalError> {
        loop {
            symrs_core::check_cancelled()?;
            match poles::finite_poles(self.matrix.entries().iter(), &self.parameter)? {
                poles::FinitePoles::Split(mut poles) => {
                    if poles.iter().any(|pole| matches!(pole, Pole::Finite(point) if contains_symbol(point, &self.epsilon))) {
                        return Err(CanonicalError::Unsupported("regulator-dependent pole locations".into()));
                    }
                    poles.insert(Pole::Infinity);
                    self.poles = poles;
                    return Ok(());
                }
                poles::FinitePoles::Nonlinear(factor) => self.split_spectator(&factor)?,
            }
        }
    }

    fn epsilon(&self) -> &Symbol {
        &self.epsilon
    }

    // Over Q(ε) use canonical pole order: changing greedy pairings can strand
    // resonant eigenspaces. Spectators make multivariate fill the dominant cost.
    fn has_spectators(&self) -> Result<bool, CanonicalError> {
        Ok(!spectator_symbols(
            self.matrix.entries().iter(),
            std::slice::from_ref(&self.parameter),
            &self.epsilon,
        )?
        .is_empty())
    }

    fn residues(&self) -> Result<BTreeMap<Pole, Matrix>, CanonicalError> {
        self.poles
            .iter()
            .map(|pole| {
                let local = poles::leading(&self.matrix, &self.parameter, pole)?;
                if local.order() > 1 {
                    return Err(CanonicalError::Fuchsianization(format!(
                        "higher-order pole at {pole}"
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
        let x = RationalFunction::variable(self.parameter.clone());
        let factor = |point: &Pole| match point {
            Pole::Finite(a) => x.sub(a),
            Pole::Infinity => Ok(RationalFunction::one()),
        };
        let f = factor(numerator)?.div(&factor(denominator)?)?;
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
        variable: &Symbol,
        residues: &ConstantResidues,
    ) -> Result<(), CanonicalError> {
        let n = original.rows();
        let epsilon = RationalFunction::variable(self.epsilon.clone());
        let mut expected = Matrix::zeros(n, n)?;
        for (pole, residue) in residues {
            symrs_core::check_cancelled()?;
            let dlog =
                epsilon.div(&RationalFunction::variable(self.parameter.clone()).sub(pole)?)?;
            let entries = residue
                .iter()
                .flatten()
                .map(|value| value.mul(&dlog))
                .collect::<Result<Vec<_>, _>>()?;
            expected = expected.add(&Matrix::new(n, n, entries)?)?;
        }
        let mut substitutions: HashMap<_, _> = self.spectator_map.clone().into_iter().collect();
        let jacobian = if let Some(map) = &self.variable_map {
            substitutions.insert(variable.clone(), map.clone());
            derivative_rational(map, &self.parameter)?
        } else {
            RationalFunction::one()
        };
        let pulled;
        let connection = if substitutions.is_empty() {
            original
        } else {
            pulled = map_matrix(original, |entry| {
                Ok(entry.substitute(&substitutions)?.mul(&jacobian)?)
            })?;
            &pulled
        };
        if self.gauge.rank()? != n
            || gauge_numerator(connection, &self.gauge, &self.parameter)?
                != self.gauge.mul(&expected)?
        {
            return Err(CanonicalError::Certification);
        }
        Ok(())
    }
}

fn rows(matrix: &Matrix) -> Vec<Vec<RationalFunction>> {
    matrix.iter_rows().map(<[_]>::to_vec).collect()
}

fn map_matrix(
    matrix: &Matrix,
    mut f: impl FnMut(&RationalFunction) -> Result<RationalFunction, CanonicalError>,
) -> Result<Matrix, CanonicalError> {
    let entries = matrix
        .entries()
        .iter()
        .map(|entry| {
            symrs_core::check_cancelled()?;
            f(entry)
        })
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

fn internal_symbol(index: usize, reserved: &BTreeSet<Symbol>) -> Symbol {
    let mut name = format!("__canonical_{index}");
    while reserved.iter().any(|symbol| symbol.name() == name) {
        name.push('_');
    }
    Symbol::new(name)
}

fn regular_point(poles: &BTreeSet<Pole>) -> Pole {
    let mut point = BigRational::zero();
    while poles.contains(&Pole::Finite(RationalFunction::from_rational(
        point.clone(),
    ))) {
        point += BigInt::one();
    }
    Pole::Finite(RationalFunction::from_rational(point))
}
