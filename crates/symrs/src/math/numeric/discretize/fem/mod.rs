//! Exact local finite-element forms and symbolic simplex weak forms in 1D–3D.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::structures::symbolic_expr_matrix::{SymbolicExprMatrix, SymbolicMatrixError};
use crate::{Expr, Polynomial, Symbol, free_symbols};

use super::super::codegen::{CodegenError, emit_optimized_c, emit_optimized_rust};
use super::super::eval_optimize::{OptimizationError, optimize_for_evaluation};

pub mod weak;

const MAX_FIELD_DEGREE: u64 = 8;
const MAX_FIELD_TERMS: usize = 128;
const MAX_FIELD_VARIABLES: usize = 16;
const MAX_INPUT_RATIONAL_BITS: u64 = 256;
const MOMENT_COUNT: usize = MAX_FIELD_DEGREE as usize + 5;

/// Nodal Lagrange elements. Node order is the order returned by [`Self::nodes`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceElement {
    /// Linear on `[-1, 1]`, left then right.
    IntervalP1,
    /// Quadratic on `[-1, 1]`, left, midpoint, right.
    IntervalP2,
    /// Linear on the unit right triangle, vertices `(0,0), (1,0), (0,1)`.
    TriangleP1,
    /// Quadratic on the unit right triangle, vertices followed by edge midpoints
    /// in perimeter order starting with edge `(0,0)` to `(1,0)`.
    TriangleP2,
    /// Bilinear on `[-1, 1]^2`, vertices counterclockwise from `(-1,-1)`.
    QuadrilateralQ1,
}

/// Nonsingular map `x = origin + J ξ` with exact rational geometry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AffineMap {
    dimension: usize,
    origin: [BigRational; 2],
    jacobian: [[BigRational; 2]; 2],
    inverse: [[BigRational; 2]; 2],
    measure: BigRational,
}

/// Weak form with coefficients expressed in physical coordinates.
///
/// Rows use test functions `v`; columns use trial functions `u`. For stiffness
/// the coefficient is scalar; for convection the polynomials are the physical
/// velocity components in coordinate order.
#[derive(Clone, Copy, Debug)]
pub enum FemForm<'a> {
    /// `∫ ρ v u`.
    Mass(&'a Polynomial),
    /// `∫ κ ∇v · ∇u`.
    Stiffness(&'a Polynomial),
    /// `∫ v (b · ∇u)`.
    Convection(&'a [Polynomial]),
    /// `∫ f v`, stored as a single column.
    Load(&'a Polynomial),
}

/// Exact local entries in row-major order, without global scatter or quadrature.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalAssembly {
    shape: (usize, usize),
    entries: Vec<Expr>,
}

/// Language for a generated binary64 local assembly kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FemCodegenTarget {
    C99,
    Rust,
}

/// Invalid geometry, unsupported polynomial resources, or downstream conversion failure.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FemError {
    #[error("a simplex must have dimension one, two or three")]
    SimplexDimension,
    #[error("invalid or overflowing finite element component count")]
    InvalidComponents,
    #[error("field component or derivative axis is out of range")]
    InvalidField,
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("affine map has zero determinant")]
    SingularMap,
    #[error("expected {expected} {quantity}, got {actual}")]
    DimensionMismatch {
        quantity: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("coordinate symbols must be distinct")]
    DuplicateCoordinate,
    #[error("polynomial variables or exponent vectors are not in canonical form")]
    MalformedPolynomial,
    #[error("rational input must have a positive denominator")]
    InvalidRational,
    #[error("{resource} exceeds finite-element limit {limit}")]
    ResourceLimit { resource: &'static str, limit: u64 },
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Codegen(#[from] CodegenError),
    #[error(transparent)]
    SymbolicMatrix(#[from] SymbolicMatrixError),
}

impl ReferenceElement {
    /// Reference coordinates of each local degree of freedom.
    pub fn nodes(self) -> Vec<Vec<BigRational>> {
        let twice_nodes: &[[i32; 2]] = match self {
            Self::IntervalP1 => &[[-2, 0], [2, 0]],
            Self::IntervalP2 => &[[-2, 0], [0, 0], [2, 0]],
            Self::TriangleP1 => &[[0, 0], [2, 0], [0, 2]],
            Self::TriangleP2 => &[[0, 0], [2, 0], [0, 2], [1, 0], [1, 1], [0, 1]],
            Self::QuadrilateralQ1 => &[[-2, -2], [2, -2], [2, 2], [-2, 2]],
        };
        twice_nodes
            .iter()
            .map(|node| {
                node[..self.dimension()]
                    .iter()
                    .map(|&value| rational(value, 2))
                    .collect()
            })
            .collect()
    }

    /// Exact nodal basis in the supplied reference-coordinate symbols.
    ///
    /// # Errors
    /// Returns an error if the coordinate count is wrong or symbols repeat.
    pub fn shape_functions(self, coordinates: &[Symbol]) -> Result<Vec<Expr>, FemError> {
        self.check_coordinates(coordinates)?;
        Ok(self
            .basis()
            .iter()
            .map(|shape| shape.to_expression(coordinates))
            .collect())
    }

    /// Exact identity geometry on this element's reference cell.
    pub fn identity_map(self) -> AffineMap {
        AffineMap::identity(self.dimension())
    }

    /// Integrates an exact polynomial on the reference cell. Symbols other than
    /// the named reference coordinates remain symbolic.
    ///
    /// # Errors
    /// Returns an error for incorrect coordinates or coefficients outside the
    /// bounds documented by [`Self::assemble`].
    pub fn integrate(
        self,
        coordinates: &[Symbol],
        polynomial: &Polynomial,
    ) -> Result<Expr, FemError> {
        self.check_coordinates(coordinates)?;
        let map = self.identity_map();
        let field = PulledBackField::new(polynomial, coordinates, &map)?;
        let moments = ReferenceMoments::new(self.cell());
        Ok(field.integrate_product(&ReferencePolynomial::one(), &moments))
    }

    /// Forms an exact local matrix or load vector. Non-coordinate symbols in the
    /// input polynomials remain as coefficient parameters in the result.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, repeated coordinates, invalid rational
    /// or polynomial input, and coefficients exceeding total degree 8 (including
    /// parameters), 128 terms, 16 variables, or 256 bits per numerator or denominator.
    pub fn assemble(
        self,
        map: &AffineMap,
        coordinates: &[Symbol],
        form: FemForm<'_>,
    ) -> Result<LocalAssembly, FemError> {
        self.check_coordinates(coordinates)?;
        check_dimension("affine map dimensions", self.dimension(), map.dimension)?;
        let basis = self.basis();
        let moments = ReferenceMoments::new(self.cell());
        let field = |coefficient| PulledBackField::new(coefficient, coordinates, map);
        let integral = |field: &PulledBackField, product: &ReferencePolynomial| {
            field.integrate_product(product, &moments)
        };
        let size = basis.len();
        let assembly = match form {
            FemForm::Mass(weight) => {
                let weight = field(weight)?;
                LocalAssembly::matrix(size, |i, j| {
                    integral(&weight, &basis[i].multiply(&basis[j]))
                })
            }
            FemForm::Stiffness(diffusivity) => {
                let diffusivity = field(diffusivity)?;
                let gradients = map.physical_gradients(&basis);
                LocalAssembly::matrix(size, |i, j| {
                    Expr::add(
                        gradients[i]
                            .iter()
                            .zip(&gradients[j])
                            .map(|(vi, uj)| integral(&diffusivity, &vi.multiply(uj))),
                    )
                })
            }
            FemForm::Convection(velocity) => {
                check_dimension("velocity components", self.dimension(), velocity.len())?;
                let velocity = velocity.iter().map(field).collect::<Result<Vec<_>, _>>()?;
                let gradients = map.physical_gradients(&basis);
                LocalAssembly::matrix(size, |i, j| {
                    Expr::add(
                        velocity
                            .iter()
                            .zip(&gradients[j])
                            .map(|(b, uj)| integral(b, &basis[i].multiply(uj))),
                    )
                })
            }
            FemForm::Load(forcing) => {
                let forcing = field(forcing)?;
                LocalAssembly {
                    shape: (size, 1),
                    entries: basis.iter().map(|test| integral(&forcing, test)).collect(),
                }
            }
        };
        Ok(assembly)
    }

    fn dimension(self) -> usize {
        match self.cell() {
            ReferenceCell::Interval => 1,
            ReferenceCell::Triangle | ReferenceCell::Quadrilateral => 2,
        }
    }

    fn cell(self) -> ReferenceCell {
        match self {
            Self::IntervalP1 | Self::IntervalP2 => ReferenceCell::Interval,
            Self::TriangleP1 | Self::TriangleP2 => ReferenceCell::Triangle,
            Self::QuadrilateralQ1 => ReferenceCell::Quadrilateral,
        }
    }

    fn check_coordinates(self, coordinates: &[Symbol]) -> Result<(), FemError> {
        check_dimension("coordinate symbols", self.dimension(), coordinates.len())?;
        if coordinates.len() == 2 && coordinates[0] == coordinates[1] {
            return Err(FemError::DuplicateCoordinate);
        }
        Ok(())
    }

    fn basis(self) -> Vec<ReferencePolynomial> {
        match self {
            Self::IntervalP1 => segment_basis(0).into(),
            Self::IntervalP2 => {
                let [left, right] = segment_basis(0);
                vec![
                    vertex_shape(&left),
                    edge_shape(&left, &right),
                    vertex_shape(&right),
                ]
            }
            Self::TriangleP1 => triangle_barycentric().into(),
            Self::TriangleP2 => {
                let barycentric = triangle_barycentric();
                barycentric
                    .iter()
                    .map(vertex_shape)
                    .chain((0..3).map(|i| edge_shape(&barycentric[i], &barycentric[(i + 1) % 3])))
                    .collect()
            }
            Self::QuadrilateralQ1 => {
                let [left, right] = segment_basis(0);
                let [bottom, top] = segment_basis(1);
                vec![
                    left.multiply(&bottom),
                    right.multiply(&bottom),
                    right.multiply(&top),
                    left.multiply(&top),
                ]
            }
        }
    }
}

impl AffineMap {
    fn identity(dimension: usize) -> Self {
        let jacobian = [
            [BigRational::one(), BigRational::zero()],
            [BigRational::zero(), BigRational::one()],
        ];
        Self {
            dimension,
            origin: [BigRational::zero(), BigRational::zero()],
            inverse: jacobian.clone(),
            jacobian,
            measure: BigRational::one(),
        }
    }

    /// Maps the reference endpoints `(-1, 1)` to `(first, second)` in that order.
    /// Reversing the orientation is allowed.
    ///
    /// # Errors
    /// Returns an error for equal endpoints or rational input exceeding the
    /// 256-bit numerator/denominator bound or having a nonpositive denominator.
    pub fn interval(first: BigRational, second: BigRational) -> Result<Self, FemError> {
        check_rational(&first)?;
        check_rational(&second)?;
        let half = rational(1, 2);
        let center = (&second + &first) * &half;
        let slope = (second - first) * half;
        Self::from_affine_data(
            1,
            [center, BigRational::zero()],
            [
                [slope, BigRational::zero()],
                [BigRational::zero(), BigRational::one()],
            ],
        )
    }

    /// Maps either planar reference cell with `x_i = origin_i + Σ_j J_ij ξ_j`.
    ///
    /// # Errors
    /// Returns an error for zero determinant or rational input exceeding the
    /// 256-bit numerator/denominator bound or having a nonpositive denominator.
    pub fn plane(
        origin: [BigRational; 2],
        jacobian: [[BigRational; 2]; 2],
    ) -> Result<Self, FemError> {
        for value in origin.iter().chain(jacobian.iter().flatten()) {
            check_rational(value)?;
        }
        Self::from_affine_data(2, origin, jacobian)
    }

    fn from_affine_data(
        dimension: usize,
        origin: [BigRational; 2],
        jacobian: [[BigRational; 2]; 2],
    ) -> Result<Self, FemError> {
        let [[a, b], [c, d]] = &jacobian;
        let determinant = a * d - b * c;
        if determinant.is_zero() {
            return Err(FemError::SingularMap);
        }
        let inverse = [
            [d / &determinant, -b / &determinant],
            [-c / &determinant, a / &determinant],
        ];
        Ok(Self {
            dimension,
            origin,
            jacobian,
            inverse,
            measure: determinant.abs(),
        })
    }

    // Integrate against physical volume by incorporating |det J| in the pullback.
    fn pull_back_weighted_monomial(&self, powers: [u32; 2]) -> ReferencePolynomial {
        let mut polynomial = ReferencePolynomial::from_terms([([0, 0], self.measure.clone())]);
        for (axis, power) in powers.into_iter().enumerate().take(self.dimension) {
            if power == 0 {
                continue;
            }
            let [a, b] = &self.jacobian[axis];
            let coordinate = ReferencePolynomial::from_terms([
                ([0, 0], self.origin[axis].clone()),
                ([1, 0], a.clone()),
                ([0, 1], b.clone()),
            ]);
            for _ in 0..power {
                polynomial = polynomial.multiply(&coordinate);
            }
        }
        polynomial
    }

    fn physical_gradients(&self, basis: &[ReferencePolynomial]) -> Vec<Vec<ReferencePolynomial>> {
        basis
            .iter()
            .map(|shape| {
                let derivatives = (0..self.dimension)
                    .map(|axis| shape.differentiate(axis))
                    .collect::<Vec<_>>();
                (0..self.dimension)
                    .map(|axis| {
                        let mut derivative = ReferencePolynomial::default();
                        for (reference_axis, partial) in derivatives.iter().enumerate() {
                            derivative.add_scaled(partial, &self.inverse[reference_axis][axis]);
                        }
                        derivative
                    })
                    .collect()
            })
            .collect()
    }
}

impl LocalAssembly {
    /// Number of rows and columns; loads have one column.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Exact entries, including zeros, in row-major order.
    pub fn entries(&self) -> &[Expr] {
        &self.entries
    }

    /// Converts the exact entries to a symbolic matrix with the same shape.
    ///
    /// # Errors
    /// Propagates errors from the symbolic matrix constructor, including its
    /// default expression limits.
    pub fn to_symbolic_matrix(&self) -> Result<SymbolicExprMatrix, FemError> {
        let (rows, columns) = self.shape;
        let triplets = self
            .entries
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, entry)| (index / columns, index % columns, entry));
        SymbolicExprMatrix::from_triplets(rows, columns, triplets).map_err(FemError::from)
    }

    /// Runtime scalar arguments in lexical symbol order for a generated kernel.
    pub fn parameters(&self) -> Vec<Symbol> {
        self.entries
            .iter()
            .flat_map(free_symbols)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Emits `symrs_fem_{name}` specialized to the affine geometry used in assembly.
    /// Scalar parameters `x0`, `x1`, ... follow [`Self::parameters`]. Rust returns a
    /// fixed `[f64; N]`; C99 writes the same row-major entries to a final `double`
    /// array argument of at least `N` elements (link with the C math library).
    ///
    /// # Errors
    /// Rejects names outside ASCII alphanumerics and underscores, empty names,
    /// and exact expressions that cannot be lowered to binary64 source.
    pub fn generate_source(
        &self,
        target: FemCodegenTarget,
        name: &str,
    ) -> Result<String, FemError> {
        let function = format!("symrs_fem_{name}");
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(CodegenError::InvalidFunctionName {
                name: name.to_owned(),
            }
            .into());
        }
        let parameters = self.parameters();
        let mut source = String::new();
        let mut helpers = HashMap::new();
        let mut calls = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let call = match helpers.entry(entry) {
                std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let index = calls.len();
                    let helper = format!("symrs_femscalar_{index}_{name}");
                    slot.insert(emit_entry(
                        &mut source,
                        entry,
                        target,
                        &helper,
                        &parameters,
                    )?)
                }
            };
            calls.push(call.clone());
        }
        emit_assembly(&mut source, target, &function, parameters.len(), &calls);
        Ok(source)
    }

    fn matrix(size: usize, entry: impl Fn(usize, usize) -> Expr) -> Self {
        let mut entries = Vec::with_capacity(size * size);
        for i in 0..size {
            for j in 0..size {
                entries.push(entry(i, j));
            }
        }
        Self {
            shape: (size, size),
            entries,
        }
    }
}

fn emit_entry(
    source: &mut String,
    entry: &Expr,
    target: FemCodegenTarget,
    helper: &str,
    parameters: &[Symbol],
) -> Result<String, FemError> {
    check_binary64_literals(entry)?;
    let program = optimize_for_evaluation(entry)?;
    let helper_source = match target {
        FemCodegenTarget::C99 => emit_optimized_c(&program, helper)?,
        FemCodegenTarget::Rust => emit_optimized_rust(&program, helper)?,
    };
    source.push_str(&helper_source);
    source.push('\n');
    let arguments = program
        .variables()
        .iter()
        .map(|variable| {
            let index = parameters
                .binary_search(variable)
                .expect("entry parameter belongs to assembly");
            format!("x{index}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!("{helper}({arguments})"))
}

fn check_binary64_literals(expression: &Expr) -> Result<(), CodegenError> {
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if let Some(value) = node.as_rational()
            && !value.is_zero()
            && !value
                .to_f64()
                .is_some_and(|number| number.is_finite() && number != 0.0)
        {
            return Err(CodegenError::UnrepresentableRational {
                numerator: value.numer().to_string(),
                denominator: value.denom().to_string(),
            });
        }
        pending.extend(node.children());
    }
    Ok(())
}

fn emit_assembly(
    source: &mut String,
    target: FemCodegenTarget,
    function: &str,
    parameter_count: usize,
    calls: &[String],
) {
    let count = calls.len();
    let mut arguments = (0..parameter_count)
        .map(|i| match target {
            FemCodegenTarget::C99 => format!("double x{i}"),
            FemCodegenTarget::Rust => format!("x{i}: f64"),
        })
        .collect::<Vec<_>>();
    match target {
        FemCodegenTarget::C99 => {
            arguments.push(format!("double out[static {count}]"));
            writeln!(source, "void {function}({}) {{", arguments.join(", ")).unwrap();
            for (i, call) in calls.iter().enumerate() {
                writeln!(source, "    out[{i}] = {call};").unwrap();
            }
        }
        FemCodegenTarget::Rust => {
            writeln!(
                source,
                "pub fn {function}({}) -> [f64; {count}] {{",
                arguments.join(", ")
            )
            .unwrap();
            source.push_str("    [\n");
            for call in calls {
                writeln!(source, "        {call},").unwrap();
            }
            source.push_str("    ]\n");
        }
    }
    source.push_str("}\n");
}

/// Coefficient field separated into parameter monomials and reference polynomials.
struct PulledBackField(Vec<(Expr, ReferencePolynomial)>);

impl PulledBackField {
    fn new(
        polynomial: &Polynomial,
        coordinates: &[Symbol],
        map: &AffineMap,
    ) -> Result<Self, FemError> {
        check_limit(
            "coefficient variables",
            polynomial.variables().len() as u64,
            MAX_FIELD_VARIABLES as u64,
        )?;
        check_limit(
            "coefficient terms",
            polynomial.term_count() as u64,
            MAX_FIELD_TERMS as u64,
        )?;
        if !polynomial
            .variables()
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        {
            return Err(FemError::MalformedPolynomial);
        }
        let axes = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                coordinates
                    .iter()
                    .position(|coordinate| symbol == coordinate)
            })
            .collect::<Vec<_>>();
        let parameters = polynomial
            .variables()
            .iter()
            .zip(&axes)
            .filter_map(|(symbol, axis)| axis.is_none().then_some(symbol.clone()))
            .collect::<Vec<_>>();
        let mut physical_monomials = BTreeMap::new();
        let mut fields: BTreeMap<Vec<u32>, ReferencePolynomial> = BTreeMap::new();
        for (powers, coefficient) in polynomial.terms() {
            if powers.len() != axes.len() {
                return Err(FemError::MalformedPolynomial);
            }
            check_limit(
                "coefficient total degree",
                powers.iter().copied().map(u64::from).sum(),
                MAX_FIELD_DEGREE,
            )?;
            check_rational(coefficient)?;
            let mut reference_powers = [0; 2];
            let mut parameter_powers = Vec::with_capacity(parameters.len());
            for (&power, axis) in powers.iter().zip(&axes) {
                if let Some(axis) = axis {
                    reference_powers[*axis] = power;
                } else {
                    parameter_powers.push(power);
                }
            }
            let monomial = physical_monomials
                .entry(reference_powers)
                .or_insert_with(|| map.pull_back_weighted_monomial(reference_powers));
            fields
                .entry(parameter_powers)
                .or_default()
                .add_scaled(monomial, coefficient);
        }
        Ok(Self(
            fields
                .into_iter()
                .map(|(powers, field)| {
                    let parameter = monomial_expression(&parameters, powers);
                    (parameter, field)
                })
                .collect(),
        ))
    }

    fn integrate_product(&self, product: &ReferencePolynomial, moments: &ReferenceMoments) -> Expr {
        Expr::add(self.0.iter().filter_map(|(parameter, coefficient)| {
            let value = product.integral_product(coefficient, moments);
            (!value.is_zero())
                .then(|| Expr::mul([parameter.clone(), Expr::from_normalized_rational(value)]))
        }))
    }
}

#[derive(Default)]
struct ReferencePolynomial(BTreeMap<[usize; 2], BigRational>);

impl ReferencePolynomial {
    fn one() -> Self {
        Self::from_terms([([0, 0], BigRational::one())])
    }

    fn from_terms(terms: impl IntoIterator<Item = ([usize; 2], BigRational)>) -> Self {
        let mut result = Self::default();
        for (powers, value) in terms {
            result.add_term(powers, value);
        }
        result
    }

    fn to_expression(&self, coordinates: &[Symbol]) -> Expr {
        Expr::add(self.0.iter().map(|(powers, coefficient)| {
            let monomial = monomial_expression(coordinates, powers.map(|power| power as u32));
            Expr::mul([
                Expr::from_normalized_rational(coefficient.clone()),
                monomial,
            ])
        }))
    }

    fn add_scaled(&mut self, rhs: &Self, factor: &BigRational) {
        if !factor.is_zero() {
            for (&powers, coefficient) in &rhs.0 {
                self.add_term(powers, factor * coefficient);
            }
        }
    }

    fn multiply(&self, rhs: &Self) -> Self {
        Self::from_terms(self.0.iter().flat_map(|(&[i, j], a)| {
            rhs.0
                .iter()
                .map(move |(&[k, l], b)| ([i + k, j + l], a * b))
        }))
    }

    fn differentiate(&self, axis: usize) -> Self {
        Self::from_terms(self.0.iter().filter_map(|(&powers, coefficient)| {
            let mut result = powers;
            result[axis] = result[axis].checked_sub(1)?;
            Some((result, coefficient * BigInt::from(powers[axis])))
        }))
    }

    fn integral_product(&self, rhs: &Self, moments: &ReferenceMoments) -> BigRational {
        self.0
            .iter()
            .flat_map(|(&[i, j], a)| {
                rhs.0
                    .iter()
                    .map(move |(&[k, l], b)| a * b * &moments.0[i + k][j + l])
            })
            .sum()
    }

    fn add_term(&mut self, powers: [usize; 2], value: BigRational) {
        if !value.is_zero() {
            let slot = self.0.entry(powers).or_default();
            *slot += value;
            if slot.is_zero() {
                self.0.remove(&powers);
            }
        }
    }
}

enum ReferenceCell {
    Interval,
    Triangle,
    Quadrilateral,
}

/// Exact monomial integrals through the coefficient and basis product degrees.
struct ReferenceMoments([[BigRational; MOMENT_COUNT]; MOMENT_COUNT]);

impl ReferenceMoments {
    fn new(cell: ReferenceCell) -> Self {
        let factorial = |n: usize| (1..=n).map(BigInt::from).product::<BigInt>();
        let interval_moment = |p: usize| {
            if p.is_multiple_of(2) {
                BigRational::new(2.into(), (p + 1).into())
            } else {
                BigRational::zero()
            }
        };
        let moment = |p, q| match cell {
            ReferenceCell::Interval => interval_moment(p),
            ReferenceCell::Triangle => {
                BigRational::new(factorial(p) * factorial(q), factorial(p + q + 2))
            }
            ReferenceCell::Quadrilateral => interval_moment(p) * interval_moment(q),
        };
        Self(std::array::from_fn(|p| {
            std::array::from_fn(|q| moment(p, q))
        }))
    }
}

fn segment_basis(axis: usize) -> [ReferencePolynomial; 2] {
    let mut linear = [0; 2];
    linear[axis] = 1;
    [-1, 1].map(|sign| {
        ReferencePolynomial::from_terms([([0, 0], rational(1, 2)), (linear, rational(sign, 2))])
    })
}

fn triangle_barycentric() -> [ReferencePolynomial; 3] {
    [
        ReferencePolynomial::from_terms([
            ([0, 0], rational(1, 1)),
            ([1, 0], rational(-1, 1)),
            ([0, 1], rational(-1, 1)),
        ]),
        ReferencePolynomial::from_terms([([1, 0], BigRational::one())]),
        ReferencePolynomial::from_terms([([0, 1], BigRational::one())]),
    ]
}

fn vertex_shape(barycentric: &ReferencePolynomial) -> ReferencePolynomial {
    let mut shape = ReferencePolynomial::default();
    shape.add_scaled(&barycentric.multiply(barycentric), &rational(2, 1));
    shape.add_scaled(barycentric, &rational(-1, 1));
    shape
}

fn edge_shape(a: &ReferencePolynomial, b: &ReferencePolynomial) -> ReferencePolynomial {
    let mut shape = ReferencePolynomial::default();
    shape.add_scaled(&a.multiply(b), &rational(4, 1));
    shape
}

fn monomial_expression(symbols: &[Symbol], powers: impl IntoIterator<Item = u32>) -> Expr {
    Expr::mul(
        symbols
            .iter()
            .zip(powers)
            .filter(|&(_, power)| power != 0)
            .map(|(symbol, power)| {
                Expr::pow(Expr::symbol(symbol.name()), power)
                    .expect("nonnegative polynomial exponent")
            }),
    )
}

fn check_dimension(quantity: &'static str, expected: usize, actual: usize) -> Result<(), FemError> {
    if expected != actual {
        return Err(FemError::DimensionMismatch {
            quantity,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_rational(value: &BigRational) -> Result<(), FemError> {
    if !value.denom().is_positive() {
        return Err(FemError::InvalidRational);
    }
    check_limit(
        "rational numerator or denominator bits",
        value.numer().bits().max(value.denom().bits()),
        MAX_INPUT_RATIONAL_BITS,
    )
}

fn check_limit(resource: &'static str, used: u64, limit: u64) -> Result<(), FemError> {
    if used > limit {
        return Err(FemError::ResourceLimit { resource, limit });
    }
    Ok(())
}

fn rational(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

#[cfg(test)]
mod tests;
