use std::collections::{BTreeSet, HashMap};

use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use crate::graph::{FeynmanGraph, GraphIbpError};
use crate::ibp::{IntegralFamily, IntegralId, Propagator, ScalarProduct};

/// Failure to construct a Baikov representation or restrict its coordinates.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BaikovError {
    /// A cut bit is not one of the independent base coordinates.
    #[error("sector {sector:#x} is not a mask over {coordinate_count} base coordinates")]
    UnsupportedSector {
        sector: u64,
        coordinate_count: usize,
    },
    /// The explicit order is not a permutation of all family loop indices.
    #[error("loop order must be a permutation of 0..{loop_count}")]
    InvalidLoopOrder { loop_count: usize },
    /// Additional dependent propagators are not exposed as family coordinate forms.
    #[error("loop-by-loop Baikov representation requires every propagator to be a base line")]
    NonBasePropagators,
    #[error(transparent)]
    Graph(#[from] GraphIbpError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
}

/// The standard Baikov representation in the independent base denominators.
///
/// Its algebraic measure is `|J| B^b G^g dz`, where `B` is the full Gram
/// determinant and `G` is the external Gram determinant. Angular constants,
/// phases, integration contours and propagator powers are not included. The
/// measure formula applies at nondegenerate external Gram kinematics.
#[derive(Clone, Debug)]
pub struct BaikovRepresentation {
    family: IntegralFamily,
    coordinates: Vec<Symbol>,
    polynomial: RationalFunction,
    external_gram: RationalFunction,
    inverse_jacobian: RationalFunction,
    polynomial_exponent: Expr,
    external_gram_exponent: Expr,
}

/// Restriction of the standard Gram polynomial to the coordinate subspace
/// selected by a sector. This is not a residue for higher propagator powers.
#[derive(Clone, Debug)]
pub struct MaximalCut {
    sector: u64,
    polynomial: RationalFunction,
    active_coordinates: Vec<Symbol>,
    remaining_coordinates: Vec<Symbol>,
    scaleless: bool,
}

/// Ordered one-loop Gram projections in propagator and supplementary ISP coordinates.
///
/// Multiply the stage powers and the absolute inverse Jacobian to obtain the
/// algebraic measure. As in the standard representation, angular constants,
/// phases and integration contours are not included. Nonzero stage Grams are
/// required for the formula; their exact values are returned even when zero.
#[derive(Clone, Debug)]
pub struct LoopByLoopRepresentation {
    coordinates: Vec<Symbol>,
    propagator_lines: Vec<usize>,
    isps: Vec<LoopByLoopIsp>,
    stages: Vec<LoopByLoopStage>,
    inverse_jacobian: RationalFunction,
}

/// A supplementary coordinate `l_loop_index . direction`.
#[derive(Clone, Debug)]
pub struct LoopByLoopIsp {
    loop_index: usize,
    direction: Vec<RationalFunction>,
}

/// One projection of `l` against a basis of `e` still-available directions.
/// Its algebraic factor is `B^((d-e-2)/2) G^((e+1-d)/2)`.
#[derive(Clone, Debug)]
pub struct LoopByLoopStage {
    loop_index: usize,
    directions: Vec<Vec<RationalFunction>>,
    polynomial: RationalFunction,
    gram: RationalFunction,
    polynomial_exponent: Expr,
    gram_exponent: Expr,
}

impl BaikovRepresentation {
    /// Constructs the exact Gram determinants and affine change of coordinates.
    pub fn from_family(family: &IntegralFamily) -> Result<Self, BaikovError> {
        let space = MomentumSpace::new(family);
        let (inverse, shifts) = space.scalar_product_expansions(family);
        let mut reserved = kinematic_symbols(family, &inverse, &shifts);
        let coordinates = coordinate_symbols("z", inverse.len(), &mut reserved);
        let variables: Vec<_> = coordinates
            .iter()
            .cloned()
            .map(RationalFunction::variable)
            .collect();
        let products = inverse
            .iter()
            .zip(shifts)
            .map(|(row, shift)| affine_value(shift, row, &variables))
            .collect::<Result<Vec<_>, _>>()?;
        let polynomial = determinant(space.momenta, |first, second| {
            if first < space.loops || second < space.loops {
                &products[space.slot(first, second)]
            } else {
                family.external_product(first - space.loops, second - space.loops)
            }
        })?;
        let external_count = family.external_count();
        let external_gram = determinant(external_count, |first, second| {
            family.external_product(first, second)
        })?;
        let inverse_jacobian = RationalFunctionMatrix::from_rows(inverse)?.determinant()?;
        let dimension = family.dimension();
        let loops = i64::try_from(space.loops).expect("bounded family loop count");
        let external = i64::try_from(external_count).expect("bounded family external count");
        Ok(Self {
            family: family.clone(),
            coordinates,
            polynomial,
            external_gram,
            inverse_jacobian,
            polynomial_exponent: half_shift(&dimension, 1, -external - loops - 1),
            external_gram_exponent: half_shift(&dimension, -1, external + 1),
        })
    }

    /// Routes a graph via its IBP family. A scaleless graph returns `None`.
    pub fn from_graph(
        graph: &FeynmanGraph,
        gram: Vec<Vec<Expr>>,
        completion: Vec<Propagator>,
        dimension: Symbol,
    ) -> Result<Option<Self>, BaikovError> {
        graph
            .to_ibp_family(gram, completion, dimension)?
            .as_ref()
            .map(Self::from_family)
            .transpose()
    }

    /// Independent coordinates, in family base-line order.
    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    /// The determinant `B = Gram(l_1, ..., l_L, p_1, ..., p_E)`.
    pub fn polynomial(&self) -> &RationalFunction {
        &self.polynomial
    }

    /// The determinant `G = Gram(p_1, ..., p_E)`, equal to one for `E = 0`.
    pub fn external_gram(&self) -> &RationalFunction {
        &self.external_gram
    }

    /// Signed `det(∂x/∂z)` for loop-loop products in upper-triangular order,
    /// followed by loop-external products in loop-major order.
    pub fn inverse_jacobian(&self) -> &RationalFunction {
        &self.inverse_jacobian
    }

    /// The exponent `(d-L-E-1)/2` of `B`.
    pub fn polynomial_exponent(&self) -> &Expr {
        &self.polynomial_exponent
    }

    /// The exponent `(E+1-d)/2` of `G`.
    pub fn external_gram_exponent(&self) -> &Expr {
        &self.external_gram_exponent
    }

    /// Sets each base coordinate selected by `sector` to zero, in line-bit order.
    /// Dependent non-base lines cannot be cut by coordinate restriction.
    pub fn maximal_cut(&self, sector: u64) -> Result<MaximalCut, BaikovError> {
        let coordinate_count = self.coordinates.len();
        if coordinate_count < u64::BITS as usize && sector >> coordinate_count != 0 {
            return Err(BaikovError::UnsupportedSector {
                sector,
                coordinate_count,
            });
        }
        let (active_coordinates, remaining_coordinates): (Vec<_>, Vec<_>) = self
            .coordinates
            .iter()
            .cloned()
            .enumerate()
            .partition(|(line, _)| sector & (1_u64 << line) != 0);
        let replacements = active_coordinates
            .iter()
            .map(|(_, symbol)| (symbol.clone(), RationalFunction::zero()))
            .collect::<HashMap<_, _>>();
        let target = IntegralId::new(
            (0..self.family.line_count())
                .map(|line| i32::from(sector & (1_u64 << line) != 0))
                .collect(),
        );
        Ok(MaximalCut {
            sector,
            polynomial: self.polynomial.substitute(&replacements)?,
            active_coordinates: active_coordinates
                .into_iter()
                .map(|(_, symbol)| symbol)
                .collect(),
            remaining_coordinates: remaining_coordinates
                .into_iter()
                .map(|(_, symbol)| symbol)
                .collect(),
            scaleless: self.family.is_zero_sector(&target),
        })
    }

    /// Builds the loop-by-loop measure for the same family.
    pub fn loop_by_loop(
        &self,
        order: Option<&[usize]>,
    ) -> Result<LoopByLoopRepresentation, BaikovError> {
        LoopByLoopRepresentation::from_family(&self.family, order)
    }
}

impl MaximalCut {
    /// Original sector bit mask.
    pub fn sector(&self) -> u64 {
        self.sector
    }

    /// The exact restricted Gram polynomial, including for scaleless sectors.
    pub fn polynomial(&self) -> &RationalFunction {
        &self.polynomial
    }

    /// Coordinates set to zero, in family line order.
    pub fn active_coordinates(&self) -> &[Symbol] {
        &self.active_coordinates
    }

    /// Uncut coordinates, even those absent from the restricted polynomial.
    pub fn remaining_coordinates(&self) -> &[Symbol] {
        &self.remaining_coordinates
    }

    /// Whether the family marks this sector as scaleless.
    pub fn is_scaleless(&self) -> bool {
        self.scaleless
    }

    /// Whether the restricted Gram polynomial is identically zero.
    pub fn is_identically_zero(&self) -> bool {
        self.polynomial.is_zero()
    }

    /// Whether either the family sector or the cut polynomial vanishes.
    pub fn is_zero(&self) -> bool {
        self.is_scaleless() || self.is_identically_zero()
    }
}

impl LoopByLoopRepresentation {
    /// Builds the projection directly without computing the full standard Gram.
    /// Supplementary ISPs complete the reduced coordinate system; arbitrary
    /// numerator insertions outside the chosen projections are not represented.
    ///
    /// `order` is a permutation of zero-based family loop indices, innermost
    /// first. With `None`, the next loop minimizes the current projection rank
    /// (ties by family index). This greedy rule is not a global optimization.
    pub fn from_family(
        family: &IntegralFamily,
        order: Option<&[usize]>,
    ) -> Result<Self, BaikovError> {
        if family.line_count() > family.base_line_count() {
            return Err(BaikovError::NonBasePropagators);
        }
        let space = MomentumSpace::new(family);
        if let Some(order) = order {
            validate_order(order, space.loops)?;
        }
        let (inverse, shifts) = space.scalar_product_expansions(family);
        let mut reserved = kinematic_symbols(family, &inverse, &shifts);
        let base_coordinates = coordinate_symbols("z", inverse.len(), &mut reserved);
        let forward = RationalFunctionMatrix::from_rows(inverse)?.inverse()?;
        let propagator_lines: Vec<_> = (0..family.base_line_count())
            .filter(|&line| !family.is_scalar_product_line(line))
            .collect();
        let propagators = propagator_lines
            .iter()
            .map(|&line| {
                let start = line * shifts.len();
                let row = forward.entries()[start..start + shifts.len()].to_vec();
                let constant = affine_value(RationalFunction::zero(), &row, &shifts)?.neg();
                Ok(Affine { row, constant })
            })
            .collect::<Result<Vec<_>, RationalFunctionError>>()?;
        let plan = ProjectionPlan::new(&space, family, &propagators, order)?;
        let coordinates = propagator_lines
            .iter()
            .map(|&line| base_coordinates[line].clone())
            .collect();
        plan.into_representation(
            &space,
            family.dimension(),
            propagator_lines,
            coordinates,
            propagators,
            reserved,
        )
    }

    /// Coordinates in propagator line order, then supplementary ISP order.
    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    /// Family line indices corresponding to the initial propagator coordinates.
    pub fn propagator_lines(&self) -> &[usize] {
        &self.propagator_lines
    }

    /// Definitions of the supplementary coordinates after the propagators.
    pub fn isps(&self) -> &[LoopByLoopIsp] {
        &self.isps
    }

    /// The projections, in order from innermost to outermost.
    pub fn stages(&self) -> &[LoopByLoopStage] {
        &self.stages
    }

    /// Signed `det(∂x/∂z)` with `x` the stage scalar products in projection
    /// order: each loop square followed by its products with the stage directions.
    pub fn inverse_jacobian(&self) -> &RationalFunction {
        &self.inverse_jacobian
    }
}

impl LoopByLoopIsp {
    /// Zero-based family index of the loop projected by this product.
    pub fn loop_index(&self) -> usize {
        self.loop_index
    }

    /// Momentum coefficients in family loop order followed by external order.
    pub fn direction(&self) -> &[RationalFunction] {
        &self.direction
    }
}

impl LoopByLoopStage {
    /// Zero-based family index of the projected loop.
    pub fn loop_index(&self) -> usize {
        self.loop_index
    }

    /// Basis vectors in family loop order followed by external order.
    pub fn directions(&self) -> &[Vec<RationalFunction>] {
        &self.directions
    }

    /// The numerator determinant `B = Gram(l, directions...)`.
    pub fn polynomial(&self) -> &RationalFunction {
        &self.polynomial
    }

    /// The denominator determinant `G = Gram(directions...)`.
    pub fn gram(&self) -> &RationalFunction {
        &self.gram
    }

    /// The exponent `(d-e-2)/2` of `B`.
    pub fn polynomial_exponent(&self) -> &Expr {
        &self.polynomial_exponent
    }

    /// The signed exponent `(e+1-d)/2` of `G`.
    pub fn gram_exponent(&self) -> &Expr {
        &self.gram_exponent
    }
}

fn determinant<'a>(
    size: usize,
    entry: impl Fn(usize, usize) -> &'a RationalFunction,
) -> Result<RationalFunction, RationalFunctionMatrixError> {
    let entries = (0..size)
        .flat_map(|row| (0..size).map(move |column| (row, column)))
        .map(|(row, column)| entry(row, column).clone())
        .collect();
    RationalFunctionMatrix::new(size, size, entries)?.determinant()
}

fn half_shift(dimension: &Symbol, sign: i64, shift: i64) -> Expr {
    Expr::mul([
        Expr::rational(1, 2).expect("two is nonzero"),
        Expr::add([
            Expr::mul([Expr::integer(sign), Expr::symbol(dimension.name())]),
            Expr::integer(shift),
        ]),
    ])
}

fn kinematic_symbols(
    family: &IntegralFamily,
    inverse: &[Vec<RationalFunction>],
    shifts: &[RationalFunction],
) -> BTreeSet<Symbol> {
    let count = family.external_count();
    let external = (0..count)
        .flat_map(|first| (0..=first).map(move |second| family.external_product(first, second)));
    inverse
        .iter()
        .flatten()
        .chain(shifts)
        .chain(external)
        .flat_map(|value| {
            value
                .numerator()
                .variables()
                .iter()
                .chain(value.denominator().variables())
        })
        .cloned()
        .chain(std::iter::once(family.dimension()))
        .collect()
}

fn coordinate_symbols(prefix: &str, count: usize, reserved: &mut BTreeSet<Symbol>) -> Vec<Symbol> {
    (1..=count)
        .map(|index| {
            let mut name = format!("{prefix}{index}");
            loop {
                let symbol = Symbol::new(&name);
                if reserved.insert(symbol.clone()) {
                    return symbol;
                }
                name.push('_');
            }
        })
        .collect()
}

fn validate_order(order: &[usize], loop_count: usize) -> Result<(), BaikovError> {
    let mut seen = vec![false; loop_count];
    if order.len() != loop_count
        || order
            .iter()
            .any(|&index| index >= loop_count || std::mem::replace(&mut seen[index], true))
    {
        return Err(BaikovError::InvalidLoopOrder { loop_count });
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Affine {
    row: Vec<RationalFunction>,
    constant: RationalFunction,
}

fn affine_value(
    constant: RationalFunction,
    row: &[RationalFunction],
    values: &[RationalFunction],
) -> Result<RationalFunction, RationalFunctionError> {
    row.iter()
        .zip(values)
        .filter(|(coefficient, _)| !coefficient.is_zero())
        .try_fold(constant, |sum, (coefficient, value)| {
            sum.add(&coefficient.mul(value)?)
        })
}

struct MomentumSpace {
    loops: usize,
    momenta: usize,
    pairs: Vec<(usize, usize)>,
    slots: Vec<Vec<usize>>,
}

impl MomentumSpace {
    fn new(family: &IntegralFamily) -> Self {
        let loops = family.loop_count();
        let momenta = loops + family.external_count();
        let pairs = (0..loops)
            .flat_map(|first| (first..loops).map(move |second| (first, second)))
            .chain((0..loops).flat_map(|first| (loops..momenta).map(move |second| (first, second))))
            .collect::<Vec<_>>();
        let mut slots = vec![vec![usize::MAX; momenta]; loops];
        for (slot, &(first, second)) in pairs.iter().enumerate() {
            slots[first][second] = slot;
        }
        Self {
            loops,
            momenta,
            pairs,
            slots,
        }
    }

    fn slot(&self, first: usize, second: usize) -> usize {
        self.slots[first.min(second)][first.max(second)]
    }

    fn projection(
        &self,
        loop_index: usize,
        pivot: usize,
        direction: &[RationalFunction],
    ) -> PivotRow {
        let mut row = vec![RationalFunction::zero(); self.pairs.len()];
        for (index, coefficient) in direction.iter().enumerate() {
            row[self.slot(loop_index, index)] = coefficient.clone();
        }
        PivotRow {
            pivot: self.slot(loop_index, pivot),
            row,
        }
    }

    fn scalar_product_expansions(
        &self,
        family: &IntegralFamily,
    ) -> (Vec<Vec<RationalFunction>>, Vec<RationalFunction>) {
        self.pairs
            .iter()
            .map(|&(first, second)| {
                let product = if second < self.loops {
                    ScalarProduct::loop_loop(first, second)
                } else {
                    ScalarProduct::loop_external(first, second - self.loops)
                };
                family.scalar_product_expansion(product)
            })
            .unzip()
    }

    fn gram_entry(
        &self,
        family: &IntegralFamily,
        left: &[RationalFunction],
        right: &[RationalFunction],
    ) -> Result<Affine, RationalFunctionError> {
        let mut row = vec![RationalFunction::zero(); self.pairs.len()];
        let mut constant = RationalFunction::zero();
        for (first, a) in left.iter().enumerate().filter(|(_, a)| !a.is_zero()) {
            for (second, b) in right.iter().enumerate().filter(|(_, b)| !b.is_zero()) {
                let coefficient = a.mul(b)?;
                if first < self.loops || second < self.loops {
                    let slot = self.slot(first, second);
                    row[slot] = row[slot].add(&coefficient)?;
                } else {
                    constant =
                        constant.add(&coefficient.mul(
                            family.external_product(first - self.loops, second - self.loops),
                        )?)?;
                }
            }
        }
        Ok(Affine { row, constant })
    }
}

struct ProjectionPlan {
    stages: Vec<PlannedStage>,
}

struct PlannedStage {
    loop_index: usize,
    projections: Vec<PivotRow>,
    directions: Vec<Vec<RationalFunction>>,
    gram: Vec<Vec<Affine>>,
}

impl ProjectionPlan {
    fn new(
        space: &MomentumSpace,
        family: &IntegralFamily,
        propagators: &[Affine],
        order: Option<&[usize]>,
    ) -> Result<Self, BaikovError> {
        let mut required = propagators.to_vec();
        let mut remaining = vec![true; space.loops];
        let mut stages = Vec::with_capacity(space.loops);
        for step in 0..space.loops {
            let (loop_index, directions, companion_slots) = if let Some(order) = order {
                let index = order[step];
                let (directions, slots) = Self::span(space, &required, &remaining, index)?;
                (index, directions, slots)
            } else {
                let mut candidates = remaining
                    .iter()
                    .enumerate()
                    .filter(|&(_, &pending)| pending)
                    .map(|(index, _)| {
                        let (directions, slots) = Self::span(space, &required, &remaining, index)?;
                        Ok((index, directions, slots))
                    })
                    .collect::<Result<Vec<_>, RationalFunctionError>>()?;
                let (best, _) = candidates
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (index, directions, _))| (directions.rows.len(), *index))
                    .expect("one candidate per unprojected loop");
                candidates.swap_remove(best)
            };
            remaining[loop_index] = false;
            let stage = PlannedStage::new(space, family, loop_index, directions, &companion_slots)?;
            // All entries in this Gram will be needed by the enclosing loops.
            required.extend(
                stage
                    .gram
                    .iter()
                    .enumerate()
                    .flat_map(|(i, row)| row[..=i].iter())
                    .cloned(),
            );
            stages.push(stage);
        }
        Ok(Self { stages })
    }

    fn span(
        space: &MomentumSpace,
        required: &[Affine],
        remaining: &[bool],
        loop_index: usize,
    ) -> Result<(RowBasis, Vec<usize>), RationalFunctionError> {
        let companions: Vec<_> = (0..space.momenta)
            .filter(|&index| index != loop_index && (index >= space.loops || remaining[index]))
            .collect();
        let mut directions = RowBasis::default();
        for form in required {
            let row = companions
                .iter()
                .map(|&index| form.row[space.slot(loop_index, index)].clone())
                .collect();
            directions.insert(row)?;
        }
        Ok((directions, companions))
    }

    fn into_representation(
        self,
        space: &MomentumSpace,
        dimension: Symbol,
        propagator_lines: Vec<usize>,
        mut coordinates: Vec<Symbol>,
        propagators: Vec<Affine>,
        mut reserved: BTreeSet<Symbol>,
    ) -> Result<LoopByLoopRepresentation, BaikovError> {
        let projections: Vec<_> = self
            .stages
            .iter()
            .flat_map(|stage| &stage.projections)
            .collect();
        let (isps, matrix, shifts) = self.complete_coordinates(space, &projections, propagators)?;
        coordinates.extend(coordinate_symbols("u", isps.len(), &mut reserved));
        let rhs = coordinates
            .iter()
            .cloned()
            .zip(shifts)
            .map(|(z, shift)| RationalFunction::variable(z).sub(&shift))
            .collect::<Result<_, _>>()?;
        let rhs = RationalFunctionMatrix::new(coordinates.len(), 1, rhs)?;
        let values = matrix.solve(&rhs)?;
        let inverse_jacobian = matrix.determinant()?.reciprocal()?;
        let mut offset = 0;
        let stages = self
            .stages
            .iter()
            .map(|stage| {
                let count = stage.projections.len();
                let stage_values = &values.entries()[offset..offset + count];
                offset += count;
                stage.evaluate(&dimension, &projections, values.entries(), stage_values)
            })
            .collect::<Result<_, _>>()?;
        Ok(LoopByLoopRepresentation {
            coordinates,
            propagator_lines,
            isps,
            stages,
            inverse_jacobian,
        })
    }

    fn complete_coordinates(
        &self,
        space: &MomentumSpace,
        projections: &[&PivotRow],
        propagators: Vec<Affine>,
    ) -> Result<
        (
            Vec<LoopByLoopIsp>,
            RationalFunctionMatrix,
            Vec<RationalFunction>,
        ),
        BaikovError,
    > {
        let mut basis = RowBasis::default();
        let mut rows = Vec::with_capacity(projections.len());
        let mut shifts = Vec::with_capacity(projections.len());
        for form in propagators {
            let row = projection_coefficients(form.row, projections)?;
            let independent = basis.insert(row.clone())?;
            assert!(independent, "base propagators are independent");
            rows.push(row);
            shifts.push(form.constant);
        }
        let mut isps = Vec::new();
        for (index, (loop_index, direction)) in self
            .stages
            .iter()
            .flat_map(|stage| {
                std::iter::once(unit_vector(space.momenta, stage.loop_index))
                    .chain(stage.directions.iter().cloned())
                    .map(move |direction| (stage.loop_index, direction))
            })
            .enumerate()
        {
            let row = unit_vector(projections.len(), index);
            if basis.insert(row.clone())? {
                rows.push(row);
                shifts.push(RationalFunction::zero());
                isps.push(LoopByLoopIsp {
                    loop_index,
                    direction,
                });
            }
        }
        Ok((isps, RationalFunctionMatrix::from_rows(rows)?, shifts))
    }
}

impl PlannedStage {
    fn new(
        space: &MomentumSpace,
        family: &IntegralFamily,
        loop_index: usize,
        basis: RowBasis,
        companions: &[usize],
    ) -> Result<Self, RationalFunctionError> {
        let square = unit_vector(space.momenta, loop_index);
        let mut projections = vec![space.projection(loop_index, loop_index, &square)];
        let mut directions = Vec::new();
        for basis_row in basis.rows {
            let mut direction = vec![RationalFunction::zero(); space.momenta];
            for (&index, coefficient) in companions.iter().zip(basis_row.row) {
                direction[index] = coefficient;
            }
            projections.push(space.projection(loop_index, companions[basis_row.pivot], &direction));
            directions.push(direction);
        }
        let gram = directions
            .iter()
            .map(|left| {
                directions
                    .iter()
                    .map(|right| space.gram_entry(family, left, right))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            loop_index,
            projections,
            directions,
            gram,
        })
    }

    fn evaluate(
        &self,
        dimension: &Symbol,
        projections: &[&PivotRow],
        values: &[RationalFunction],
        stage_values: &[RationalFunction],
    ) -> Result<LoopByLoopStage, BaikovError> {
        let gram = self
            .gram
            .iter()
            .map(|row| {
                row.iter()
                    .map(|form| {
                        let row = projection_coefficients(form.row.clone(), projections)?;
                        affine_value(form.constant.clone(), &row, values)
                    })
                    .collect()
            })
            .collect::<Result<Vec<Vec<_>>, _>>()?;
        let count = self.directions.len();
        let polynomial = determinant(count + 1, |first, second| match (first, second) {
            (0, _) => &stage_values[second],
            (_, 0) => &stage_values[first],
            _ => &gram[first - 1][second - 1],
        })?;
        let gram = determinant(count, |first, second| &gram[first][second])?;
        let external = i64::try_from(count).expect("bounded stage direction count");
        Ok(LoopByLoopStage {
            loop_index: self.loop_index,
            directions: self.directions.clone(),
            polynomial,
            gram,
            polynomial_exponent: half_shift(dimension, 1, -external - 2),
            gram_exponent: half_shift(dimension, -1, external + 1),
        })
    }
}

fn projection_coefficients(
    mut row: Vec<RationalFunction>,
    projections: &[&PivotRow],
) -> Result<Vec<RationalFunction>, RationalFunctionError> {
    let coefficients = projections
        .iter()
        .map(|projection| projection.eliminate(&mut row))
        .collect::<Result<_, _>>()?;
    assert!(
        row.iter().all(RationalFunction::is_zero),
        "projection spans every required form"
    );
    Ok(coefficients)
}

fn unit_vector(width: usize, index: usize) -> Vec<RationalFunction> {
    let mut row = vec![RationalFunction::zero(); width];
    row[index] = RationalFunction::one();
    row
}

// In insertion order, each normalized row vanishes at all earlier pivots.
#[derive(Default)]
struct RowBasis {
    rows: Vec<PivotRow>,
}

struct PivotRow {
    pivot: usize,
    row: Vec<RationalFunction>,
}

impl RowBasis {
    fn insert(&mut self, mut row: Vec<RationalFunction>) -> Result<bool, RationalFunctionError> {
        for pivot in &self.rows {
            pivot.eliminate(&mut row)?;
        }
        let Some(pivot) = row.iter().position(|entry| !entry.is_zero()) else {
            return Ok(false);
        };
        let scale = row[pivot].clone();
        for entry in row.iter_mut().filter(|entry| !entry.is_zero()) {
            *entry = entry.div(&scale)?;
        }
        self.rows.push(PivotRow { pivot, row });
        Ok(true)
    }
}

impl PivotRow {
    fn eliminate(
        &self,
        row: &mut [RationalFunction],
    ) -> Result<RationalFunction, RationalFunctionError> {
        let coefficient = row[self.pivot].clone();
        if !coefficient.is_zero() {
            for (value, basis) in row
                .iter_mut()
                .zip(&self.row)
                .filter(|(_, basis)| !basis.is_zero())
            {
                *value = value.sub(&coefficient.mul(basis)?)?;
            }
        }
        Ok(coefficient)
    }
}
