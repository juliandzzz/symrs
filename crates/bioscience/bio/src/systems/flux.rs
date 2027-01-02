//! Exact rational stoichiometric kernels and support-minimal fluxes.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::SymbolicExprMatrix;
use symrs::math::solving::polyhedra::{
    HPolyhedron, Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, VPolyhedron,
};
use symrs::math::{SymbolicMatrixError, SymbolicMatrixLimits};
use symrs_core::{Cancelled, WorkGuard, check_cancelled};
use symrs_crnt::{CrntError, network::ReactionNetwork};
use thiserror::Error;

/// Allowed sign of a reaction flux, in the orientation of its matrix column.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReactionDirection {
    ForwardOnly,
    Reversible,
}

/// A nonzero, support-minimal feasible flux, represented sparsely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FluxMode(Vec<(usize, BigRational)>);

impl FluxMode {
    /// Nonzero `(reaction_index, flux)` pairs in reaction order. The first
    /// nonzero entry has absolute value one; flux signs are not quotiented out.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (usize, &BigRational)> {
        self.0.iter().map(|(index, flux)| (*index, flux))
    }

    // Singletons were charged up front. A fully reversible support occurs
    // twice; count only the orientation whose last coordinate is positive.
    fn is_new_support(&self, directions: &[ReactionDirection]) -> bool {
        self.0.len() > 1
            && (self.0.last().is_some_and(|(_, x)| x.is_positive())
                || self
                    .0
                    .iter()
                    .any(|&(i, _)| directions[i] == ReactionDirection::ForwardOnly))
    }
}

/// A species-by-reaction matrix with unguarded rational entries.
#[derive(Clone, Debug)]
pub struct Stoichiometry {
    matrix: SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
}

#[derive(Debug, Error)]
pub enum StoichiometryError {
    #[error("stoichiometry requires unguarded rational matrix entries")]
    NonRationalMatrix,
    #[error("expected {expected} reaction directions, received {actual}")]
    DirectionCount { expected: usize, actual: usize },
    #[error("elementary flux search exhausted its budget of {limit} support tests")]
    SupportLimit { limit: usize },
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Cone(#[from] PolyhedronError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Network(#[from] CrntError),
}

impl Stoichiometry {
    /// Uses the supplied unguarded rational matrix, in species-by-reaction order.
    pub fn from_matrix(
        matrix: SymbolicExprMatrix,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, StoichiometryError> {
        if !matrix.domain_conditions().is_empty()
            || matrix
                .iter_stored()
                .any(|(_, _, entry)| entry.as_rational().is_none())
        {
            return Err(StoichiometryError::NonRationalMatrix);
        }
        Ok(Self { matrix, limits })
    }

    /// Uses the CRNT product-minus-reactant matrix, preserving species and
    /// reaction order. A CRNT reversible pair consists of two directed columns.
    /// Opposing directed columns may therefore form a two-reaction mode.
    /// For modes in net reversible coordinates, instead supply one signed
    /// column per reversible reaction via [`Self::from_matrix`].
    pub fn from_network(
        network: &ReactionNetwork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, StoichiometryError> {
        Ok(Self {
            matrix: network.stoichiometric_matrix(limits)?,
            limits,
        })
    }

    /// Column basis of `ker N`, with coordinates in reaction order.
    pub fn flux_kernel(&self) -> Result<Vec<SymbolicExprMatrix>, StoichiometryError> {
        Ok(self.matrix.nullspace_with_limits(self.limits)?)
    }

    /// Column basis of `ker Nᵀ`, with coordinates in species order.
    pub fn conservation_kernel(&self) -> Result<Vec<SymbolicExprMatrix>, StoichiometryError> {
        Ok(self
            .matrix
            .transpose_with_limits(self.limits)?
            .nullspace_with_limits(self.limits)?)
    }

    /// Enumerates all feasible support-minimal flux modes of `Nv=0`.
    ///
    /// A feasible full-support vector on a support of nullity greater than one
    /// can be perturbed in its kernel until it loses a coordinate without
    /// changing signs. Thus modes are precisely full-support vectors on
    /// one-dimensional restricted kernels satisfying the irreversible signs.
    /// Both orientations are returned for fully reversible modes.
    ///
    /// The exact double-description algorithm works in kernel coordinates.
    /// `max_support_tests` covers the singleton supports and each additional
    /// projected support (not both orientations), and bounds the intermediate
    /// ray pool. Exhaustion returns an error, never a partial list. Results
    /// are ordered by support size and then lexicographically by reaction index.
    pub fn elementary_flux_modes(
        &self,
        directions: &[ReactionDirection],
        max_support_tests: usize,
    ) -> Result<Vec<FluxMode>, StoichiometryError> {
        let reaction_count = self.matrix.columns();
        if directions.len() != reaction_count {
            return Err(StoichiometryError::DirectionCount {
                expected: reaction_count,
                actual: directions.len(),
            });
        }
        let mut work = WorkGuard::with_limit(Some(max_support_tests));
        work.charge(reaction_count).map_err(|error| {
            error.into_error(|limit| StoichiometryError::SupportLimit { limit })
        })?;
        if self.matrix.stored_entries() == 0 {
            self.matrix.rank_with_limits(self.limits)?;
            return unit_modes(directions);
        }
        let basis = self.flux_kernel()?;
        if basis.is_empty() {
            return Ok(Vec::new());
        }
        let rank = reaction_count - basis.len();
        let cone = split_cone(&basis, directions, self.limits, max_support_tests)?;
        let mut modes = Vec::new();
        for ray in cone.rays() {
            check_cancelled()?;
            let coordinates = &ray[..basis.len()];
            if coordinates.iter().all(Zero::is_zero) {
                continue;
            }
            let mode = project_mode(&basis, coordinates, reaction_count)?;
            // The DD adjacency test selects a one-dimensional face: on its
            // support S this is exactly rank(N_S) = |S| - 1.
            debug_assert!(mode.0.len() <= rank + 1);
            if mode.is_new_support(directions) {
                work.tick().map_err(|error| {
                    error.into_error(|limit| StoichiometryError::SupportLimit { limit })
                })?;
            }
            modes.push(mode);
        }
        modes.sort_unstable_by(|a, b| {
            a.0.len()
                .cmp(&b.0.len())
                .then_with(|| a.0.iter().map(|t| t.0).cmp(b.0.iter().map(|t| t.0)))
                .then_with(|| b.0.last().cmp(&a.0.last()))
        });
        Ok(modes)
    }
}

fn unit_modes(directions: &[ReactionDirection]) -> Result<Vec<FluxMode>, StoichiometryError> {
    let mut modes = Vec::new();
    for (index, direction) in directions.iter().enumerate() {
        check_cancelled()?;
        modes.push(FluxMode(vec![(index, BigRational::one())]));
        if *direction == ReactionDirection::Reversible {
            modes.push(FluxMode(vec![(index, -BigRational::one())]));
        }
    }
    Ok(modes)
}

// With v = Bx, a reversible coordinate r·x is split into two nonnegative
// parts by |r·x| <= t. At an extreme ray either t = |r·x| or the projection
// is zero (a pure cancellation pair). Thus nonzero rays are exactly the
// conformal circuits. Proportional rows need just one cut or one split.
fn split_cone(
    basis: &[SymbolicExprMatrix],
    directions: &[ReactionDirection],
    matrix_limits: SymbolicMatrixLimits,
    max_support_tests: usize,
) -> Result<VPolyhedron, StoichiometryError> {
    let mut forward = BTreeSet::new();
    let mut reversible = BTreeSet::new();
    for (i, direction) in directions.iter().enumerate() {
        check_cancelled()?;
        let mut row: Vec<_> = basis
            .iter()
            .map(|column| {
                column
                    .get(i, 0)
                    .map(|value| value.as_rational().expect("rational kernel").clone())
                    .unwrap_or_default()
            })
            .collect();
        let Some(first) = row.iter().find(|value| !value.is_zero()) else {
            continue;
        };
        let (scale, normals) = match direction {
            ReactionDirection::ForwardOnly => (-first.abs(), &mut forward),
            ReactionDirection::Reversible => (first.clone(), &mut reversible),
        };
        for value in &mut row {
            *value /= &scale;
        }
        normals.insert(row);
    }
    let split_count = reversible.len();
    let dimension = basis
        .len()
        .checked_add(split_count)
        .ok_or(PolyhedronError::Allocation)?;
    std::alloc::Layout::array::<BigRational>(dimension).map_err(|_| PolyhedronError::Allocation)?;
    let mut inequalities = Vec::new();
    for mut normal in forward {
        check_cancelled()?;
        normal.resize(dimension, BigRational::zero());
        inequalities.push(Halfspace::new(normal, BigRational::zero()));
    }
    for (j, mut normal) in reversible.into_iter().enumerate() {
        check_cancelled()?;
        normal.resize(dimension, BigRational::zero());
        normal[basis.len() + j] = -BigRational::one();
        inequalities.push(Halfspace::new(normal.clone(), BigRational::zero()));
        for value in &mut normal[..basis.len()] {
            *value = -&*value;
        }
        inequalities.push(Halfspace::new(normal, BigRational::zero()));
    }
    // Each support has at most two signs. Reserve another axis per split
    // for the discarded zero projections, plus the homogenizing coordinate.
    let mut limits =
        PolyhedronLimits::unbounded().with_max_operations(matrix_limits.max_scalar_operations);
    if let Some(rows) = max_support_tests
        .checked_mul(2)
        .and_then(|n| n.checked_add(split_count))
        .and_then(|n| n.checked_add(1))
    {
        limits = limits.with_max_rows(rows);
    }
    let cone = HPolyhedron::new(dimension, inequalities, limits)?;
    cone.to_v(limits).map_err(|error| match error {
        PolyhedronError::Cancelled(reason) => reason.into(),
        PolyhedronError::ResourceLimit {
            resource: PolyhedronResource::Rows,
            ..
        } => StoichiometryError::SupportLimit {
            limit: max_support_tests,
        },
        other => other.into(),
    })
}

fn project_mode(
    basis: &[SymbolicExprMatrix],
    coordinates: &[BigRational],
    reaction_count: usize,
) -> Result<FluxMode, StoichiometryError> {
    let mut values = vec![BigRational::zero(); reaction_count];
    for (column, factor) in basis.iter().zip(coordinates) {
        if factor.is_zero() {
            continue;
        }
        for (i, _, value) in column.iter_stored() {
            check_cancelled()?;
            values[i] += factor * value.as_rational().expect("rational kernel");
        }
    }
    let scale = values
        .iter()
        .find(|v| !v.is_zero())
        .expect("independent kernel columns")
        .abs();
    Ok(FluxMode(
        values
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_zero())
            .map(|(i, v)| (i, v / &scale))
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use symrs::Expr;
    use symrs_crnt::network::Reaction;

    use super::*;

    #[test]
    fn long_equal_coordinate_blocks_only_need_their_pair_supports() {
        use ReactionDirection::{ForwardOnly, Reversible};

        // Four constant blocks with a + b = c + d. Their kernel stays
        // three-dimensional as the supports grow beyond a machine word.
        for width in [4usize, 16, 40] {
            let n = 4 * width;
            let mut entries = Vec::new();
            for block in 0..4 {
                let first = block * width;
                entries.push((0, first, Expr::integer(if block < 2 { 1 } else { -1 })));
                for offset in 1..width {
                    let row = block * (width - 1) + offset;
                    entries.push((row, first + offset - 1, Expr::integer(1)));
                    entries.push((row, first + offset, Expr::integer(-1)));
                }
            }
            let matrix = SymbolicExprMatrix::from_triplets(n - 3, n, entries).unwrap();
            let model =
                Stoichiometry::from_matrix(matrix, SymbolicMatrixLimits::default()).unwrap();
            let mut forward = Vec::new();
            let mut signed = Vec::new();
            for left in 0..4 {
                for right in left + 1..4 {
                    let opposite = (left < 2) != (right < 2);
                    for sign in [1, -1] {
                        let first = if opposite { sign } else { -sign };
                        let mode = FluxMode(
                            (0..width)
                                .map(|i| (left * width + i, q(first, 1)))
                                .chain((0..width).map(|i| (right * width + i, q(sign, 1))))
                                .collect(),
                        );
                        if opposite && sign == 1 {
                            forward.push(mode.clone());
                        }
                        signed.push(mode);
                    }
                }
            }
            assert_eq!(
                model
                    .elementary_flux_modes(&vec![ForwardOnly; n], n + 4)
                    .unwrap(),
                forward
            );
            assert_eq!(
                model
                    .elementary_flux_modes(&vec![Reversible; n], n + 6)
                    .unwrap(),
                signed
            );
        }
    }

    #[test]
    fn growing_kernel_and_output_retain_exact_ratios_and_support_budgets() {
        for half in [3usize, 6, 12] {
            let n = 2 * half;
            let entries = (0..n).map(|j| {
                (
                    0,
                    j,
                    if j < half {
                        Expr::rational(1, 2).unwrap()
                    } else {
                        Expr::rational(-1, 3).unwrap()
                    },
                )
            });
            let matrix = SymbolicExprMatrix::from_triplets(1, n, entries).unwrap();
            let model =
                Stoichiometry::from_matrix(matrix, SymbolicMatrixLimits::default()).unwrap();
            let directions = vec![ReactionDirection::ForwardOnly; n];
            let budget = n + half * half;
            let modes = model.elementary_flux_modes(&directions, budget).unwrap();
            assert_eq!(modes.len(), half * half);
            for (i, mode) in modes.iter().enumerate() {
                assert_eq!(mode.0, [(i / half, q(1, 1)), (half + i % half, q(3, 2))]);
            }
            assert!(
                matches!(model.elementary_flux_modes(&directions, budget - 1), Err(StoichiometryError::SupportLimit { limit }) if limit == budget - 1)
            );
        }
    }

    #[test]
    fn intersecting_a_square_cone_does_not_emit_diagonal_combinations() {
        let matrix = integer_matrix(&[[1, 1, -1, -1, 0], [1, -1, 0, 0, -1]]);
        let model = Stoichiometry::from_matrix(matrix, SymbolicMatrixLimits::default()).unwrap();
        let directions = [ReactionDirection::ForwardOnly; 5];
        let modes = model.elementary_flux_modes(&directions, 9).unwrap();
        assert_eq!(
            modes,
            [
                FluxMode(vec![(0, q(1, 1)), (1, q(1, 1)), (2, q(2, 1))]),
                FluxMode(vec![(0, q(1, 1)), (1, q(1, 1)), (3, q(2, 1))]),
                FluxMode(vec![(0, q(1, 1)), (2, q(1, 1)), (4, q(1, 1))]),
                FluxMode(vec![(0, q(1, 1)), (3, q(1, 1)), (4, q(1, 1))]),
            ]
        );
        let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            model.elementary_flux_modes(&directions, usize::MAX)
        });
        assert!(matches!(cancelled, Err(StoichiometryError::Cancelled(_))));
    }

    #[test]
    fn kernels_and_feasible_supports_for_a_rank_two_matrix() {
        let matrix = integer_matrix(&[[1, 0, -2, 2], [0, 1, -3, 3], [-1, -1, 5, -5]]);
        let model =
            Stoichiometry::from_matrix(matrix.clone(), SymbolicMatrixLimits::default()).unwrap();
        let fluxes = model.flux_kernel().unwrap();
        assert_eq!(fluxes.len(), 2);
        for flux in fluxes {
            assert_eq!(matrix.mul(&flux).unwrap().stored_entries(), 0);
        }
        let conserved = model.conservation_kernel().unwrap();
        assert_eq!(conserved, [integer_matrix(&[[1], [1], [1]])]);
        let modes = model
            .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 4], 20)
            .unwrap();
        assert_eq!(
            modes,
            [
                FluxMode(vec![(2, q(1, 1)), (3, q(1, 1))]),
                FluxMode(vec![(0, q(1, 1)), (1, q(3, 2)), (2, q(1, 2))])
            ],
        );
    }

    #[test]
    fn reversible_signs_are_preserved_and_infeasible_orientations_are_removed() {
        let matrix = integer_matrix(&[[2, 3, 0]]);
        let model = Stoichiometry::from_matrix(matrix, SymbolicMatrixLimits::default()).unwrap();
        use ReactionDirection::{ForwardOnly, Reversible};
        assert_eq!(
            model
                .elementary_flux_modes(&[ForwardOnly, ForwardOnly, Reversible], 6)
                .unwrap(),
            [FluxMode(vec![(2, q(1, 1))]), FluxMode(vec![(2, q(-1, 1))]),]
        );
        let mixed = model
            .elementary_flux_modes(&[ForwardOnly, Reversible, Reversible], 6)
            .unwrap();
        assert_eq!(mixed.len(), 3);
        assert_eq!(
            mixed[2].terms().collect::<Vec<_>>(),
            [(0, &q(1, 1)), (1, &q(-2, 3))]
        );
        let reversible = model.elementary_flux_modes(&[Reversible; 3], 6).unwrap();
        assert_eq!(reversible.len(), 4);
        assert!(reversible.contains(&FluxMode(vec![(0, q(-1, 1)), (1, q(2, 3))])));
    }

    #[test]
    fn crnt_cycle_preserves_input_order_and_conserves_one_total() {
        let network = ReactionNetwork::new([
            Reaction::parse("A -> B", Expr::integer(1)).unwrap(),
            Reaction::parse("B -> A", Expr::integer(1)).unwrap(),
            Reaction::parse("B -> C", Expr::integer(1)).unwrap(),
            Reaction::parse("C -> A", Expr::integer(1)).unwrap(),
        ])
        .unwrap();
        let model = Stoichiometry::from_network(&network, SymbolicMatrixLimits::default()).unwrap();
        assert_eq!(
            model.conservation_kernel().unwrap(),
            [integer_matrix(&[[1], [1], [1]])]
        );
        let modes = model
            .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 4], 14)
            .unwrap();
        assert_eq!(
            modes,
            [
                FluxMode(vec![(0, q(1, 1)), (1, q(1, 1))]),
                FluxMode(vec![(0, q(1, 1)), (2, q(1, 1)), (3, q(1, 1))]),
            ]
        );
    }

    #[test]
    fn rank_zero_still_has_unit_modes_but_no_reactions_means_no_modes() {
        let limits = SymbolicMatrixLimits::default();
        let unconstrained =
            Stoichiometry::from_matrix(SymbolicExprMatrix::zeros(0, 2).unwrap(), limits).unwrap();
        assert_eq!(
            unconstrained
                .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 2], 2)
                .unwrap(),
            [FluxMode(vec![(0, q(1, 1))]), FluxMode(vec![(1, q(1, 1))]),]
        );
        let no_fluxes =
            Stoichiometry::from_matrix(SymbolicExprMatrix::zeros(3, 0).unwrap(), limits).unwrap();
        assert!(no_fluxes.elementary_flux_modes(&[], 0).unwrap().is_empty());
        assert_eq!(no_fluxes.conservation_kernel().unwrap().len(), 3);
    }

    #[test]
    fn unsupported_domains_and_incomplete_searches_are_errors() {
        let limits = SymbolicMatrixLimits::default();
        let x = Expr::symbol("x");
        let conditionally_one = x.clone() * Expr::pow(x.clone(), -1).unwrap();
        for value in [x, conditionally_one] {
            let matrix = SymbolicExprMatrix::from_rows(vec![vec![value]]).unwrap();
            assert!(matches!(
                Stoichiometry::from_matrix(matrix, limits),
                Err(StoichiometryError::NonRationalMatrix)
            ));
        }
        let model = Stoichiometry::from_matrix(integer_matrix(&[[0, 1, -1]]), limits).unwrap();
        assert!(matches!(
            model.elementary_flux_modes(&[ReactionDirection::ForwardOnly; 3], 2),
            Err(StoichiometryError::SupportLimit { limit: 2 })
        ));
        assert!(matches!(
            model.elementary_flux_modes(&[], 10),
            Err(StoichiometryError::DirectionCount {
                expected: 3,
                actual: 0
            })
        ));
    }

    fn integer_matrix<const R: usize, const C: usize>(
        entries: &[[i32; C]; R],
    ) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            entries
                .iter()
                .map(|row| row.iter().copied().map(Expr::integer).collect())
                .collect(),
        )
        .unwrap()
    }

    fn q(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
