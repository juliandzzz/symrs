//! Exact Ocneanu tube algebra in the orthonormal fusion-path basis.

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::Range;

use symrs::Expr;

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};
use crate::topological_order::fusion::{
    FusionCategory, FusionRing, expr_conj, expr_simplify, expr_zero_status,
};

/// The tube `a ⊗ b → b ⊗ c` factoring through simple object `d`.
///
/// The annular boundaries are `a` and `c`; `b` is the wrapping line. The basis
/// map is the projection onto `d` followed by the inclusion of that summand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TubeBasisElement {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
}

impl TubeBasisElement {
    /// Whether both vertices are in range and have fusion multiplicity one.
    pub fn is_admissible(self, ring: &FusionRing) -> bool {
        let Self { a, b, c, d } = self;
        [a, b, c, d].into_iter().all(|index| index < ring.rank())
            && ring.n(a, b, d) == 1
            && ring.n(b, c, d) == 1
    }
}

type StructureConstants = Box<[(usize, Expr)]>;

/// Tube algebra of a verified unitary fusion category with its canonical
/// positive spherical structure. Products are stored in the ordered tube basis.
#[derive(Debug, Clone)]
pub struct TubeAlgebra {
    category: FusionCategory,
    basis: Vec<TubeBasisElement>,
    products: Vec<Vec<StructureConstants>>,
}

impl TubeAlgebra {
    /// Builds the tube algebra under the default topological-order limits.
    ///
    /// # Errors
    /// See [`Self::with_limits`].
    pub fn new(category: &FusionCategory) -> Result<Self> {
        Self::with_limits(category, TopologicalOrderLimits::default())
    }

    /// Builds the tube algebra after certifying pentagon, unitarity and duality.
    ///
    /// # Errors
    /// Returns an error if rank or tube dimension exceeds its limit, the
    /// associator is not verified, or exact scalar arithmetic cannot certify
    /// the support of a structure constant.
    pub fn with_limits(category: &FusionCategory, limits: TopologicalOrderLimits) -> Result<Self> {
        if category.ring().rank() > limits.max_rank {
            return Err(TopologicalOrderError::LimitExceeded {
                resource: "max_rank",
                limit: limits.max_rank,
            });
        }
        let basis = enumerate_basis(category.ring(), limits.max_tube_dim)?;
        verify_unitary_fusion(category)?;
        let products = basis
            .iter()
            .map(|&left| {
                basis
                    .iter()
                    .map(|&right| structure_constants(category, &basis, left, right))
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            category: category.clone(),
            basis,
            products,
        })
    }

    /// The input category and its verified associator.
    pub fn category(&self) -> &FusionCategory {
        &self.category
    }

    /// The basis, ordered lexicographically by `(a, b, c, d)`.
    pub fn basis(&self) -> &[TubeBasisElement] {
        &self.basis
    }

    /// The vector-space dimension of the tube algebra.
    pub fn dim(&self) -> usize {
        self.basis.len()
    }

    /// The basis index of a tube, or `None` if it is not admissible.
    pub fn basis_index(&self, tube: TubeBasisElement) -> Option<usize> {
        self.basis.binary_search(&tube).ok()
    }

    /// Sparse product of basis tubes `i` and `j`, in increasing output index.
    /// The outgoing boundary of `i` is glued to the incoming boundary of `j`.
    ///
    /// # Panics
    /// Panics if either index is outside `0..self.dim()`.
    pub fn multiply(&self, i: usize, j: usize) -> Vec<(usize, Expr)> {
        self.product(i, j).to_vec()
    }

    /// Dense coordinates of the product of two elements in the tube basis.
    ///
    /// # Errors
    /// Returns an error if either input has the wrong number of coordinates.
    pub fn multiply_vectors(&self, left: &[Expr], right: &[Expr]) -> Result<Vec<Expr>> {
        self.check_coordinates(left)?;
        self.check_coordinates(right)?;
        let mut output = vec![Expr::integer(0); self.dim()];
        for (i, l) in nonzero_coordinates(left) {
            for (j, r) in nonzero_coordinates(right) {
                for (k, coefficient) in self.product(i, j) {
                    output[*k] += Expr::mul([l.clone(), r.clone(), coefficient.clone()]);
                }
            }
        }
        Ok(output.iter().map(expr_simplify).collect())
    }

    /// Dense coordinates of the algebra unit, the sum of identity tubes.
    pub fn identity(&self) -> Vec<Expr> {
        self.basis
            .iter()
            .map(|tube| Expr::integer(usize::from(tube.b == 0)))
            .collect()
    }

    /// Certifies associativity on all triples of composable basis tubes.
    ///
    /// # Errors
    /// Returns an error if an exact residual could not be decided.
    pub fn verify_associativity(&self) -> Result<bool> {
        for (i, x) in self.basis.iter().enumerate() {
            for j in self.tubes_starting_at(x.c) {
                for k in self.tubes_starting_at(self.basis[j].c) {
                    let mut residual = SparseRow::new();
                    for (mid, first) in self.product(i, j) {
                        for (out, second) in self.product(*mid, k) {
                            add_term(&mut residual, *out, first * second);
                        }
                    }
                    for (mid, second) in self.product(j, k) {
                        for (out, first) in self.product(i, *mid) {
                            add_term(&mut residual, *out, -(first * second));
                        }
                    }
                    for coefficient in residual.values() {
                        if !decide_zero(coefficient, "tube associativity residual")? {
                            return Ok(false);
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// A deterministic basis of the commutant of all tubes, in dense coordinates.
    ///
    /// # Errors
    /// Returns an error if an exact elimination pivot could not be decided.
    pub fn center_basis(&self) -> Result<Vec<Vec<Expr>>> {
        Ok(self.center_kernel()?.into_iter().map(|(_, v)| v).collect())
    }

    /// Central element for one positive annular Dehn twist. At boundary `a`
    /// its wrapping line is `a`, and its map is the identity on `a ⊗ a`.
    ///
    /// Left and right multiplication agree: summing over the channels in the
    /// seam uses unitarity to set the output wrapping label equal to the input
    /// channel, leaving the same single F-coefficient on either side.
    pub fn dehn_twist_element(&self) -> Vec<Expr> {
        self.basis
            .iter()
            .map(|tube| Expr::integer(usize::from(tube.a == tube.b && tube.b == tube.c)))
            .collect()
    }

    /// Applies the positive Dehn twist in full tube-algebra coordinates.
    ///
    /// # Errors
    /// Returns an error if the input has the wrong number of coordinates.
    pub fn dehn_twist(&self, element: &[Expr]) -> Result<Vec<Expr>> {
        self.multiply_vectors(&self.dehn_twist_element(), element)
    }

    /// Row-major matrix of the positive Dehn twist in [`Self::center_basis`] order.
    ///
    /// # Errors
    /// Returns an error if an exact elimination pivot could not be decided.
    pub fn dehn_twist_on_center(&self) -> Result<Vec<Vec<Expr>>> {
        let kernel = self.center_kernel()?;
        let mut matrix = vec![vec![Expr::integer(0); kernel.len()]; kernel.len()];
        for (col, (_, vector)) in kernel.iter().enumerate() {
            let image = self.dehn_twist(vector)?;
            for (row, (free, _)) in kernel.iter().enumerate() {
                matrix[row][col] = image[*free].clone();
            }
        }
        Ok(matrix)
    }

    pub(super) fn fusion_ring(&self) -> &FusionRing {
        self.category.ring()
    }

    pub(super) fn quantum_dimensions(&self) -> Result<Vec<Expr>> {
        self.fusion_ring().quantum_dimensions()
    }

    pub(super) fn boundary_index(&self, a: usize) -> usize {
        self.basis_index(TubeBasisElement {
            a,
            b: 0,
            c: a,
            d: a,
        })
        .expect("each boundary label has an identity tube")
    }

    pub(super) fn vacuum_loop_index(&self, b: usize) -> usize {
        self.basis_index(TubeBasisElement {
            a: 0,
            b,
            c: 0,
            d: b,
        })
        .expect("each wrapping label has a vacuum corner tube")
    }

    pub(super) fn diagonal_tubes(&self) -> impl Iterator<Item = (usize, TubeBasisElement)> + '_ {
        self.basis
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, tube)| tube.a == tube.c)
    }

    pub(super) fn regular_trace(&self) -> RegularTrace {
        let mut linear = vec![Expr::integer(0); self.dim()];
        for (i, tube) in self.diagonal_tubes() {
            linear[i] = expr_simplify(&Expr::add(self.tubes_starting_at(tube.a).filter_map(|j| {
                self.product(i, j)
                    .iter()
                    .find(|(k, _)| *k == j)
                    .map(|(_, value)| value.clone())
            })));
        }
        let zero = Expr::integer(0);
        let mut pairing = vec![Vec::new(); self.dim()];
        for (i, tube) in self.diagonal_tubes() {
            pairing[i] = self
                .tubes_starting_at(tube.a)
                .filter(|&j| self.basis[j].a == self.basis[j].c)
                .filter_map(|j| {
                    let value = expr_simplify(&Expr::add(
                        self.product(i, j)
                            .iter()
                            .map(|(k, weight)| weight * &linear[*k]),
                    ));
                    (value != zero).then_some((j, value))
                })
                .collect();
        }
        RegularTrace { linear, pairing }
    }

    pub(super) fn product(&self, i: usize, j: usize) -> &[(usize, Expr)] {
        &self.products[i][j]
    }

    fn check_coordinates(&self, element: &[Expr]) -> Result<()> {
        if element.len() == self.dim() {
            Ok(())
        } else {
            Err(TopologicalOrderError::InvalidParameter {
                detail: format!(
                    "expected {} tube coordinates, found {}",
                    self.dim(),
                    element.len(),
                ),
            })
        }
    }

    fn tubes_starting_at(&self, a: usize) -> Range<usize> {
        self.basis.partition_point(|tube| tube.a < a)
            ..self.basis.partition_point(|tube| tube.a <= a)
    }

    fn center_kernel(&self) -> Result<Vec<(usize, Vec<Expr>)>> {
        // Commuting with the boundary identity tubes forces off-diagonal entries to vanish.
        let diagonal = self.diagonal_tubes().map(|(i, _)| i).collect::<Vec<_>>();
        let mut echelon = BTreeMap::new();
        for j in 0..self.dim() {
            let mut rows = BTreeMap::<usize, SparseRow>::new();
            for &i in &diagonal {
                for (k, coefficient) in self.product(i, j) {
                    add_term(rows.entry(*k).or_default(), i, coefficient.clone());
                }
                for (k, coefficient) in self.product(j, i) {
                    add_term(rows.entry(*k).or_default(), i, -coefficient);
                }
            }
            for row in rows.into_values() {
                insert_echelon_row(&mut echelon, row)?;
            }
        }
        Ok(diagonal
            .into_iter()
            .filter(|free| !echelon.contains_key(free))
            .map(|free| (free, kernel_vector(&echelon, self.dim(), free)))
            .collect())
    }
}

/// The left regular trace and its bilinear pairing with central elements.
pub(super) struct RegularTrace {
    linear: Vec<Expr>,
    pairing: Vec<Vec<(usize, Expr)>>,
}

impl RegularTrace {
    pub(super) fn dim(&self) -> usize {
        self.linear.len()
    }

    pub(super) fn trace(&self, coordinates: &[Expr]) -> Expr {
        debug_assert_eq!(coordinates.len(), self.dim());
        expr_simplify(&Expr::add(
            self.linear.iter().zip(coordinates).map(|(l, r)| l * r),
        ))
    }

    pub(super) fn products<'a>(&'a self, central: &'a [Expr]) -> impl Iterator<Item = Expr> + 'a {
        (0..self.dim()).map(|i| self.product_at(i, central))
    }

    pub(super) fn product_at(&self, index: usize, central: &[Expr]) -> Expr {
        debug_assert_eq!(central.len(), self.dim());
        expr_simplify(&Expr::add(
            self.pairing[index]
                .iter()
                .map(|(j, weight)| weight * &central[*j]),
        ))
    }
}

fn enumerate_basis(ring: &FusionRing, limit: usize) -> Result<Vec<TubeBasisElement>> {
    let mut basis = Vec::new();
    for a in 0..ring.rank() {
        for b in 0..ring.rank() {
            let ab = ring.fuse(a, b);
            for c in 0..ring.rank() {
                for &(d, multiplicity) in &ab {
                    if multiplicity != 1 || ring.n(b, c, d) != 1 {
                        continue;
                    }
                    if basis.len() == limit {
                        return Err(TopologicalOrderError::LimitExceeded {
                            resource: "max_tube_dim",
                            limit,
                        });
                    }
                    basis.push(TubeBasisElement { a, b, c, d });
                }
            }
        }
    }
    Ok(basis)
}

fn verify_unitary_fusion(category: &FusionCategory) -> Result<()> {
    if let Some(first) = category.verify_pentagon()?.residuals().first() {
        return Err(TopologicalOrderError::InvalidFSymbol {
            detail: format!(
                "tube construction requires pentagon; failed at {:?}",
                first.indices()
            ),
        });
    }
    if let Some(first) = category.verify_unitarity()?.residuals().first() {
        return Err(TopologicalOrderError::InvalidFSymbol {
            detail: format!(
                "tube construction requires unitarity; failed at {:?}",
                first.block()
            ),
        });
    }
    // The unique cup and cap can be rescaled to satisfy both snake identities
    // precisely when their scalar contraction is nonzero.
    let ring = category.ring();
    for a in 0..ring.rank() {
        if decide_zero(
            &category.f_symbol(a, ring.dual(a), a, a, 0, 0),
            "snake contraction",
        )? {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!(
                    "tube construction requires duality; zero snake contraction for {a}"
                ),
            });
        }
    }
    Ok(())
}

fn structure_constants(
    category: &FusionCategory,
    basis: &[TubeBasisElement],
    TubeBasisElement { a, b, c, d }: TubeBasisElement,
    right: TubeBasisElement,
) -> Result<StructureConstants> {
    if c != right.a {
        return Ok(Box::new([]));
    }
    let (e, f, h) = (right.b, right.c, right.d);
    let ring = category.ring();
    let mut product = Vec::new();
    for (k, _) in ring.fuse(b, e) {
        for (m, _) in ring.fuse(a, k) {
            if ring.n(k, f, m) != 1 {
                continue;
            }
            // Through channels k → d → h → k in a(be), (ab)e, b(ce), (be)f.
            // F[e,f] is the left projection composed with the right inclusion.
            let coefficient = expr_simplify(&Expr::mul([
                category.f_symbol(a, b, e, m, d, k),
                expr_conj(&category.f_symbol(b, c, e, m, d, h)),
                category.f_symbol(b, e, f, m, k, h),
            ]));
            if !decide_zero(&coefficient, "tube structure constant")? {
                let tube = TubeBasisElement {
                    a,
                    b: k,
                    c: f,
                    d: m,
                };
                let index = basis
                    .binary_search(&tube)
                    .expect("admissible product channel belongs to the enumerated tube basis");
                product.push((index, coefficient));
            }
        }
    }
    Ok(product.into_boxed_slice())
}

fn nonzero_coordinates(element: &[Expr]) -> impl Iterator<Item = (usize, &Expr)> {
    let zero = Expr::integer(0);
    element
        .iter()
        .enumerate()
        .filter(move |(_, value)| **value != zero)
}

fn decide_zero(value: &Expr, context: &str) -> Result<bool> {
    expr_zero_status(value).ok_or_else(|| TopologicalOrderError::AlgebraFailure {
        detail: format!("cannot certify {context} as zero or nonzero: {value}"),
    })
}

/// Solves an invertible square system with row-major right-hand sides.
pub(super) fn solve_unique(rows: Vec<Vec<Expr>>, rhs: Vec<Vec<Expr>>) -> Result<Vec<Vec<Expr>>> {
    let dimension = rows.len();
    let rhs_width = rhs.first().map_or(0, Vec::len);
    debug_assert_eq!(rhs.len(), dimension);
    debug_assert!(rows.iter().all(|row| row.len() == dimension));
    debug_assert!(rhs.iter().all(|row| row.len() == rhs_width));
    let zero = Expr::integer(0);
    let mut echelon = BTreeMap::new();
    for (row, right) in rows.into_iter().zip(rhs) {
        let augmented = row
            .into_iter()
            .chain(right.into_iter().map(|value| -value))
            .enumerate()
            .filter(|(_, value)| *value != zero)
            .collect();
        insert_echelon_row(&mut echelon, augmented)?;
    }
    if (0..dimension).any(|pivot| !echelon.contains_key(&pivot)) {
        return Err(TopologicalOrderError::AlgebraFailure {
            detail: "tube-center linear system is singular".into(),
        });
    }
    let mut solution = vec![vec![zero; rhs_width]; dimension];
    for column in 0..rhs_width {
        // The augmented equations are A x − B y = 0. Take y to be a basis vector.
        let solved = kernel_vector(&echelon, dimension + rhs_width, dimension + column);
        for (row, value) in solution.iter_mut().zip(solved) {
            row[column] = value;
        }
    }
    Ok(solution)
}

// Sparse normalized echelon equations. Each row is stored without its leading 1.
type SparseRow = BTreeMap<usize, Expr>;

fn insert_echelon_row(echelon: &mut BTreeMap<usize, SparseRow>, mut row: SparseRow) -> Result<()> {
    while let Some((pivot, coefficient)) = row.pop_first() {
        if decide_zero(&coefficient, "tube exact elimination pivot")? {
            continue;
        }
        match echelon.entry(pivot) {
            Entry::Occupied(entry) => {
                for (&column, value) in entry.get() {
                    add_term(&mut row, column, -(&coefficient * value));
                }
            }
            Entry::Vacant(entry) => {
                let inverse = Expr::pow(coefficient, -1)
                    .expect("certified nonzero pivot is invertible")
                    .without_conditions();
                for value in row.values_mut() {
                    *value = expr_simplify(&(&*value * &inverse));
                }
                entry.insert(row);
                return Ok(());
            }
        }
    }
    Ok(())
}

fn kernel_vector(echelon: &BTreeMap<usize, SparseRow>, width: usize, free: usize) -> Vec<Expr> {
    let mut vector = vec![Expr::integer(0); width];
    vector[free] = Expr::integer(1);
    for (&pivot, row) in echelon.range(..free).rev() {
        vector[pivot] = expr_simplify(&-Expr::add(
            row.range(..=free)
                .map(|(&column, value)| value * &vector[column]),
        ));
    }
    vector
}

fn add_term(row: &mut SparseRow, column: usize, term: Expr) {
    match row.entry(column) {
        Entry::Occupied(mut entry) => {
            let value = expr_simplify(&(entry.get() + term));
            if value == Expr::integer(0) {
                entry.remove();
            } else {
                entry.insert(value);
            }
        }
        Entry::Vacant(entry) => {
            entry.insert(term);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topological_order::fusion::{
        FSymbolKey, FSymbols, VertexGauge, double_semion_category, expr_is_zero,
        fibonacci_category, ising_category, rep_s3_category, toric_code_category, vec_s3_category,
        zn_category, zn_fusion_ring, zn_twisted_category,
    };
    use symrs::ExactConstant;

    #[test]
    fn catalog_dimensions_units_associativity_and_exact_commutants() {
        for (category, dimension, center_rank) in [
            (toric_code_category(), 4, 4),
            (double_semion_category(), 4, 4),
            (zn_category(3), 9, 9),
            (fibonacci_category(), 7, 4),
            (ising_category(), 12, 9),
            (rep_s3_category(), 17, 8),
        ] {
            let category = category.unwrap();
            let tube = TubeAlgebra::new(&category).unwrap();
            assert_eq!(tube.dim(), dimension, "{:?}", category.ring().labels());
            assert!(tube.verify_associativity().unwrap());

            let center = tube.center_basis().unwrap();
            assert_eq!(center.len(), center_rank, "{:?}", category.ring().labels());
            let twist = tube.dehn_twist_element();
            let unit = tube.identity();
            let trace = tube.regular_trace();
            assert_eq!(trace.trace(&unit), Expr::integer(dimension));
            assert_eq!(
                Expr::add(trace.products(&unit)),
                trace.trace(&vec![Expr::integer(1); dimension]),
            );
            for (i, basis) in tube.basis().iter().enumerate() {
                assert!(basis.is_admissible(category.ring()));
                let mut x = vec![Expr::integer(0); dimension];
                x[i] = Expr::integer(1);
                assert_eq!(tube.multiply_vectors(&unit, &x).unwrap(), x);
                assert_eq!(tube.multiply_vectors(&x, &unit).unwrap(), x);
                for z in center.iter().chain([&twist]) {
                    let zx = tube.multiply_vectors(z, &x).unwrap();
                    let xz = tube.multiply_vectors(&x, z).unwrap();
                    assert!(zx.iter().zip(xz).all(|(l, r)| expr_is_zero(&(l - r))));
                }
            }
            let matrix = tube.dehn_twist_on_center().unwrap();
            for (col, x) in center.iter().enumerate() {
                let image = tube.dehn_twist(x).unwrap();
                for (i, value) in image.iter().enumerate() {
                    let reconstructed =
                        Expr::add(matrix.iter().zip(&center).map(|(row, z)| &row[col] * &z[i]));
                    assert!(expr_is_zero(&(value - reconstructed)));
                }
            }
        }
    }

    #[test]
    fn complex_vertex_gauge_rescales_tube_product_covariantly() {
        let category = zn_category(3).unwrap();
        let phase = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let gauged = category
            .apply_gauge(&VertexGauge::from([((1, 2, 0), phase.clone())]))
            .unwrap();
        let tube = TubeAlgebra::new(&gauged).unwrap();
        let x = tube
            .basis_index(TubeBasisElement {
                a: 1,
                b: 1,
                c: 1,
                d: 2,
            })
            .unwrap();
        let y = tube
            .basis_index(TubeBasisElement {
                a: 1,
                b: 2,
                c: 1,
                d: 0,
            })
            .unwrap();
        let [(index, coefficient)] = tube.product(x, x) else {
            panic!("a pointed tube product has exactly one output");
        };
        assert_eq!(*index, y);
        // x is unchanged; y in the new gauge is i times y in the original gauge.
        assert!(expr_is_zero(&(coefficient + phase)));
        assert!(tube.verify_associativity().unwrap());
    }

    #[test]
    fn twisted_cyclic_products_use_dpr_cocycle_and_positive_rotation() {
        let category = zn_twisted_category(3, 1).unwrap();
        let tube = TubeAlgebra::new(&category).unwrap();
        let x = tube
            .basis_index(TubeBasisElement {
                a: 1,
                b: 2,
                c: 1,
                d: 0,
            })
            .unwrap();
        let y = tube
            .basis_index(TubeBasisElement {
                a: 1,
                b: 1,
                c: 1,
                d: 2,
            })
            .unwrap();
        let [(index, coefficient)] = tube.product(x, x) else {
            panic!("a pointed tube product has exactly one output");
        };
        assert_eq!(*index, y);
        assert!(expr_is_zero(
            &(coefficient - category.f_symbol(1, 2, 2, 2, 0, 1))
        ));
        let mut vector = vec![Expr::integer(0); tube.dim()];
        vector[y] = Expr::integer(1);
        assert_eq!(tube.dehn_twist(&vector).unwrap()[x], Expr::integer(1));
    }

    #[test]
    fn noncommutative_pointed_tubes_glue_matching_boundaries_only() {
        let tube = TubeAlgebra::new(&vec_s3_category().unwrap()).unwrap();
        let index = |a, b, c, d| tube.basis_index(TubeBasisElement { a, b, c, d }).unwrap();
        // Rotation indices 1 and 2 are interchanged by conjugating by reflection 3.
        let x = index(1, 3, 2, 4);
        let y = index(2, 3, 1, 5);
        assert!(tube.multiply(x, x).is_empty());
        assert_eq!(
            tube.multiply(x, y),
            vec![(index(1, 0, 1, 1), Expr::integer(1))]
        );
        assert_eq!(
            tube.multiply(y, x),
            vec![(index(2, 0, 2, 2), Expr::integer(1))]
        );
    }

    #[test]
    fn exact_elimination_solves_multiple_right_hand_sides() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let a = vec![
            vec![i.clone(), Expr::integer(1)],
            vec![Expr::integer(1), Expr::integer(0)],
        ];
        let id = vec![
            vec![Expr::integer(1), Expr::integer(0)],
            vec![Expr::integer(0), Expr::integer(1)],
        ];
        let solved = solve_unique(a, id).unwrap();
        assert_eq!(
            solved,
            vec![
                vec![Expr::integer(0), Expr::integer(1)],
                vec![Expr::integer(1), -i]
            ]
        );
    }

    #[test]
    fn rejects_resource_overruns_and_unverified_associators() {
        let category = fibonacci_category().unwrap();
        assert!(matches!(
            TubeAlgebra::with_limits(
                &category,
                TopologicalOrderLimits::default().with_max_tube_dim(6)
            ),
            Err(TopologicalOrderError::LimitExceeded {
                resource: "max_tube_dim",
                limit: 6
            })
        ));
        assert!(matches!(
            TubeAlgebra::with_limits(
                &category,
                TopologicalOrderLimits::default().with_max_rank(1)
            ),
            Err(TopologicalOrderError::LimitExceeded {
                resource: "max_rank",
                limit: 1
            })
        ));
        let nonunitary = category
            .apply_gauge(&VertexGauge::from([((1, 1, 0), Expr::integer(2))]))
            .unwrap();
        assert!(nonunitary.verify_pentagon().unwrap().is_valid());
        assert!(matches!(
            TubeAlgebra::new(&nonunitary),
            Err(TopologicalOrderError::InvalidFSymbol { detail }) if detail.contains("unitarity")
        ));
        let broken = FusionCategory::new(
            zn_fusion_ring(2).unwrap(),
            FSymbols::from([(
                FSymbolKey {
                    a: 1,
                    b: 1,
                    c: 1,
                    d: 1,
                    e: 0,
                    f: 0,
                },
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            )]),
        )
        .unwrap();
        assert!(matches!(
            TubeAlgebra::new(&broken),
            Err(TopologicalOrderError::InvalidFSymbol { detail }) if detail.contains("pentagon")
        ));
        let tube = TubeAlgebra::new(&category).unwrap();
        assert!(matches!(
            tube.dehn_twist(&[]),
            Err(TopologicalOrderError::InvalidParameter { .. })
        ));
    }
}
