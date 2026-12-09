//! Smith coordinates, modular data, and isotropic subgroup classification.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_smith_form_with_limits,
};
use symrs_core::Expr;

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

use super::{
    KMatrix, algebra_failure, check_vector, invalid_matrix, lattice, modulo_one,
    positive_remainder, root_of_unity,
};

/// The finite discriminant group ℤⁿ/Kℤⁿ, in Smith coordinates.
#[derive(Clone, Debug)]
pub struct DiscriminantGroup {
    diagonal: Vec<BigInt>,
    first_nontrivial: usize,
    order: BigInt,
    u: DenseMatrix<BigInt>,
    v: DenseMatrix<BigInt>,
    u_inverse: DenseMatrix<BigInt>,
}

impl DiscriminantGroup {
    /// Nontrivial positive Smith factors, in divisibility order.
    pub fn invariant_factors(&self) -> &[BigInt] {
        &self.diagonal[self.first_nontrivial..]
    }

    /// Full positive Smith diagonal, including unit factors.
    pub fn smith_diagonal(&self) -> &[BigInt] {
        &self.diagonal
    }

    /// Number of discriminant cosets.
    pub fn order(&self) -> &BigInt {
        &self.order
    }

    /// The left unimodular Smith transform U, with S = UKV.
    pub fn u_matrix(&self) -> &DenseMatrix<BigInt> {
        &self.u
    }

    /// The right unimodular Smith transform V, with S = UKV.
    pub fn v_matrix(&self) -> &DenseMatrix<BigInt> {
        &self.v
    }

    /// Whether the vacuum is the only coset.
    pub fn is_trivial(&self) -> bool {
        self.order.is_one()
    }

    /// The representative U⁻¹r, where rᵢ = (Ul)ᵢ modulo the i-th Smith factor.
    pub fn canonicalize(&self, l: &[BigInt]) -> Result<Vec<BigInt>> {
        check_vector(self.diagonal.len(), l, "anyon vector")?;
        let mut residues = lattice::apply_dense(&self.u, l);
        for (residue, modulus) in residues.iter_mut().zip(&self.diagonal) {
            *residue = positive_remainder(residue, modulus);
        }
        Ok(lattice::apply_dense(&self.u_inverse, &residues))
    }

    /// Adds two representatives and reduces the result to its canonical coset representative.
    pub fn add_cosets(&self, a: &[BigInt], b: &[BigInt]) -> Result<Vec<BigInt>> {
        check_vector(self.diagonal.len(), a, "first anyon vector")?;
        check_vector(self.diagonal.len(), b, "second anyon vector")?;
        self.canonicalize(&a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<_>>())
    }

    /// The canonical representative of the additive inverse.
    pub fn negate_coset(&self, a: &[BigInt]) -> Result<Vec<BigInt>> {
        self.canonicalize(&a.iter().map(|x| -x).collect::<Vec<_>>())
    }

    /// Whether two representatives differ by a vector in Kℤⁿ.
    pub fn are_equivalent(&self, l1: &[BigInt], l2: &[BigInt]) -> Result<bool> {
        check_vector(self.diagonal.len(), l1, "first anyon vector")?;
        check_vector(self.diagonal.len(), l2, "second anyon vector")?;
        let difference: Vec<_> = l1.iter().zip(l2).map(|(x, y)| x - y).collect();
        Ok(lattice::apply_dense(&self.u, &difference)
            .iter()
            .zip(&self.diagonal)
            .all(|(value, modulus)| (value % modulus).is_zero()))
    }

    /// All canonical representatives in lexicographic Smith order, beginning with the vacuum.
    pub fn elements(&self, limits: TopologicalOrderLimits) -> Result<Vec<Vec<BigInt>>> {
        Ok(self.enumerate(limits)?.1)
    }

    fn from_lattice(entries: &[Vec<BigInt>]) -> Result<Self> {
        let n = entries.len();
        let matrix = lattice::dense(entries)?;
        let (smith, u, v) = integer_smith_form_with_limits(&matrix, NormalFormLimits::default())
            .map_err(algebra_failure)?;
        let diagonal: Vec<_> = (0..n).map(|i| smith[(i, i)].clone()).collect();
        let first_nontrivial = diagonal.iter().take_while(|d| d.is_one()).count();
        let order = diagonal.iter().product();
        let inverse = lattice::inverse(&lattice::dense_rows(&u));
        let u_inverse = DenseMatrix::from_fn(n, n, |i, j| {
            debug_assert!(
                inverse[i][j].is_integer(),
                "Smith left transform is unimodular"
            );
            inverse[i][j].to_integer()
        })
        .map_err(algebra_failure)?;
        Ok(Self {
            diagonal,
            first_nontrivial,
            order,
            u,
            v,
            u_inverse,
        })
    }

    fn enumerate(&self, limits: TopologicalOrderLimits) -> Result<(SmithIndex, Vec<Vec<BigInt>>)> {
        let order = bounded_order(&self.order, "max_group_order", limits.max_group_order)?;
        let radices = self
            .invariant_factors()
            .iter()
            .map(|d| {
                d.to_usize()
                    .expect("each Smith factor divides the bounded group order")
            })
            .collect();
        let index = SmithIndex { radices };
        let mut residues = vec![BigInt::zero(); self.diagonal.len()];
        let elements = (0..order)
            .map(|mut id| {
                for (slot, &radix) in residues[self.first_nontrivial..]
                    .iter_mut()
                    .rev()
                    .zip(index.radices.iter().rev())
                {
                    *slot = BigInt::from(id % radix);
                    id /= radix;
                }
                lattice::apply_dense(&self.u_inverse, &residues)
            })
            .collect();
        Ok((index, elements))
    }
}

/// Exact bosonic modular matrices, indexed by a common list of anyon representatives.
#[derive(Clone, Debug)]
pub struct AbelianModularData {
    anyons: Vec<Vec<BigInt>>,
    s: Vec<Vec<Expr>>,
    twists: Vec<Expr>,
    t: Vec<Expr>,
    central_charge: i64,
    unitary: bool,
    quadratic: bool,
}

impl AbelianModularData {
    /// Anyon representatives in the row and column order of all three matrices.
    pub fn anyons(&self) -> &[Vec<BigInt>] {
        &self.anyons
    }

    /// Normalized Fourier matrix, with the negative sign in the braiding exponent.
    pub fn s_matrix(&self) -> &[Vec<Expr>] {
        &self.s
    }

    /// Diagonal entries of T₀, the topological twists, starting with 1 for the vacuum.
    pub fn t0_diagonal(&self) -> &[Expr] {
        &self.twists
    }

    /// Diagonal entries of T, including the framing phase exp(−2πic₋/24).
    pub fn t_diagonal(&self) -> &[Expr] {
        &self.t
    }

    /// Topological twist matrix, with zero off the diagonal.
    pub fn t0_matrix(&self) -> Vec<Vec<Expr>> {
        diagonal_matrix(self.t0_diagonal())
    }

    /// Modular T matrix, with zero off the diagonal.
    pub fn t_matrix(&self) -> Vec<Vec<Expr>> {
        diagonal_matrix(self.t_diagonal())
    }

    /// Exact normalized Gauss sum Σₐ θₐ/√|det K|, evaluated by Gauss–Milgram.
    pub fn gauss_sum(&self) -> Expr {
        root_of_unity(&turns(self.central_charge, 8))
    }

    /// Verifies S is unitary by character orthogonality and T is unitary by construction.
    pub fn verify_unitarity(&self) -> bool {
        self.unitary
    }

    /// Verifies S² = C and (ST)³ = C (C is charge conjugation).
    ///
    /// The finite Fourier transform squares to inversion for a perfect symmetric pairing.
    /// For an even quadratic refinement, completing the square gives
    /// (ST₀)³ = GaussSum · C. Gauss–Milgram makes the framing phase cancel GaussSum.
    pub fn verify_modular_relations(&self) -> bool {
        self.unitary && self.quadratic
    }
}

/// A maximal condensable subgroup of a nonchiral bosonic discriminant form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LagrangianSubgroup {
    /// All elements of the subgroup, with the vacuum first.
    pub elements: Vec<Vec<BigInt>>,
    /// One generating set, not necessarily minimal.
    pub generators: Vec<Vec<BigInt>>,
}

impl KMatrix {
    /// Computes the exact Smith decomposition of the discriminant group.
    pub fn discriminant_group(&self) -> Result<DiscriminantGroup> {
        DiscriminantGroup::from_lattice(self.entries())
    }

    /// Enumerates the exact modular data of an even K-matrix, within the group-order limit.
    /// Odd K requires spin-TQFT data; its twists do not descend to these cosets.
    pub fn modular_data(&self, limits: TopologicalOrderLimits) -> Result<AbelianModularData> {
        if self.is_fermionic() {
            return Err(invalid_matrix(
                "ordinary bosonic modular data requires an even K-matrix",
            ));
        }
        bounded_order(
            &self.ground_state_degeneracy_torus(),
            "max_group_order",
            limits.max_group_order,
        )?;
        let form = FiniteForm::new(self.discriminant_group()?, &self.inverse, limits)?;
        Ok(form.into_modular_data(self.chiral_central_charge()))
    }

    /// Enumerates Lagrangian subgroups of a bosonic K-matrix within both group-order limits.
    /// A nonzero chiral central charge or a nonsquare group order gives no subgroups.
    /// Odd K-matrices instead return an error: this search assumes bosonic condensation.
    pub fn lagrangian_subgroups(
        &self,
        limits: TopologicalOrderLimits,
    ) -> Result<Vec<LagrangianSubgroup>> {
        let mut subgroups = Vec::new();
        self.search_boundaries(limits, |subgroup| {
            subgroups.push(subgroup);
            false
        })?;
        Ok(subgroups)
    }

    /// Whether the bosonic phase admits a fully gapped boundary to the vacuum.
    /// Odd K-matrices instead return an error.
    pub fn is_gappable_boundary(&self, limits: TopologicalOrderLimits) -> Result<bool> {
        self.search_boundaries(limits, |_| true)
    }

    /// Compares necessary, not sufficient, invariants of stable equivalence.
    /// When the group fits the default enumeration limit, this includes the spin
    /// multiset (modulo ½ for odd K, to ignore attachment of a local fermion).
    pub fn is_stably_equivalent_invariants(&self, other: &Self) -> Result<bool> {
        if self.is_bosonic() != other.is_bosonic()
            || self.determinant().magnitude() != other.determinant().magnitude()
            || self.chiral_central_charge() != other.chiral_central_charge()
        {
            return Ok(false);
        }
        let a = self.discriminant_group()?;
        let b = other.discriminant_group()?;
        if a.invariant_factors() != b.invariant_factors() {
            return Ok(false);
        }
        let limits = TopologicalOrderLimits::default();
        if self.ground_state_degeneracy_torus() > BigInt::from(limits.max_group_order) {
            return Ok(true);
        }
        Ok(self.spin_multiset(&a.elements(limits)?)?
            == other.spin_multiset(&b.elements(limits)?)?)
    }

    fn spin_multiset(&self, elements: &[Vec<BigInt>]) -> Result<Vec<BigRational>> {
        let mut spins = elements
            .iter()
            .map(|a| self.topological_spin(a))
            .collect::<Result<Vec<_>>>()?;
        if self.is_fermionic() {
            let two = BigInt::from(2);
            for spin in &mut spins {
                *spin = modulo_one(&(&*spin * &two)) / &two;
            }
        }
        spins.sort_unstable();
        Ok(spins)
    }

    fn search_boundaries(
        &self,
        limits: TopologicalOrderLimits,
        mut on_subgroup: impl FnMut(LagrangianSubgroup) -> bool,
    ) -> Result<bool> {
        if self.is_fermionic() {
            return Err(invalid_matrix(
                "bosonic Lagrangian subgroup search requires an even K-matrix",
            ));
        }
        if self.chiral_central_charge() != 0 {
            return Ok(false);
        }
        let order = self.ground_state_degeneracy_torus();
        let size = order.sqrt();
        if &size * &size != order {
            return Ok(false);
        }
        bounded_order(
            &order,
            "max_lagrangian_search_order",
            limits.max_lagrangian_search_order,
        )?;
        bounded_order(&order, "max_group_order", limits.max_group_order)?;
        let form = FiniteForm::new(self.discriminant_group()?, &self.inverse, limits)?;
        let target = size
            .to_usize()
            .expect("subgroup size is bounded by the group order");
        let mut search = BoundarySearch::new(&form, target);
        Ok(search.visit(vec![0], &mut Vec::new(), &mut on_subgroup))
    }
}

#[derive(Clone, Debug)]
struct FiniteForm {
    index: SmithIndex,
    elements: Vec<Vec<BigInt>>,
    paired: Vec<Vec<BigInt>>,
    order: BigInt,
    spins: Vec<BigRational>,
}

impl FiniteForm {
    fn new(
        group: DiscriminantGroup,
        inverse: &[Vec<BigRational>],
        limits: TopologicalOrderLimits,
    ) -> Result<Self> {
        let (index, elements) = group.enumerate(limits)?;
        let order = BigInt::from(elements.len());
        let twice_order = &order * 2u8;
        let scaled: Vec<Vec<_>> = inverse
            .iter()
            .map(|row| {
                row.iter()
                    .map(|r| {
                        let scaled = r * &order;
                        debug_assert!(scaled.is_integer(), "det(K) K⁻¹ is integral");
                        scaled.to_integer()
                    })
                    .collect()
            })
            .collect();
        let mut paired = Vec::with_capacity(elements.len());
        let mut spins = Vec::with_capacity(elements.len());
        for a in &elements {
            let mut covector: Vec<_> = scaled.iter().map(|row| dot(row, a)).collect();
            let spin = positive_remainder(&dot(&covector, a), &twice_order);
            spins.push(BigRational::new(spin, twice_order.clone()));
            for coordinate in &mut covector {
                *coordinate = positive_remainder(coordinate, &order);
            }
            paired.push(covector);
        }
        Ok(Self {
            index,
            elements,
            paired,
            order,
            spins,
        })
    }

    fn into_modular_data(self, central_charge: i64) -> AbelianModularData {
        let s = self.fourier_matrix();
        let framing = -turns(central_charge, 24);
        let twists = self.spins.iter().map(root_of_unity).collect();
        let t = self
            .spins
            .iter()
            .map(|spin| root_of_unity(&(spin + &framing)))
            .collect();
        let unitary = self.is_nondegenerate();
        let quadratic = self.has_quadratic_refinement();
        AbelianModularData {
            anyons: self.elements,
            s,
            twists,
            t,
            central_charge,
            unitary,
            quadratic,
        }
    }

    fn fourier_matrix(&self) -> Vec<Vec<Expr>> {
        let scale = Expr::pow_rational(Expr::integer(self.order.clone()), turns(-1, 2))
            .expect("the discriminant order is positive");
        let count = self.elements.len();
        let phases: Vec<_> = (0..count)
            .map(|numerator| {
                let angle = BigRational::new(-BigInt::from(numerator), self.order.clone());
                &scale * root_of_unity(&angle)
            })
            .collect();
        let mut s = vec![vec![phases[0].clone(); count]; count];
        for i in 1..count {
            for j in 1..=i {
                let residue = self
                    .pairing_numerator(i, j)
                    .to_usize()
                    .expect("bounded discriminant order");
                s[i][j] = phases[residue].clone();
                s[j][i] = phases[residue].clone();
            }
        }
        s
    }

    fn nonvacuum_bosons(&self) -> Vec<usize> {
        (1..self.spins.len())
            .filter(|&i| self.spins[i].is_zero())
            .collect()
    }

    fn is_orthogonal(&self, a: usize, b: usize) -> bool {
        self.pairing_numerator(a, b).is_zero()
    }

    fn subgroup(&self, elements: &[usize], generators: &[usize]) -> LagrangianSubgroup {
        let representatives =
            |ids: &[usize]| ids.iter().map(|&id| self.elements[id].clone()).collect();
        LagrangianSubgroup {
            elements: representatives(elements),
            generators: representatives(generators),
        }
    }

    fn extend_subgroup(
        &self,
        elements: &[usize],
        generator: usize,
        target: usize,
    ) -> Option<Vec<usize>> {
        let mut enlarged = elements.to_vec();
        let mut translate = generator;
        while elements.binary_search(&translate).is_err() {
            if enlarged.len() > target - elements.len() {
                return None;
            }
            enlarged.extend(elements.iter().map(|&a| self.index.add(a, translate)));
            translate = self.index.add(translate, generator);
        }
        if !target.is_multiple_of(enlarged.len()) {
            return None;
        }
        enlarged.sort_unstable();
        Some(enlarged)
    }

    fn pairing_numerator(&self, a: usize, b: usize) -> BigInt {
        positive_remainder(&dot(&self.paired[a], &self.elements[b]), &self.order)
    }

    fn pairing(&self, a: usize, b: usize) -> BigRational {
        BigRational::new(self.pairing_numerator(a, b), self.order.clone())
    }

    fn is_nondegenerate(&self) -> bool {
        let generators = self.index.generators();
        (1..self.elements.len()).all(|a| generators.iter().any(|&g| !self.is_orthogonal(a, g)))
    }

    fn has_quadratic_refinement(&self) -> bool {
        let generators = self.index.generators();
        self.spins[0].is_zero()
            && self.spins.iter().enumerate().all(|(a, spin)| {
                *spin == self.spins[self.index.negate(a)]
                    && generators.iter().all(|&g| {
                        let sum = self.index.add(a, g);
                        modulo_one(&(spin + &self.spins[g] + self.pairing(a, g))) == self.spins[sum]
                    })
            })
    }
}

/// Mixed-radix encoding of the nontrivial Smith coordinates, with the last radix fastest.
#[derive(Clone, Debug)]
struct SmithIndex {
    radices: Vec<usize>,
}

impl SmithIndex {
    fn generators(&self) -> Vec<usize> {
        self.radices
            .iter()
            .rev()
            .scan(1, |stride, &d| {
                let generator = *stride;
                *stride *= d;
                Some(generator)
            })
            .collect()
    }

    fn add(&self, a: usize, mut b: usize) -> usize {
        self.map_digits(a, |x, d| {
            let y = b % d;
            b /= d;
            if x >= d - y { x - (d - y) } else { x + y }
        })
    }

    fn negate(&self, id: usize) -> usize {
        self.map_digits(id, |x, d| if x == 0 { 0 } else { d - x })
    }

    fn map_digits(&self, mut id: usize, mut map: impl FnMut(usize, usize) -> usize) -> usize {
        let mut stride = 1;
        let mut result = 0;
        for &radix in self.radices.iter().rev() {
            result += stride * map(id % radix, radix);
            id /= radix;
            stride *= radix;
        }
        result
    }
}

struct BoundarySearch<'a> {
    form: &'a FiniteForm,
    target: usize,
    bosons: Vec<usize>,
    seen: BTreeSet<Vec<usize>>,
}

impl<'a> BoundarySearch<'a> {
    fn new(form: &'a FiniteForm, target: usize) -> Self {
        let bosons = form.nonvacuum_bosons();
        Self {
            form,
            target,
            bosons,
            seen: BTreeSet::new(),
        }
    }

    fn visit(
        &mut self,
        elements: Vec<usize>,
        generators: &mut Vec<usize>,
        on_subgroup: &mut impl FnMut(LagrangianSubgroup) -> bool,
    ) -> bool {
        if !self.seen.insert(elements.clone()) {
            return false;
        }
        if elements.len() == self.target {
            return on_subgroup(self.form.subgroup(&elements, generators));
        }
        for i in 0..self.bosons.len() {
            let boson = self.bosons[i];
            if elements.binary_search(&boson).is_ok()
                || generators
                    .iter()
                    .any(|&g| !self.form.is_orthogonal(g, boson))
            {
                continue;
            }
            if let Some(extension) = self.form.extend_subgroup(&elements, boson, self.target) {
                generators.push(boson);
                let done = self.visit(extension, generators, on_subgroup);
                generators.pop();
                if done {
                    return true;
                }
            }
        }
        false
    }
}

fn bounded_order(order: &BigInt, resource: &'static str, limit: usize) -> Result<usize> {
    order
        .to_usize()
        .filter(|&n| n <= limit)
        .ok_or(TopologicalOrderError::LimitExceeded { resource, limit })
}

fn turns(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn dot(a: &[BigInt], b: &[BigInt]) -> BigInt {
    a.iter()
        .zip(b)
        .filter(|(x, y)| !x.is_zero() && !y.is_zero())
        .map(|(x, y)| x * y)
        .sum()
}

fn diagonal_matrix(diagonal: &[Expr]) -> Vec<Vec<Expr>> {
    let mut result = vec![vec![Expr::integer(0); diagonal.len()]; diagonal.len()];
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = diagonal[i].clone();
    }
    result
}
