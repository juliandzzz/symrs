//! Symbolic IR, weighted hypergraph tensors, and explicit tagged axiom profiles.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, Symbol};

use crate::{Result, TcsError};

/// Hard structural upper bound supported by `u16` subset bitmasks.
pub const MAX_SUPPORTED_SITES: usize = u16::BITS as usize;

/// Optional budgets controlling spectral-geometry LP, SMT-NRA, ball, and search work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralGeomLimits {
    /// Maximum number of tensor sites `|J|` allowed for subset enumeration.
    pub max_sites: usize,
    /// Maximum exact rational simplex pivots.
    pub max_lp_pivots: usize,
    /// Maximum SMT-NRA theory checks.
    pub max_smt_theory_checks: usize,
    /// Working precision for `RealBall` evaluations (128 fractional bits by default).
    pub ball_precision_bits: u32,
    /// Finite values request additional numerical restarts beyond the exact cut optimum.
    pub max_search_restarts: usize,
    /// Maximum Nelder-Mead iterations per restart.
    pub max_search_iterations: usize,
    /// Maximum denominator when rounding candidate coordinates to exact rationals.
    pub max_rounding_denominator: u64,
}

impl Default for SpectralGeomLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl SpectralGeomLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_sites: usize::MAX,
            max_lp_pivots: usize::MAX,
            max_smt_theory_checks: usize::MAX,
            ball_precision_bits: 128,
            max_search_restarts: usize::MAX,
            max_search_iterations: usize::MAX,
            max_rounding_denominator: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_sites(mut self, value: usize) -> Self {
        self.max_sites = value;
        self
    }

    #[must_use]
    pub const fn with_max_lp_pivots(mut self, value: usize) -> Self {
        self.max_lp_pivots = value;
        self
    }

    #[must_use]
    pub const fn with_max_smt_theory_checks(mut self, value: usize) -> Self {
        self.max_smt_theory_checks = value;
        self
    }

    #[must_use]
    pub const fn with_ball_precision_bits(mut self, value: u32) -> Self {
        self.ball_precision_bits = value;
        self
    }

    #[must_use]
    pub const fn with_max_search_restarts(mut self, value: usize) -> Self {
        self.max_search_restarts = value;
        self
    }

    #[must_use]
    pub const fn with_max_search_iterations(mut self, value: usize) -> Self {
        self.max_search_iterations = value;
        self
    }

    #[must_use]
    pub const fn with_max_rounding_denominator(mut self, value: u64) -> Self {
        self.max_rounding_denominator = value;
        self
    }

    pub(crate) fn validate_sites(&self, site_count: usize) -> Result<()> {
        if site_count < 2 {
            return Err(TcsError::InvalidInput(
                "spectral geometry requires at least two sites",
            ));
        }
        if site_count > MAX_SUPPORTED_SITES {
            return Err(TcsError::InvalidInput(
                "site set does not fit a u16 subset mask",
            ));
        }
        if site_count > self.max_sites {
            return Err(TcsError::LimitExceeded("spectral geometry site count"));
        }
        Ok(())
    }
}

/// An explicit, auditable mathematical premise recorded on every proof certificate.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum AxiomId {
    /// Every subset spectral cost satisfies `delta_S >= 0`.
    NonNegativity,
    /// Homogeneous normalization `delta_J = 1` on the full site set `J`.
    Normalization,
    /// Subset monotonicity `S_1 subseteq S_2 => delta_{S_1} <= delta_{S_2}`.
    SubsetMonotonicity,
    /// Wire metric triangle inequality `d_{ik} <= d_{ij} + d_{jk}`.
    WireTriangleInequality,
    /// Intersecting submodularity `delta_{A cup B} + delta_{A cap B} <= delta_A + delta_B`
    /// for `A cap B != empty` (with `delta(singleton) = 0`) and Strassen-Behrend `2 delta_3 <= perimeter`.
    Subadditivity,
    /// 1D flattening-rank / cut upper bounds.
    FlatteningCutBound,
    /// Exact Euclidean 3-point identity `delta_{ijk} = (d_{ij} + d_{jk} + d_{ik}) / 2`.
    EuclideanTrianglePerimeter,
    /// CAT(0) 4-point Ptolemy inequality `d_{ac} d_{bd} <= d_{ab} d_{cd} + d_{ad} d_{bc}`.
    Cat0Ptolemy,
    /// CAT(0) Berg-Nikolaev 4-point inequality `d_{ac}^2 + d_{bd}^2 <= d_{ab}^2 + d_{bc}^2 + d_{cd}^2 + d_{da}^2`.
    Cat0Quad,
    /// Centered Euclidean Gram matrix PSD and rank `<= d` (Cayley-Menger constraints).
    EuclideanGramPsd(usize),
    /// Calibrated non-Euclidean unit-arm tripod primitive (`d_{ij} = 2`, `delta_{012} = 8/3`).
    CalibratedTripod,
}

impl AxiomId {
    /// Stable machine-readable tag stored in JSON/Lean certificates.
    #[must_use]
    pub fn tag(self) -> String {
        match self {
            Self::NonNegativity => "non_negativity".to_owned(),
            Self::Normalization => "normalization".to_owned(),
            Self::SubsetMonotonicity => "subset_monotonicity".to_owned(),
            Self::WireTriangleInequality => "wire_triangle_inequality".to_owned(),
            Self::Subadditivity => "subadditivity".to_owned(),
            Self::FlatteningCutBound => "flattening_cut_bound".to_owned(),
            Self::EuclideanTrianglePerimeter => "euclidean_triangle_perimeter".to_owned(),
            Self::Cat0Ptolemy => "cat0_ptolemy".to_owned(),
            Self::Cat0Quad => "cat0_quad".to_owned(),
            Self::EuclideanGramPsd(dim) => format!("euclidean_gram_psd_{dim}d"),
            Self::CalibratedTripod => "calibrated_tripod".to_owned(),
        }
    }

    /// Whether this axiom introduces nonlinear polynomial constraints.
    #[must_use]
    pub const fn is_nonlinear(self) -> bool {
        matches!(
            self,
            Self::Cat0Ptolemy | Self::Cat0Quad | Self::EuclideanGramPsd(_)
        )
    }
}

impl fmt::Display for AxiomId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.tag())
    }
}

/// An explicit, pluggable collection of spectral-geometry premises.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AxiomProfile {
    name: String,
    axioms: BTreeSet<AxiomId>,
}

impl AxiomProfile {
    /// Constructs a custom profile from an explicit list of axioms.
    #[must_use]
    pub fn custom(name: impl Into<String>, axioms: impl IntoIterator<Item = AxiomId>) -> Self {
        Self {
            name: name.into(),
            axioms: axioms.into_iter().collect(),
        }
    }

    /// Minimal linear spectral axioms: nonnegativity, normalization, monotonicity, triangle, subadditivity.
    #[must_use]
    pub fn base_spectral() -> Self {
        Self::custom(
            "BaseSpectral",
            [
                AxiomId::NonNegativity,
                AxiomId::Normalization,
                AxiomId::SubsetMonotonicity,
                AxiomId::WireTriangleInequality,
                AxiomId::Subadditivity,
            ],
        )
    }

    /// `BaseSpectral` plus the exact Euclidean 3-point half-perimeter identity.
    #[must_use]
    pub fn euclidean_triangle() -> Self {
        Self::base_spectral()
            .with_name("EuclideanTriangle")
            .with_axiom(AxiomId::EuclideanTrianglePerimeter)
    }

    /// `BaseSpectral` plus CAT(0) 4-point Ptolemy and Berg-Nikolaev inequalities.
    #[must_use]
    pub fn cat0_metric() -> Self {
        Self::base_spectral()
            .with_name("CAT0Metric")
            .with_axiom(AxiomId::Cat0Ptolemy)
            .with_axiom(AxiomId::Cat0Quad)
    }

    /// Finite-dimensional Euclidean chart of dimension `dim`.
    pub fn euclidean_chart(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(TcsError::InvalidInput(
                "Euclidean chart dimension must be at least one",
            ));
        }
        let mut profile = Self::base_spectral()
            .with_name(format!("EuclideanChart({dim})"))
            .with_axiom(AxiomId::EuclideanGramPsd(dim));
        if dim >= 2 {
            profile = profile.with_axiom(AxiomId::EuclideanTrianglePerimeter);
        }
        Ok(profile)
    }

    /// `BaseSpectral` plus the calibrated non-Euclidean unit-arm tripod primitive.
    #[must_use]
    pub fn calibrated_tripod() -> Self {
        Self::base_spectral()
            .with_name("CalibratedTripod")
            .with_axiom(AxiomId::CalibratedTripod)
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    #[must_use]
    pub fn with_axiom(mut self, axiom: AxiomId) -> Self {
        self.axioms.insert(axiom);
        self
    }

    #[must_use]
    pub fn without_axiom(mut self, axiom: AxiomId) -> Self {
        self.axioms.remove(&axiom);
        self
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn axioms(&self) -> &BTreeSet<AxiomId> {
        &self.axioms
    }

    #[must_use]
    pub fn contains(&self, axiom: AxiomId) -> bool {
        self.axioms.contains(&axiom)
    }

    #[must_use]
    pub fn has_nonlinear_axioms(&self) -> bool {
        self.axioms.iter().copied().any(AxiomId::is_nonlinear)
    }

    /// Sorted machine-readable axiom tags for certificates.
    #[must_use]
    pub fn tags(&self) -> Vec<String> {
        self.axioms.iter().copied().map(AxiomId::tag).collect()
    }
}

/// Encodes a vertex list into a canonical `u16` subset bitmask (requiring `|S| >= 2`).
pub fn subset_mask(site_count: usize, vertices: &[usize]) -> Result<u16> {
    if !(2..=MAX_SUPPORTED_SITES).contains(&site_count) {
        return Err(TcsError::InvalidInput(
            "site count must be between 2 and 16",
        ));
    }
    let mut mask = 0_u16;
    for &v in vertices {
        if v >= site_count {
            return Err(TcsError::InvalidInput("vertex index out of range"));
        }
        mask |= 1_u16 << v;
    }
    if mask.count_ones() < 2 {
        return Err(TcsError::InvalidInput(
            "spectral subset must contain at least two distinct sites",
        ));
    }
    Ok(mask)
}

/// Returns the canonical bitmask `{i, j}` for `i != j`.
#[must_use]
pub fn pair_mask(i: usize, j: usize) -> u16 {
    debug_assert_ne!(i, j);
    (1_u16 << i) | (1_u16 << j)
}

/// Returns the full-set bitmask `{0, ..., site_count - 1}`.
#[must_use]
pub fn full_mask(site_count: usize) -> u16 {
    debug_assert!(site_count <= MAX_SUPPORTED_SITES);
    ((1_u32 << site_count) - 1) as u16
}

/// Decodes a subset bitmask into sorted zero-based site indices.
#[must_use]
pub fn mask_vertices(mask: u16) -> Vec<usize> {
    (0..MAX_SUPPORTED_SITES)
        .filter(|&i| (mask & (1_u16 << i)) != 0)
        .collect()
}

/// Lists all subsets of `{0, ..., site_count - 1}` of cardinality at least 2 in mask order.
#[must_use]
pub fn subsets_ge2(site_count: usize) -> Vec<u16> {
    (1..=full_mask(site_count))
        .filter(|m| m.count_ones() >= 2)
        .collect()
}

/// Canonical variable name (`d_i_j` for pairs, `delta_i_j_k_...` for larger subsets).
#[must_use]
pub fn subset_var_name(mask: u16) -> String {
    let verts = mask_vertices(mask);
    let suffix = verts
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("_");
    if verts.len() == 2 {
        format!("d_{suffix}")
    } else {
        format!("delta_{suffix}")
    }
}

/// Canonical symbolic `Symbol` for a subset spectral variable.
#[must_use]
pub fn subset_symbol(mask: u16) -> Symbol {
    Symbol::new(subset_var_name(mask))
}

/// A weighted hypergraph tensor `T_W = bigotimes_{S subseteq J} Delta_S(2)^{W(S)}`.
///
/// Two-element subsets represent bipartite wires `E_{ab}(2)` and larger subsets
/// represent shared diagonal tensors `Delta_S(2)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightedHypergraphTensor {
    site_count: usize,
    weights: BTreeMap<u16, BigRational>,
}

impl WeightedHypergraphTensor {
    /// Constructs a weighted hypergraph tensor from nonnegative rational subset weights.
    pub fn new(
        site_count: usize,
        weighted_subsets: impl IntoIterator<Item = (Vec<usize>, BigRational)>,
    ) -> Result<Self> {
        if !(2..=MAX_SUPPORTED_SITES).contains(&site_count) {
            return Err(TcsError::InvalidInput(
                "site count must be between 2 and 16",
            ));
        }
        let mut weights: BTreeMap<u16, BigRational> = BTreeMap::new();
        for (vertices, weight) in weighted_subsets {
            if weight.is_negative() {
                return Err(TcsError::InvalidInput(
                    "hypergraph tensor weights must be nonnegative",
                ));
            }
            let mask = subset_mask(site_count, &vertices)?;
            if !weight.is_zero() {
                *weights.entry(mask).or_insert_with(BigRational::zero) += weight;
            }
        }
        Ok(Self {
            site_count,
            weights,
        })
    }

    /// Constructs a graph wire tensor from weighted edges `(u, v, weight)`.
    pub fn from_graph_edges(
        site_count: usize,
        edges: impl IntoIterator<Item = (usize, usize, BigRational)>,
    ) -> Result<Self> {
        Self::new(
            site_count,
            edges.into_iter().map(|(u, v, w)| (vec![u, v], w)),
        )
    }

    /// The matrix-multiplication tensor `<2^a, 2^b, 2^c>` on 3 sites.
    pub fn matrix_multiplication(a: BigRational, b: BigRational, c: BigRational) -> Result<Self> {
        Self::from_graph_edges(3, [(0, 1, a), (1, 2, b), (0, 2, c)])
    }

    /// The square matrix-multiplication triangle `<2, 2, 2>` (`K_3`).
    #[must_use]
    pub fn triangle() -> Self {
        Self::matrix_multiplication(BigRational::one(), BigRational::one(), BigRational::one())
            .expect("valid 3-site triangle")
    }

    /// The `k`-cycle wire tensor `C_k` (`k >= 3`).
    pub fn cycle(k: usize) -> Result<Self> {
        if k < 3 {
            return Err(TcsError::InvalidInput("cycle tensor requires k >= 3"));
        }
        let edges = (0..k).map(|i| (i, (i + 1) % k, BigRational::one()));
        Self::from_graph_edges(k, edges)
    }

    /// The complete graph wire tensor `K_k` (`k >= 2`).
    pub fn complete_graph(k: usize) -> Result<Self> {
        let edges = (0..k).flat_map(|i| (i + 1..k).map(move |j| (i, j, BigRational::one())));
        Self::from_graph_edges(k, edges)
    }

    /// The complete `r`-uniform hypergraph tensor on `k` sites (`2 <= r <= k`).
    pub fn complete_uniform_hypergraph(k: usize, r: usize) -> Result<Self> {
        if r < 2 || r > k || k > MAX_SUPPORTED_SITES {
            return Err(TcsError::InvalidInput(
                "uniform hypergraph requires 2 <= r <= k <= 16",
            ));
        }
        let terms = subsets_ge2(k)
            .into_iter()
            .filter(|m| m.count_ones() as usize == r)
            .map(|m| (mask_vertices(m), BigRational::one()));
        Self::new(k, terms)
    }

    /// Kronecker product on the same site set (weights add strictly).
    pub fn tensor_product(&self, other: &Self) -> Result<Self> {
        if self.site_count != other.site_count {
            return Err(TcsError::InvalidInput(
                "tensor product requires matching site counts",
            ));
        }
        let mut weights = self.weights.clone();
        for (&mask, w) in &other.weights {
            *weights.entry(mask).or_insert_with(BigRational::zero) += w;
        }
        Ok(Self {
            site_count: self.site_count,
            weights,
        })
    }

    #[must_use]
    pub const fn site_count(&self) -> usize {
        self.site_count
    }

    #[must_use]
    pub fn weights(&self) -> &BTreeMap<u16, BigRational> {
        &self.weights
    }

    /// Converts the tensor's log-spectral value `sum_S W(S) delta_S` into a linear spectral expression.
    #[must_use]
    pub fn to_linear_expr(&self) -> LinearSpectralExpr {
        LinearSpectralExpr {
            site_count: self.site_count,
            coefficients: self.weights.clone(),
            constant: BigRational::zero(),
        }
    }

    /// Symbolic additive-sum upper bound `max_cost + delta_S * log_2(branch_count)`.
    pub fn additive_sum_upper_bound(
        &self,
        max_branch_cost: &Expr,
        shared_sites: &[usize],
        branch_count: usize,
    ) -> Result<Expr> {
        if branch_count == 0 {
            return Err(TcsError::InvalidInput("branch count must be at least one"));
        }
        let mask = subset_mask(self.site_count, shared_sites)?;
        if branch_count == 1 {
            return Ok(max_branch_cost.clone());
        }
        let delta = Expr::symbol(subset_symbol(mask));
        let log_branch = Expr::apply("log", [Expr::integer(BigInt::from(branch_count))]);
        let log_two = Expr::apply("log", [Expr::integer(2_i64)]);
        let inv_log_two = Expr::pow(log_two, -1)
            .map_err(|_| TcsError::InvalidInput("failed to construct log2 factor"))?;
        Ok(max_branch_cost.clone() + delta * log_branch * inv_log_two)
    }
}

/// An exact linear form `constant + sum_S c_S * delta_S` over subset spectral variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearSpectralExpr {
    site_count: usize,
    coefficients: BTreeMap<u16, BigRational>,
    constant: BigRational,
}

impl LinearSpectralExpr {
    pub fn new(
        site_count: usize,
        terms: impl IntoIterator<Item = (Vec<usize>, BigRational)>,
        constant: BigRational,
    ) -> Result<Self> {
        if !(2..=MAX_SUPPORTED_SITES).contains(&site_count) {
            return Err(TcsError::InvalidInput(
                "site count must be between 2 and 16",
            ));
        }
        let mut coefficients: BTreeMap<u16, BigRational> = BTreeMap::new();
        for (vertices, coeff) in terms {
            let mask = subset_mask(site_count, &vertices)?;
            let entry = coefficients.entry(mask).or_insert_with(BigRational::zero);
            *entry += coeff;
            if entry.is_zero() {
                coefficients.remove(&mask);
            }
        }
        Ok(Self {
            site_count,
            coefficients,
            constant,
        })
    }

    #[must_use]
    pub const fn site_count(&self) -> usize {
        self.site_count
    }

    #[must_use]
    pub fn coefficients(&self) -> &BTreeMap<u16, BigRational> {
        &self.coefficients
    }

    #[must_use]
    pub fn constant(&self) -> &BigRational {
        &self.constant
    }

    /// Renders this linear form as a symbolic `Expr`.
    #[must_use]
    pub fn to_expr(&self) -> Expr {
        let mut acc =
            Expr::from_rational(self.constant.clone()).expect("canonical rational constant");
        for (&mask, coeff) in &self.coefficients {
            let c = Expr::from_rational(coeff.clone()).expect("canonical rational coefficient");
            acc += c * Expr::symbol(subset_symbol(mask));
        }
        acc
    }
}

/// Exact rectangular matrix multiplication exponent `omega(a, b, c)` from the
/// calibrated spectral-geometry formula for positive weights `a, b, c > 0`.
///
/// Sorting the weights as `x >= y >= z > 0`, returns
/// `x + y + max(0, (x + y) * z - x * y)^2 / (4 * x * y * z)`.
pub fn rectangular_mm_exponent(
    a: &BigRational,
    b: &BigRational,
    c: &BigRational,
) -> Result<BigRational> {
    if !a.is_positive() || !b.is_positive() || !c.is_positive() {
        return Err(TcsError::InvalidInput(
            "rectangular matrix multiplication exponents require strictly positive weights",
        ));
    }
    let mut sorted = [a.clone(), b.clone(), c.clone()];
    sorted.sort_by(|u, v| v.cmp(u));
    let [x, y, z] = sorted;
    let excess = (&x + &y) * &z - &x * &y;
    if !excess.is_positive() {
        return Ok(x + y);
    }
    let denom = BigRational::from_integer(BigInt::from(4)) * &x * &y * &z;
    Ok(x + y + (&excess * &excess) / denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subset_masks_use_all_sixteen_bits_without_truncating_the_limit() {
        const LIMITS: SpectralGeomLimits = SpectralGeomLimits::unbounded().with_max_sites(24);
        assert_eq!(LIMITS.max_sites, 24);
        assert_eq!(LIMITS.validate_sites(16), Ok(()));
        assert_eq!(subset_mask(16, &[0, 15]), Ok(0x8001));
        assert_eq!(full_mask(16), u16::MAX);
        let masks = subsets_ge2(16);
        assert_eq!(masks.len(), 65_536 - 17);
        assert_eq!(masks.last(), Some(&u16::MAX));
        assert!(WeightedHypergraphTensor::complete_graph(17).is_err());
        assert!(matches!(
            LIMITS.validate_sites(17),
            Err(TcsError::InvalidInput(_))
        ));
    }

    #[test]
    fn rectangular_mm_exponent_matches_square_and_dual_bounds() {
        let one = BigRational::one();
        assert_eq!(
            rectangular_mm_exponent(&one, &one, &one).unwrap(),
            BigRational::new(9.into(), 4.into())
        );
        let half = BigRational::new(1.into(), 2.into());
        assert_eq!(
            rectangular_mm_exponent(&one, &one, &half).unwrap(),
            BigRational::from_integer(2.into())
        );
        let three_quarters = BigRational::new(3.into(), 4.into());
        assert_eq!(
            rectangular_mm_exponent(&one, &three_quarters, &one).unwrap(),
            BigRational::new(25.into(), 12.into())
        );
        assert!(rectangular_mm_exponent(&BigRational::zero(), &one, &one).is_err());
    }
}
