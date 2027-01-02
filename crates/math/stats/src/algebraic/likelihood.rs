//! Algebraic maximum likelihood on multinomial models.

use std::cell::RefCell;

use num_rational::BigRational;

use symrs::math::linear::exact_field::FieldError;
use symrs::math::linear::fraction_free::rank_profile_with_pivots_metered;
use symrs::math::linear::normal_forms::DenseMatrix;
use symrs::math::linear::{CancelOnly, RingContext};
use symrs::math::{ModuleIdealLimits, SparseMatrixError};
use symrs::{
    Expr, GroebnerBasis, Polynomial, PolynomialIdeal, RationalFunction,
    SparseRationalFunctionMatrix, Symbol,
};
use symrs_core::{BudgetExceeded, WorkGuard};

use super::polynomial::{LexBlocks, bounded_product, check_limit, monomial, rename, variable};
use super::{AlgebraicStatisticsError, AlgebraicStatisticsLimits, Result};

/// Counts the generic complex critical points of multinomial likelihood.
///
/// The input ideal describes a homogeneous probability model or equations to
/// impose in its affine chart `Σp = 1`. Coordinates identically zero on the
/// entire normalized model are structural zeros, with no associated counts.
/// Other coordinates must be nonzero at a counted point. Only the smooth
/// locus of the reduced model contributes; an empty or nondominant likelihood
/// correspondence contributes zero.
/// A dense smooth chart suffices on each component: over any smooth point
/// the critical data form a linear subspace of dimension equal to the model
/// codimension. The incidence over an omitted proper closed subset therefore
/// has dimension less than the data space and cannot affect the generic count.
///
/// The count is computed over the field of independent data indeterminates.
/// It is not a count at one chosen specialization of the data.
pub fn maximum_likelihood_degree(
    model: &PolynomialIdeal,
    limits: AlgebraicStatisticsLimits,
) -> Result<usize> {
    let coordinates = model
        .variables()
        .iter()
        .map(variable)
        .collect::<Result<Vec<_>>>()?;
    if let Some(degree) = binomial_degree(model, &coordinates, limits)? {
        return Ok(degree);
    }
    let normalization = coordinates.iter().sum::<Polynomial>() - Polynomial::one();
    let normalized = PolynomialIdeal::new_with_limits(
        model.generators().into_iter().chain([normalization]),
        model.variables().iter().cloned(),
        limits.ideal,
    )?;
    let decomposition = normalized
        .primary_decomposition_with_limits(limits.primary.with_ideal_limits(limits.ideal))?;
    let primes = decomposition
        .iter()
        .map(|component| component.associated_prime())
        .collect::<Vec<_>>();
    let support = model
        .variables()
        .iter()
        .zip(&coordinates)
        .filter_map(|(name, coordinate)| {
            for prime in &primes {
                match prime.contains(coordinate) {
                    Ok(false) => return Some(Ok(name.clone())),
                    Ok(true) => (),
                    Err(error) => return Some(Err(error.into())),
                }
            }
            None
        })
        .collect::<Result<Vec<_>>>()?;
    let components = minimal_primes(&primes)?;
    // On the smooth locus, component intersections are excluded. Their
    // per-component critical incidence cannot dominate the data space.
    let mut total: usize = 0;
    for component in components {
        symrs_core::check_cancelled()?;
        if let Some(chart) = LikelihoodChart::new(component, &support, limits.ideal)? {
            let length = chart.degree(limits)?;
            total = total
                .checked_add(length)
                .filter(|&n| n <= limits.max_fiber_monomials)
                .ok_or(AlgebraicStatisticsError::ResourceLimit {
                    resource: "generic fiber standard monomials",
                    limit: limits.max_fiber_monomials,
                })?;
        }
    }
    Ok(total)
}

// On a homogeneous binomial model in the torus, the logarithmic tangent
// space is the common kernel of the exponent differences, even for translated
// or disconnected subtori. For a basis A of this space the score equations
// are A q = A u with q = (Σu)p: the all-ones vector belongs to the kernel.
// A u is generic in the whole target, so count the linear projection over
// independent margin indeterminates instead of adjoining counts and multipliers.
fn binomial_degree(
    model: &PolynomialIdeal,
    coordinates: &[Polynomial],
    limits: AlgebraicStatisticsLimits,
) -> Result<Option<usize>> {
    let variables = model.variables();
    let n = variables.len();
    if n == 0 || model.is_zero() {
        return Ok(None);
    }
    let generators = model.generators();
    let mut entries = Vec::new();
    for (row, generator) in generators.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let mut terms = generator.terms();
        let (Some((a, _)), Some((b, _)), None) = (terms.next(), terms.next(), terms.next()) else {
            return Ok(None);
        };
        let mut degree = 0_i128;
        for ((symbol, &i), &j) in generator.variables().iter().zip(a).zip(b) {
            let power = i64::from(i) - i64::from(j);
            degree += i128::from(power);
            if power != 0 {
                let column = variables
                    .binary_search(symbol)
                    .expect("generator lies in declared ring");
                entries.push((
                    row,
                    column,
                    RationalFunction::from_rational(BigRational::from_integer(power.into())),
                ));
            }
        }
        if degree != 0 {
            return Ok(None);
        }
    }
    // The boundary of each torus component has smaller dimension than the
    // target. Saturation removes entire coordinate components; components
    // contained in Σq=0 cannot dominate. If no normalized torus point exists,
    // retain the general decomposition to determine structural zeros.
    let product = monomial(variables.iter().cloned().map(|x| (x, 1)))?;
    let closure = model.saturate_with_limits(&product, limits.ideal)?;
    if closure.contains(&coordinates.iter().sum::<Polynomial>())? {
        return Ok(None);
    }
    let matrix_limits = limits.ideal.sparse_matrix;
    let differences = SparseRationalFunctionMatrix::from_triplets_with_limits(
        generators.len(),
        n,
        entries,
        matrix_limits,
    )?;
    let margins = differences.nullspace_basis_with_limits(matrix_limits)?;
    let blocks = LexBlocks::new(0, n, margins.columns());
    let mut equations = closure
        .basis()
        .map_polynomials(|p| rename(p, variables, &blocks.fiber))?;
    let mut terms = vec![Vec::new(); margins.columns()];
    for (i, j, weight) in margins.iter_nonzero() {
        symrs_core::check_cancelled()?;
        terms[j].push(weight.to_expr()? * Expr::from(&blocks.fiber[i]));
    }
    for (margin, target) in terms.into_iter().zip(&blocks.base) {
        equations.push(Polynomial::from_expr(
            &(Expr::add(margin) - Expr::from(target)),
        )?);
    }
    Ok(Some(generic_length(&blocks, equations, limits)?))
}

fn generic_length(
    blocks: &LexBlocks,
    equations: Vec<Polynomial>,
    limits: AlgebraicStatisticsLimits,
) -> Result<usize> {
    let basis = GroebnerBasis::compute_with_limits(equations, limits.ideal.groebner)?;
    let initial = blocks.fiber_initial_ideal(&basis);
    if !initial.is_dominant_over_affine_base() {
        return Ok(0);
    }
    initial
        .finite_length(limits.max_fiber_monomials)?
        .ok_or(AlgebraicStatisticsError::Invariant(
            "dominant likelihood incidence must have finite generic fibers",
        ))
}

fn minimal_primes<'a>(primes: &[&'a PolynomialIdeal]) -> Result<Vec<&'a PolynomialIdeal>> {
    let generators = primes
        .iter()
        .map(|prime| prime.generators())
        .collect::<Vec<_>>();
    let mut minimal = Vec::new();
    'prime: for (i, &prime) in primes.iter().enumerate() {
        for (j, other) in generators.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if i != j && generators_in_ideal(other, prime)? {
                continue 'prime;
            }
        }
        minimal.push(prime);
    }
    Ok(minimal)
}

fn generators_in_ideal(generators: &[Polynomial], ideal: &PolynomialIdeal) -> Result<bool> {
    for generator in generators {
        if !ideal.contains(generator)? {
            return Ok(false);
        }
    }
    Ok(true)
}

struct LikelihoodChart {
    ideal: PolynomialIdeal,
    normal_rows: Vec<Vec<Polynomial>>,
}

impl LikelihoodChart {
    fn new(
        component: &PolynomialIdeal,
        support: &[Symbol],
        limits: ModuleIdealLimits,
    ) -> Result<Option<Self>> {
        // Variables outside the global support occur only as their linear
        // equations in each reduced basis; the remaining rows are in Q[support].
        let generators = component.basis().cloned_polynomials_where(|p| {
            p.variables().iter().all(|symbol| support.contains(symbol))
        });
        let ideal = PolynomialIdeal::new_with_limits(generators, support.iter().cloned(), limits)?;
        // Generic data already invert every supported coordinate: u_i = p_i N_i.
        for symbol in support {
            symrs_core::check_cancelled()?;
            if ideal.contains(&variable(symbol)?)? {
                return Ok(None);
            }
        }
        // The incidence is the graph over X × A^codim of the chosen normals.
        // Its part over a rank drop or a singular point has dimension < n,
        // hence cannot meet generic data. No pivot product needs inversion.
        let normal_rows = generic_normal_rows(&ideal, limits)?;
        Ok(Some(Self { ideal, normal_rows }))
    }

    fn degree(&self, limits: AlgebraicStatisticsLimits) -> Result<usize> {
        let coordinates = self.ideal.variables();
        let n = coordinates.len();
        let auxiliary = self.normal_rows.len();
        let groebner = limits.ideal.groebner;
        check_limit(
            n.saturating_mul(2).saturating_add(auxiliary) > groebner.max_variables,
            "likelihood incidence variables",
            groebner.max_variables,
        )?;
        check_limit(
            self.ideal.basis().len().saturating_add(n) > groebner.max_generators,
            "likelihood incidence generators",
            groebner.max_generators,
        )?;
        let blocks = LexBlocks::new(auxiliary, n, n);
        let multipliers = blocks
            .eliminated
            .iter()
            .map(variable)
            .collect::<Result<Vec<_>>>()?;
        let to_fiber = |p: &Polynomial| rename(p, coordinates, &blocks.fiber);
        let mut equations = self.ideal.basis().map_polynomials(to_fiber)?;
        for (col, (fiber, datum)) in blocks.fiber.iter().zip(&blocks.base).enumerate() {
            symrs_core::check_cancelled()?;
            let mut normal = Polynomial::zero();
            for (row, multiplier) in self.normal_rows.iter().zip(&multipliers) {
                normal += bounded_product(multiplier, &to_fiber(&row[col])?, groebner)?;
            }
            equations
                .push(bounded_product(&variable(fiber)?, &normal, groebner)? - variable(datum)?);
        }
        generic_length(&blocks, equations, limits)
    }
}

fn generic_normal_rows(
    ideal: &PolynomialIdeal,
    limits: ModuleIdealLimits,
) -> Result<Vec<Vec<Polynomial>>> {
    let coordinates = ideal.variables();
    let generators = ideal.generators();
    let matrix_limits = limits.sparse_matrix;
    let bound = matrix_limits.max_dense_entries;
    check_limit(
        generators
            .len()
            .checked_mul(coordinates.len())
            .is_none_or(|entries| entries > bound),
        "likelihood Jacobian entries",
        bound,
    )?;
    let entries = generators
        .iter()
        .flat_map(|generator| {
            coordinates.iter().map(move |coordinate| {
                Ok(ideal.normal_form(&generator.partial_derivative(coordinate))?)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let width = coordinates.len();
    let overflow = || SparseMatrixError::DimensionOverflow {
        rows: generators.len(),
        columns: width,
    };
    let jacobian = DenseMatrix::new(generators.len(), width, entries).map_err(|_| overflow())?;
    let quotient = JacobianRing {
        ideal,
        limits,
        work: RefCell::new(WorkGuard::with_limit(Some(
            matrix_limits.max_field_operations,
        ))),
    };
    // The nonzero pivots cut out a dense smooth chart in this prime component.
    let profile = rank_profile_with_pivots_metered(&quotient, &jacobian, &mut CancelOnly).map_err(
        |error| match error {
            FieldError::Arithmetic(e) => e,
            FieldError::Cancelled(e) => AlgebraicStatisticsError::Cancelled(e),
            FieldError::Shape(_) => overflow().into(),
            FieldError::NonUnit => unreachable!("division-free Jacobian rank"),
        },
    )?;
    let normals = profile
        .pivot_rows
        .into_iter()
        .map(|i| jacobian.as_slice()[i * width..(i + 1) * width].to_vec())
        .collect();
    Ok(normals)
}

struct JacobianRing<'a> {
    ideal: &'a PolynomialIdeal,
    limits: ModuleIdealLimits,
    work: RefCell<WorkGuard>,
}

impl JacobianRing<'_> {
    // Count field operations, not the kernel meter’s row scans and zero probes.
    fn charge(&self) -> Result<()> {
        self.work.borrow_mut().tick().map_err(|error| match error {
            BudgetExceeded::Cancelled(error) => error.into(),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => {
                AlgebraicStatisticsError::ResourceLimit {
                    resource: "likelihood Jacobian field operations",
                    limit: self.limits.sparse_matrix.max_field_operations,
                }
            }
        })
    }
}

impl RingContext<Polynomial> for JacobianRing<'_> {
    type Error = AlgebraicStatisticsError;

    fn zero(&self) -> Polynomial {
        Polynomial::zero()
    }

    fn one(&self) -> Polynomial {
        Polynomial::one()
    }

    fn try_is_zero(&self, x: &Polynomial) -> Result<bool> {
        Ok(x.is_zero())
    }

    // Normal forms are a vector space; only products require reduction.
    fn add(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial> {
        self.charge()?;
        Ok(x + y)
    }

    fn sub(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial> {
        self.charge()?;
        Ok(x - y)
    }

    fn mul(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial> {
        self.charge()?;
        multiply_in_quotient(x, y, self.ideal, self.limits)
    }
}

fn multiply_in_quotient(
    left: &Polynomial,
    right: &Polynomial,
    ideal: &PolynomialIdeal,
    limits: ModuleIdealLimits,
) -> Result<Polynomial> {
    Ok(ideal.normal_form(&bounded_product(left, right, limits.groebner)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Expr;

    #[test]
    fn independent_two_way_margins_and_duplicate_cells() {
        for shape in [[2, 2], [2, 3], [3, 3]] {
            check_independence(&shape);
        }
    }

    #[test]
    fn independent_three_way_margins_and_duplicate_cells() {
        check_independence(&[2, 2, 2]);
    }

    fn check_independence(shape: &[usize]) {
        let size = shape.iter().product::<usize>();
        let variables: Vec<_> = (0..size).map(|i| Symbol::new(format!("p{i}"))).collect();
        let mut design = Vec::new();
        let mut stride = 1;
        for &levels in shape {
            for level in 0..levels {
                design.push(
                    (0..size)
                        .map(|i| i32::from(i / stride % levels == level))
                        .collect::<Vec<_>>(),
                );
            }
            stride *= levels;
        }
        assert_degree(&design, &variables, 1);
        design.reverse();
        design.push(design[0].clone());
        for row in &mut design {
            row.rotate_left(1);
        }
        assert_degree(&design, &variables, 1);
        // One duplicated cell adds one extra copy of its mass t. With
        // normalized one-way margins m_i this gives the generic equation
        // t(1-t)^(d-1) = ∏(m_i-t), of degree d.
        for row in &mut design {
            row.push(row[0]);
        }
        let mut names = variables;
        names.push(Symbol::new("duplicate"));
        assert_degree(&design, &names, shape.len());
    }

    fn assert_degree(design: &[Vec<i32>], variables: &[Symbol], expected: usize) {
        let limits = AlgebraicStatisticsLimits::default();
        let model = crate::algebraic::toric_ideal(design, variables, limits).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), expected);
    }

    #[test]
    fn quadratic_curve_excludes_coordinate_zeros_without_localizing() {
        // (p,q,r) = (t,t²,1-t-t²). Clearing the poles of the logarithmic
        // derivative gives a quadratic with two distinct generic roots.
        let [p, q, _] = ["p", "q", "r"].map(Expr::symbol);
        let curve = Polynomial::from_expr(&(q - &p * &p)).unwrap();
        let model = PolynomialIdeal::new([curve], ["p", "q", "r"].map(Symbol::new)).unwrap();
        let limits = AlgebraicStatisticsLimits::default();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 2);
        assert!(matches!(
            maximum_likelihood_degree(&model, limits.with_max_fiber_monomials(1)),
            Err(AlgebraicStatisticsError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn saturated_projection_ignores_coordinate_components_but_preserves_structural_zeros() {
        let [p, q, r] = ["p", "q", "r"].map(Expr::symbol);
        let limits = AlgebraicStatisticsLimits::default();
        let equation = Polynomial::from_expr(&(&p * (&q - &r))).unwrap();
        let model = PolynomialIdeal::new([equation], ["p", "q", "r"].map(Symbol::new)).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 1);
        // All torus solutions lie in Σp=0, but the normalized model is (0,1).
        let equation = Polynomial::from_expr(&(&p * (&p + &q))).unwrap();
        let model = PolynomialIdeal::new([equation], ["p", "q"].map(Symbol::new)).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 1);
    }

    #[test]
    fn non_binomial_line_has_two_generic_critical_points() {
        let names = ["a", "b", "c"];
        let [a, b, c] = names.map(Expr::symbol);
        let line = Polynomial::from_expr(&(a + b * Expr::integer(2) - c)).unwrap();
        let model = PolynomialIdeal::new([line], names.map(Symbol::new)).unwrap();
        assert_eq!(
            maximum_likelihood_degree(&model, AlgebraicStatisticsLimits::default()).unwrap(),
            2
        );
    }

    #[test]
    fn algebraic_statistics_ml_degree_independence_and_structural_zero() {
        let names = ["p00", "p01", "p10", "p11"];
        let [a, b, c, d] = names.map(Expr::symbol);
        let limits = AlgebraicStatisticsLimits::default();
        let independence = Polynomial::from_expr(&(&a * &d - &b * &c)).unwrap();
        let model = PolynomialIdeal::new([independence], names.map(Symbol::new)).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 1);
        let zero = Polynomial::from_expr(&d).unwrap();
        let support_model = PolynomialIdeal::new([zero], names.map(Symbol::new)).unwrap();
        assert_eq!(
            maximum_likelihood_degree(&support_model, limits).unwrap(),
            1
        );
    }

    #[test]
    fn algebraic_statistics_ml_degree_hardy_weinberg_and_conic() {
        let names = ["a", "b", "c"];
        let [a, b, c] = names.map(Expr::symbol);
        let hw = Polynomial::from_expr(&(&b * &b - Expr::integer(4) * &a * &c)).unwrap();
        let regular_conic = Polynomial::from_expr(&(&b * &b - &a * &c)).unwrap();
        let hw = PolynomialIdeal::new([hw], names.map(Symbol::new)).unwrap();
        let regular_conic = PolynomialIdeal::new([regular_conic], names.map(Symbol::new)).unwrap();
        let limits = AlgebraicStatisticsLimits::default();
        assert_eq!(maximum_likelihood_degree(&hw, limits).unwrap(), 1);
        assert_eq!(
            maximum_likelihood_degree(&regular_conic, limits).unwrap(),
            2
        );
    }

    #[test]
    fn twisted_cubic_normals_have_rank_two_only_after_quotient_reduction() {
        let names = ["a", "b", "c", "d"];
        let [a, b, c, d] = names.map(Expr::symbol);
        let minors = [&a * &c - &b * &b, &a * &d - &b * &c, &b * &d - &c * &c];
        let ideal = PolynomialIdeal::new(
            minors.map(|p| Polynomial::from_expr(&p).unwrap()),
            names.map(Symbol::new),
        )
        .unwrap();
        let limits = ModuleIdealLimits::default();
        let normals = generic_normal_rows(&ideal, limits).unwrap();
        assert_eq!(normals.len(), 2);

        assert_eq!(
            maximum_likelihood_degree(&ideal, AlgebraicStatisticsLimits::default()).unwrap(),
            3
        );

        let limits = limits.with_sparse_matrix(limits.sparse_matrix.with_max_field_operations(0));
        assert!(matches!(
            generic_normal_rows(&ideal, limits),
            Err(AlgebraicStatisticsError::ResourceLimit {
                resource: "likelihood Jacobian field operations",
                limit: 0,
            })
        ));
    }

    #[test]
    fn algebraic_statistics_ml_degree_reducible_and_excluded_components() {
        let names = ["p", "q", "r"];
        let [a, b, c] = names.map(Expr::symbol);
        let limits = AlgebraicStatisticsLimits::default();
        let union = Polynomial::from_expr(&((&a - &b) * (&b - &c))).unwrap();
        let model = PolynomialIdeal::new([union], names.map(Symbol::new)).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 2);
        let excluded = Polynomial::from_expr(&(&a * &b)).unwrap();
        let model = PolynomialIdeal::new([excluded], names.map(Symbol::new)).unwrap();
        assert_eq!(maximum_likelihood_degree(&model, limits).unwrap(), 0);
    }

    #[test]
    fn algebraic_statistics_ml_degree_nondominant_in_data_space() {
        let names = ["p", "q", "r"];
        let [p, q, _] = names.map(Expr::symbol);
        // The normalized line (t, -t, 1) has score (u_p + u_q)/t. It
        // becomes identically zero for some data but has no generic roots.
        let equation = Polynomial::from_expr(&(p + q)).unwrap();
        let model = PolynomialIdeal::new([equation], names.map(Symbol::new)).unwrap();
        assert_eq!(
            maximum_likelihood_degree(&model, AlgebraicStatisticsLimits::default()).unwrap(),
            0
        );
    }
}
