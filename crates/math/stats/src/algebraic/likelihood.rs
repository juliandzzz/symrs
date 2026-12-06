//! Algebraic maximum likelihood on multinomial models.

use symrs::{GroebnerBasis, ModuleIdealLimits, Polynomial, PolynomialIdeal, Symbol};

use super::polynomial::{LexBlocks, bounded_product, check_limit, derivative, rename, variable};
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

fn minimal_primes<'a>(primes: &[&'a PolynomialIdeal]) -> Result<Vec<&'a PolynomialIdeal>> {
    let generators = primes
        .iter()
        .map(|prime| prime.generators())
        .collect::<Vec<_>>();
    let mut minimal = Vec::new();
    'prime: for (i, &prime) in primes.iter().enumerate() {
        for (j, other) in generators.iter().enumerate() {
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
    localizer: Polynomial,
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
        let mut localizer = Polynomial::one();
        for symbol in support {
            let coordinate = variable(symbol)?;
            let residue = ideal.normal_form(&coordinate)?;
            if residue.is_zero() {
                return Ok(None);
            }
            localizer = multiply_in_quotient(&localizer, &residue, &ideal, limits)?;
        }
        let (pivots, normal_rows) = generic_normal_rows(&ideal, limits)?;
        for pivot in pivots {
            localizer = multiply_in_quotient(&localizer, &pivot, &ideal, limits)?;
        }
        debug_assert!(!localizer.is_zero(), "nonzero factors in a prime quotient");
        Ok(Some(Self {
            ideal,
            localizer,
            normal_rows,
        }))
    }

    fn degree(&self, limits: AlgebraicStatisticsLimits) -> Result<usize> {
        let coordinates = self.ideal.variables();
        let n = coordinates.len();
        let auxiliary = self.normal_rows.len() + 1;
        let groebner = limits.ideal.groebner;
        check_limit(
            n.saturating_mul(2).saturating_add(auxiliary) > groebner.max_variables,
            "likelihood incidence variables",
            groebner.max_variables,
        )?;
        check_limit(
            self.ideal.basis().len().saturating_add(n).saturating_add(1) > groebner.max_generators,
            "likelihood incidence generators",
            groebner.max_generators,
        )?;
        let blocks = LexBlocks::new(auxiliary, n, n);
        let multipliers = blocks.eliminated[1..]
            .iter()
            .map(variable)
            .collect::<Result<Vec<_>>>()?;
        let inverse = variable(&blocks.eliminated[0])?;
        let to_fiber = |p: &Polynomial| rename(p, coordinates, &blocks.fiber);
        let mut equations = self.ideal.basis().map_polynomials(to_fiber)?;
        equations.push(
            bounded_product(&inverse, &to_fiber(&self.localizer)?, groebner)? - Polynomial::one(),
        );
        for (col, (fiber, datum)) in blocks.fiber.iter().zip(&blocks.base).enumerate() {
            let mut normal = Polynomial::zero();
            for (row, multiplier) in self.normal_rows.iter().zip(&multipliers) {
                normal += bounded_product(multiplier, &to_fiber(&row[col])?, groebner)?;
            }
            equations
                .push(bounded_product(&variable(fiber)?, &normal, groebner)? - variable(datum)?);
        }
        let basis = GroebnerBasis::compute_with_limits(equations, groebner)?;
        let initial = blocks.fiber_initial_ideal(&basis);
        if !initial.is_dominant_over_affine_base() {
            return Ok(0);
        }
        initial.finite_length(limits.max_fiber_monomials)?.ok_or(
            AlgebraicStatisticsError::Invariant(
                "dominant likelihood incidence must have finite generic fibers",
            ),
        )
    }
}

fn generic_normal_rows(
    ideal: &PolynomialIdeal,
    limits: ModuleIdealLimits,
) -> Result<(Vec<Polynomial>, Vec<Vec<Polynomial>>)> {
    let coordinates = ideal.variables();
    let generators = ideal.generators();
    let matrix_limits = limits.sparse_matrix;
    let bound = matrix_limits.max_dense_entries;
    check_limit(
        generators.len().saturating_mul(coordinates.len()) > bound,
        "likelihood Jacobian entries",
        bound,
    )?;
    let jacobian = generators
        .iter()
        .map(|generator| {
            coordinates
                .iter()
                .map(|coordinate| Ok(ideal.normal_form(&derivative(generator, coordinate)?)?))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut echelon = jacobian.clone();
    let mut rows = (0..generators.len()).collect::<Vec<_>>();
    let mut pivots = Vec::new();
    let mut remaining = matrix_limits.max_field_operations;
    // Work in the prime quotient without division. Nonzero pivots identify a
    // dense smooth chart and independent rows of the original Jacobian.
    for col in 0..coordinates.len() {
        let rank = pivots.len();
        let Some(pivot_row) = (rank..rows.len()).find(|&r| !echelon[r][col].is_zero()) else {
            continue;
        };
        rows.swap(rank, pivot_row);
        echelon.swap(rank, pivot_row);
        let (top, below) = echelon.split_at_mut(rank + 1);
        let pivot_row = &top[rank];
        let pivot = &pivot_row[col];
        for row in below {
            let scale = std::mem::take(&mut row[col]);
            // A zero entry needs no elimination; otherwise perform a
            // fraction-free row operation valid where the pivot is nonzero.
            if scale.is_zero() {
                continue;
            }
            for (entry, pivot_entry) in row.iter_mut().zip(pivot_row).skip(col + 1) {
                remaining =
                    remaining
                        .checked_sub(3)
                        .ok_or(AlgebraicStatisticsError::ResourceLimit {
                            resource: "likelihood Jacobian field operations",
                            limit: matrix_limits.max_field_operations,
                        })?;
                let left = bounded_product(pivot, entry, limits.groebner)?;
                let right = bounded_product(&scale, pivot_entry, limits.groebner)?;
                *entry = ideal.normal_form(&(left - right))?;
            }
        }
        pivots.push(pivot.clone());
    }
    let normals = rows[..pivots.len()]
        .iter()
        .map(|&i| jacobian[i].clone())
        .collect();
    Ok((pivots, normals))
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
