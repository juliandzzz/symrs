//! Exact pentagon solving in finite, multiplicity-free associator gauges.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, Symbol, free_symbols};
use symrs_algebra::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use symrs_algebra::ideal::groebner::{GroebnerBasis, GroebnerBasisError, GroebnerLimits};
use symrs_algebra::{Polynomial, UniPolynomial};
use symrs_core::ExactConstant;
use symrs_core::traversal::substitute_symbols;

use super::pentagon::pentagon_constraints;
use super::{FSymbolKey, FSymbols, FusionCategory, FusionRing, external_blocks};
use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

/// Options for finite pentagon solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PentagonSolveOptions {
    /// Bounds for rank and for the degrees of generated and reduced-basis polynomials.
    /// The basis size bounds the reduced basis; the backend separately bounds intermediate work.
    pub limits: TopologicalOrderLimits,
    /// Include nonunitary solutions, such as the Yang–Lee conjugate of Fibonacci.
    pub include_nonunitary: bool,
}

impl Default for PentagonSolveOptions {
    fn default() -> Self {
        Self {
            limits: TopologicalOrderLimits::default(),
            include_nonunitary: true,
        }
    }
}

impl PentagonSolveOptions {
    /// Set the exact computation limits.
    #[must_use]
    pub const fn with_limits(mut self, limits: TopologicalOrderLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Select whether to return nonunitary solutions.
    #[must_use]
    pub const fn with_include_nonunitary(mut self, include_nonunitary: bool) -> Self {
        self.include_nonunitary = include_nonunitary;
        self
    }
}

/// Solve the exact pentagon equations in a supported gauge, including nonunitary solutions.
///
/// # Errors
/// Returns an error for an unsupported fusion tensor, incomplete root isolation,
/// resource exhaustion, or failed exact verification.
pub fn solve_pentagon(
    ring: &FusionRing,
    limits: TopologicalOrderLimits,
) -> Result<Vec<FusionCategory>> {
    solve_pentagon_with_options(ring, PentagonSolveOptions::default().with_limits(limits))
}

/// Return one associator per gauge class on the fixed object indices of a supported tensor.
///
/// Support covers the trivial ring, cyclic groups of order two and three, Fibonacci,
/// and Ising. Solutions are not quotiented by permutations of the object indices.
///
/// # Errors
/// Rejects unsupported gauge slices or multiplicities and reports configured bounds,
/// inability to isolate all roots, and exact verification failures as errors.
pub fn solve_pentagon_with_options(
    ring: &FusionRing,
    options: PentagonSolveOptions,
) -> Result<Vec<FusionCategory>> {
    let gauge = Gauge::for_ring(ring, options.limits)?;
    GaugeAssociator::new(ring, gauge)?.solve(options)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gauge {
    Cyclic(usize),
    Fibonacci,
    Ising { group_element: usize, sigma: usize },
}

impl Gauge {
    fn for_ring(ring: &FusionRing, limits: TopologicalOrderLimits) -> Result<Self> {
        let rank = ring.rank();
        enforce_bound("rank", rank, limits.max_rank)?;
        ring.require_multiplicity_free()?;
        if rank <= 3 && agrees_with(ring, |a, b, c| (a + b) % rank == c) {
            return Ok(Self::Cyclic(rank));
        }
        if rank == 2
            && agrees_with(ring, |a, b, c| {
                if a == 0 {
                    b == c
                } else if b == 0 {
                    a == c
                } else {
                    true
                }
            })
        {
            return Ok(Self::Fibonacci);
        }
        if rank == 3 {
            for (g, sigma) in [(1, 2), (2, 1)] {
                if agrees_with(ring, |a, b, c| {
                    if a == 0 {
                        b == c
                    } else if b == 0 {
                        a == c
                    } else if a == g && b == g {
                        c == 0
                    } else if a == sigma && b == sigma {
                        c != sigma
                    } else {
                        c == sigma
                    }
                }) {
                    return Ok(Self::Ising {
                        group_element: g,
                        sigma,
                    });
                }
            }
        }
        Err(unsolvable("unsupported gauge slice for this fusion tensor"))
    }

    fn symbol(self, key: FSymbolKey, parameter: &Expr) -> Expr {
        let FSymbolKey { a, b, c, d, e, f } = key;
        if key.has_vacuum_input() {
            return Expr::integer(1);
        }
        match self {
            // The carry cocycle sweeps one representative of every class in H³(Zₙ, C×).
            Self::Cyclic(n) => match (b + c >= n, a) {
                (true, 1) => parameter.clone(),
                (true, 2) => parameter * parameter,
                _ => Expr::integer(1),
            },
            // Before gauge fixing, the unit-output pentagons give a² + b c s = 1
            // and the other pentagons give a = b c s. Thus b and c cannot vanish;
            // rescale the trivalent bases so that the (0,1) entry is one.
            Self::Fibonacci => match (d, e, f) {
                (0, _, _) => Expr::symbol("scalar"),
                (_, 0, 0) => parameter.clone(),
                (_, 0, _) => Expr::integer(1),
                (_, _, 0) => Expr::symbol("lower"),
                _ => Expr::symbol("diagonal"),
            },
            // Tambara–Yamagami normal form on Z₂: x = χ(g,g) = χ(g,g)⁻¹.
            // The pentagon and invertibility determine x and the remaining scalar τ.
            Self::Ising {
                group_element: g,
                sigma,
            } => {
                let twist = || Expr::symbol("bicharacter");
                if (a, b, c) == (sigma, sigma, sigma) {
                    if (e, f) == (g, g) {
                        parameter * twist()
                    } else {
                        parameter.clone()
                    }
                } else if (a, b, c) == (g, sigma, g) || ((a, b, c) == (sigma, g, sigma) && d == g) {
                    twist()
                } else {
                    Expr::integer(1)
                }
            }
        }
    }
}

fn agrees_with(ring: &FusionRing, expected: impl Fn(usize, usize, usize) -> bool) -> bool {
    let rank = 0..ring.rank();
    rank.clone().all(|a| {
        rank.clone().all(|b| {
            rank.clone()
                .all(|c| ring.n(a, b, c) == usize::from(expected(a, b, c)))
        })
    })
}

struct GaugeAssociator<'a> {
    ring: &'a FusionRing,
    gauge: Gauge,
    parameter: Symbol,
    symbols: FSymbols,
    determinants: Vec<Expr>,
}

impl<'a> GaugeAssociator<'a> {
    fn solve(self, options: PentagonSolveOptions) -> Result<Vec<FusionCategory>> {
        if matches!(self.gauge, Gauge::Cyclic(1)) {
            return Ok(vec![FusionCategory::new_verified(
                self.ring.clone(),
                self.symbols,
            )?]);
        }
        let system = solve_shape(
            self.equations(options.limits)?,
            &self.symbols,
            &self.parameter,
            options.limits,
        )?;
        system
            .roots
            .into_iter()
            .filter(|root| {
                options.include_nonunitary || self.gauge != Gauge::Fibonacci || !root.negative_real
            })
            .map(|root| {
                lift_root(
                    self.ring,
                    self.gauge,
                    &self.parameter,
                    &self.symbols,
                    &system.coordinates,
                    root,
                )
            })
            .collect()
    }

    fn new(ring: &'a FusionRing, gauge: Gauge) -> Result<Self> {
        let parameter = Symbol::new("z");
        let variable = Expr::from(&parameter);
        let mut symbols = FSymbols::new();
        let mut determinants = Vec::new();
        for [a, b, c, d] in external_blocks(ring.rank()) {
            let (rows, cols) = ring.admissible_f_channels(a, b, c, d);
            let entry = |e, f| gauge.symbol(FSymbolKey { a, b, c, d, e, f }, &variable);
            let determinant = match (rows.as_slice(), cols.as_slice()) {
                ([], []) => continue,
                ([e], [f]) => entry(*e, *f),
                ([e0, e1], [f0, f1]) => {
                    entry(*e0, *f0) * entry(*e1, *f1) - entry(*e0, *f1) * entry(*e1, *f0)
                }
                _ => return Err(unsolvable("unsupported F block size in gauge slice")),
            };
            if determinant.as_rational().is_none_or(Zero::is_zero)
                && !determinants.contains(&determinant)
            {
                determinants.push(determinant);
            }
            for &e in &rows {
                for &f in &cols {
                    symbols.insert(FSymbolKey { a, b, c, d, e, f }, entry(e, f));
                }
            }
        }
        Ok(Self {
            ring,
            gauge,
            parameter,
            symbols,
            determinants,
        })
    }

    fn equations(&self, limits: TopologicalOrderLimits) -> Result<Vec<Polynomial>> {
        let product = |keys: &[FSymbolKey]| -> Expr {
            keys.iter()
                .map(|key| self.symbols.get(key))
                .product::<Option<Expr>>()
                .unwrap_or_else(|| Expr::integer(0))
        };
        let pentagons = pentagon_constraints(self.ring)
            .map(|p| product(&p.left()) - p.right().map(|term| product(&term)).sum::<Expr>());
        let invertibility = self
            .determinants
            .iter()
            .enumerate()
            .map(|(i, determinant)| {
                determinant * Expr::symbol(format!("inverse_{i}")) - Expr::integer(1)
            });
        let mut generators = Vec::new();
        for equation in pentagons.chain(invertibility) {
            let polynomial = Polynomial::from_expr(&equation).map_err(algebra_failure)?;
            if !polynomial.is_zero() && !generators.contains(&polynomial) {
                check_degree(&polynomial, limits)?;
                generators.push(polynomial);
            }
        }
        Ok(generators)
    }
}

struct ShapeSolution {
    coordinates: HashMap<Symbol, Expr>,
    roots: Vec<ParameterRoot>,
}

fn solve_shape(
    generators: Vec<Polynomial>,
    symbols: &FSymbols,
    parameter: &Symbol,
    limits: TopologicalOrderLimits,
) -> Result<ShapeSolution> {
    let variables = generators
        .iter()
        .flat_map(Polynomial::variables)
        .cloned()
        .chain(symbols.values().flat_map(free_symbols))
        .collect::<BTreeSet<_>>();
    let basis = GroebnerBasis::compute_with_limits(generators, GroebnerLimits::default())
        .map_err(groebner_failure)?;
    enforce_bound("groebner_basis", basis.len(), limits.max_groebner_basis)?;
    basis.map_polynomials(|polynomial| check_degree(polynomial, limits))?;
    if basis.is_unit_ideal() {
        return Err(unsolvable(
            "pentagon gauge slice has no nonsingular solution",
        ));
    }
    // All coordinates, including determinant inverses, must be polynomials in z
    // in the quotient. Then every root of its minimal polynomial lifts uniquely.
    let mut coordinates = HashMap::new();
    for variable in variables {
        let poly = Polynomial::from_expr(&Expr::from(&variable)).map_err(algebra_failure)?;
        let remainder = basis.normal_form(&poly).map_err(groebner_failure)?;
        if remainder.variables().iter().any(|var| var != parameter) {
            return Err(unsolvable(
                "pentagon Gröbner basis is not in single-parameter shape",
            ));
        }
        coordinates.insert(variable, remainder.to_expr());
    }
    let eliminant = basis
        .univariate_eliminant(parameter)
        .ok_or_else(|| unsolvable("pentagon gauge slice lacks a finite eliminant"))?;
    let roots = isolate_roots(eliminant, parameter, limits)?;
    Ok(ShapeSolution { coordinates, roots })
}

struct ParameterRoot {
    value: Expr,
    negative_real: bool,
}

fn isolate_roots(
    eliminant: &Polynomial,
    parameter: &Symbol,
    limits: TopologicalOrderLimits,
) -> Result<Vec<ParameterRoot>> {
    let factorization = match factor_univariate_polynomial(eliminant).map_err(algebra_failure)? {
        FactorizationOutcome::Complete(factorization) => factorization,
        FactorizationOutcome::ResourceExhausted(bound) => {
            return Err(TopologicalOrderError::LimitExceeded {
                resource: "pentagon_factorization",
                limit: usize::try_from(bound.limit).unwrap_or(usize::MAX),
            });
        }
        _ => {
            return Err(unsolvable(
                "pentagon eliminant did not admit univariate factorization",
            ));
        }
    };
    let mut roots = Vec::new();
    for factor in factorization.factors() {
        let coefficients = UniPolynomial::from_polynomial(
            factor.polynomial(),
            parameter,
            limits.max_groebner_degree,
        )
        .map_err(algebra_failure)?;
        match coefficients.coefficients() {
            [c, b] => {
                let value = -c / b;
                roots.push(ParameterRoot {
                    negative_real: value.is_negative(),
                    value: Expr::from(value),
                });
            }
            [c, b, a] => {
                let center = -b / (a * BigRational::from_integer(2.into()));
                let square = &center * &center - c / a;
                let real = !square.is_negative();
                let distance = exact_sqrt(Expr::from(square.abs()))?;
                let radical = if real {
                    distance
                } else {
                    imaginary_unit() * distance
                };
                let center_square = &center * &center;
                roots.push(ParameterRoot {
                    negative_real: real && center.is_negative() && square < center_square,
                    value: Expr::from(center.clone()) + &radical,
                });
                roots.push(ParameterRoot {
                    negative_real: real && (center.is_negative() || square > center_square),
                    value: Expr::from(center) - radical,
                });
            }
            _ => {
                return Err(unsolvable(
                    "pentagon eliminant has a factor above degree two",
                ));
            }
        }
    }
    if roots.is_empty() {
        return Err(unsolvable("pentagon eliminant has no isolated roots"));
    }
    Ok(roots)
}

fn lift_root(
    ring: &FusionRing,
    gauge: Gauge,
    parameter: &Symbol,
    template: &FSymbols,
    coordinates: &HashMap<Symbol, Expr>,
    root: ParameterRoot,
) -> Result<FusionCategory> {
    let rebuild = |name: &str, args: Vec<Expr>| Ok(Expr::apply(name, args));
    let substitution = HashMap::from([(parameter.clone(), root.value)]);
    let assignment = coordinates
        .iter()
        .map(|(key, polynomial)| {
            Ok((
                key.clone(),
                substitute_symbols(polynomial, &substitution, rebuild).map_err(algebra_failure)?,
            ))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    let mut symbols = template
        .iter()
        .map(|(&key, polynomial)| {
            Ok((
                key,
                substitute_symbols(polynomial, &assignment, rebuild).map_err(algebra_failure)?,
            ))
        })
        .collect::<Result<FSymbols>>()?;
    if gauge == Gauge::Fibonacci {
        let top = FSymbolKey {
            a: 1,
            b: 1,
            c: 1,
            d: 1,
            e: 0,
            f: 1,
        };
        let bottom = FSymbolKey { e: 1, f: 0, ..top };
        // Rescale the two off-diagonal entries reciprocally to get the symmetric gauge.
        let lower = &symbols[&bottom];
        let entry = if root.negative_real {
            imaginary_unit() * exact_sqrt(-lower)?
        } else {
            exact_sqrt(lower.clone())?
        };
        symbols.insert(top, entry.clone());
        symbols.insert(bottom, entry);
    }
    FusionCategory::new_verified(ring.clone(), symbols)
}

fn exact_sqrt(argument: Expr) -> Result<Expr> {
    Expr::pow_rational(argument, BigRational::new(1.into(), 2.into())).map_err(algebra_failure)
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn check_degree(polynomial: &Polynomial, limits: TopologicalOrderLimits) -> Result<()> {
    let degree = polynomial
        .terms()
        .map(|(powers, _)| powers.iter().map(|&power| power as usize).sum::<usize>())
        .max()
        .unwrap_or(0);
    enforce_bound("groebner_degree", degree, limits.max_groebner_degree)
}

fn enforce_bound(resource: &'static str, used: usize, limit: usize) -> Result<()> {
    if used > limit {
        Err(TopologicalOrderError::LimitExceeded { resource, limit })
    } else {
        Ok(())
    }
}

fn groebner_failure(error: GroebnerBasisError) -> TopologicalOrderError {
    match error {
        GroebnerBasisError::ResourceLimit { limit, .. } => TopologicalOrderError::LimitExceeded {
            resource: "groebner_work",
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
        },
        other => algebra_failure(other),
    }
}

fn unsolvable(detail: &str) -> TopologicalOrderError {
    TopologicalOrderError::SolverUnsolvable {
        detail: detail.into(),
    }
}

fn algebra_failure(error: impl std::fmt::Display) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topological_order::fusion::expr_is_zero;

    #[test]
    fn cyclic_gauge_lifts_every_twist_exactly() {
        for n in 1..=3 {
            let ring = cyclic(n);
            let solved = solve_pentagon(&ring, TopologicalOrderLimits::default()).unwrap();
            assert_eq!(solved.len(), n);
            let mut twists: Vec<Expr> = Vec::new();
            for category in solved {
                assert_eq!(category.ring(), &ring);
                assert!(category.verify_unitarity().unwrap().is_valid());
                let g = 1 % n;
                let twist: Expr = (0..n)
                    .map(|x| {
                        let intermediate = (g + x) % n;
                        category.f_symbol(
                            g,
                            x,
                            g,
                            (g + intermediate) % n,
                            intermediate,
                            intermediate,
                        )
                    })
                    .product();
                assert!(expr_is_zero(
                    &(twist.pow_i64(n as i64).unwrap() - Expr::integer(1))
                ));
                assert!(twists.iter().all(|other| !expr_is_zero(&(&twist - other))));
                twists.push(twist);
            }
        }
    }

    #[test]
    fn fibonacci_gauge_returns_unitary_and_galois_branches() {
        let ring = FusionRing::from_tensor(
            vec!["vacuum".into(), "x".into()],
            vec![0, 1],
            vec![vec![vec![1, 0], vec![0, 1]], vec![vec![0, 1], vec![1, 1]]],
        )
        .unwrap();
        let solved = solve_pentagon(&ring, TopologicalOrderLimits::default()).unwrap();
        assert_eq!(solved.len(), 2);
        assert!(solved[0].verify_unitarity().unwrap().is_valid());
        assert!(!solved[1].verify_unitarity().unwrap().is_valid());
        let unitary = solve_pentagon_with_options(
            &ring,
            PentagonSolveOptions::default().with_include_nonunitary(false),
        )
        .unwrap();
        assert_eq!(unitary, solved[..1]);
    }

    #[test]
    fn ising_gauge_resolves_both_signed_branches_after_permuting_objects() {
        let ring = FusionRing::from_tensor(
            vec!["vacuum".into(), "noninvertible".into(), "invertible".into()],
            vec![0, 1, 2],
            vec![
                vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
                vec![vec![0, 1, 0], vec![1, 0, 1], vec![0, 1, 0]],
                vec![vec![0, 0, 1], vec![0, 1, 0], vec![1, 0, 0]],
            ],
        )
        .unwrap();
        let solved = solve_pentagon(&ring, TopologicalOrderLimits::default()).unwrap();
        assert_eq!(solved.len(), 2);
        let mut diagonal = Vec::new();
        for category in &solved {
            assert_eq!(category.ring(), &ring);
            assert!(category.verify_unitarity().unwrap().is_valid());
            diagonal.push(category.f_symbol(1, 1, 1, 1, 0, 0));
        }
        assert!(expr_is_zero(&(&diagonal[0] + &diagonal[1])));
        assert!(!expr_is_zero(&(&diagonal[0] - &diagonal[1])));
    }

    #[test]
    fn reports_unsupported_and_resource_bounds() {
        let limits = TopologicalOrderLimits::default();
        assert!(matches!(solve_pentagon(&cyclic(4), limits),
            Err(TopologicalOrderError::SolverUnsolvable { detail }) if detail.contains("unsupported gauge slice")));
        let ring = cyclic(2);
        for (resource, bound) in [
            ("rank", limits.with_max_rank(1)),
            ("groebner_degree", limits.with_max_groebner_degree(1)),
            ("groebner_basis", limits.with_max_groebner_basis(1)),
        ] {
            assert!(matches!(solve_pentagon(&ring, bound),
                Err(TopologicalOrderError::LimitExceeded { resource: actual, limit: 1 }) if actual == resource));
        }
    }

    fn cyclic(n: usize) -> FusionRing {
        let labels = (0..n).map(|a| format!("object {a}")).collect();
        let duals = (0..n).map(|a| (n - a) % n).collect();
        let tensor = (0..n)
            .map(|a| {
                (0..n)
                    .map(|b| (0..n).map(|c| usize::from((a + b) % n == c)).collect())
                    .collect()
            })
            .collect();
        FusionRing::from_tensor(labels, duals, tensor).unwrap()
    }
}
