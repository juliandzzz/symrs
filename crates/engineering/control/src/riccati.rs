//! Exact continuous-time Lyapunov and stabilizing Riccati constructions.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::{AlgebraicExtension, FactorizationOutcome, factor_univariate_polynomial};
use symrs::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
    qe::eliminate_quantifiers,
};
use symrs::{
    AlgebraicRewrite, DomainCondition, Expr, Polynomial, RationalFunction, RealAlgebraic, Symbol,
    SymbolicExprMatrix, UniPolynomial, real_roots, simplify_full, substitute,
};

use super::ControlError;
use super::exact::{
    bounded_field, characteristic, check_order, closed_loop, conjunction, covers_nonempty_domain,
    domain_formula, field, field_relation, fresh_symbol, matrix_symbols, matrix_with_domain,
    polynomial_coefficients, scaled_matrix,
};
use super::routh::hurwitz_conditions;

/// An exact CARE matrix and feedback under the convention `u = −Kx`.
#[derive(Clone, Debug)]
pub struct LqrSolution {
    p: SymbolicExprMatrix,
    gain: SymbolicExprMatrix,
}

impl LqrSolution {
    /// The symmetric solution matrix of the algebraic Riccati equation.
    pub fn riccati_matrix(&self) -> &SymbolicExprMatrix {
        &self.p
    }

    /// Optimal feedback among stabilizing trajectories, on the certified
    /// stability region. The usual detectability hypothesis extends this
    /// optimality to the unrestricted infinite-horizon LQR cost.
    pub fn feedback_gain(&self) -> &SymbolicExprMatrix {
        &self.gain
    }
}

/// A conditional closed-form CARE solution of order one or two.
#[derive(Clone, Debug)]
pub struct LqrFamily {
    lifted: LqrSolution,
    root: StableFactor,
    certified: RealFormula,
}

impl LqrFamily {
    /// Returns the exact radical formulas. They solve CARE and implement LQR
    /// only on the real region returned by [`Self::stability_region`].
    pub fn candidate(&self) -> Result<LqrSolution, ControlError> {
        let (p, gain) = self
            .root
            .substitute_radical(&self.lifted.p, &self.lifted.gain)?;
        Ok(LqrSolution { p, gain })
    }

    /// Eliminates the positive algebraic root selecting the stable factor.
    /// The resulting real formula depends only on the problem parameters.
    pub fn stability_region(&self, limits: CadLimits) -> Result<RealFormula, ControlError> {
        self.root.eliminate_from(&self.certified, limits)
    }
}

/// Solves `AᵀP + PA + Q = 0` exactly over rational functions. A nonsingular
/// Kronecker-sum operator is required; the result carries its domain guard.
pub fn solve_lyapunov(
    a: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, ControlError> {
    let n = validate_lyapunov_shape(a, q)?;
    let operator = lyapunov_operator(a, n)?;
    let rhs = matrix_with_domain(
        n * n,
        1,
        q.iter_stored()
            .map(|(i, j, value)| (i * n + j, 0, Expr::mul([Expr::integer(-1), value.clone()]))),
        q.domain_conditions().iter().cloned(),
    )?;
    let solution = operator.solve(&rhs)?;
    matrix_with_domain(
        n,
        n,
        solution
            .iter_stored()
            .map(|(row, _, value)| (row / n, row % n, value.clone())),
        solution.domain_conditions().iter().cloned(),
    )
}

/// Constructs the stabilizing solution in exact radicals for rational
/// one- or two-state input matrices. Checks weight definiteness, the CARE
/// residual, and strict Hurwitz stability at the isolated algebraic root.
pub fn solve_lqr(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    r: &SymbolicExprMatrix,
) -> Result<LqrSolution, ControlError> {
    if [a, b, q, r]
        .into_iter()
        .any(|matrix| !matrix_symbols(matrix).is_empty())
    {
        return solve_parameterized_lqr(a, b, q, r);
    }
    let family = lqr_family(a, b, q, r)?;
    let branch = family
        .root
        .certify(&family.certified)?
        .ok_or(ControlError::NoStabilizingLqr)?;
    Ok(LqrSolution {
        p: branch.materialize(&family.lifted.p)?,
        gain: branch.materialize(&family.lifted.gain)?,
    })
}

/// Returns the closed-form candidate when its stabilizing region covers the
/// declared coefficient domain. A merely conditional family is rejected;
/// callers must inspect [`LqrFamily::stability_region`] explicitly.
fn solve_parameterized_lqr(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    r: &SymbolicExprMatrix,
) -> Result<LqrSolution, ControlError> {
    let family = lqr_family(a, b, q, r)?;
    let limits = CadLimits::default();
    let region = family.stability_region(limits)?;
    let conditions = [a, b, q, r]
        .into_iter()
        .flat_map(SymbolicExprMatrix::domain_conditions)
        .cloned()
        .collect::<Vec<_>>();
    let domain = domain_formula(&conditions)?;
    if covers_nonempty_domain(&domain, &region, limits)? {
        let candidate = family.candidate()?;
        Ok(LqrSolution {
            p: simplify_entries(candidate.riccati_matrix(), &conditions)?,
            gain: simplify_entries(candidate.feedback_gain(), &conditions)?,
        })
    } else {
        Err(ControlError::ParameterizedCare)
    }
}

fn simplify_entries(
    matrix: &SymbolicExprMatrix,
    extra_conditions: &[DomainCondition],
) -> Result<SymbolicExprMatrix, ControlError> {
    matrix_with_domain(
        matrix.rows(),
        matrix.columns(),
        matrix
            .iter_stored()
            .map(|(i, j, value)| (i, j, simplify_full(value, None))),
        matrix
            .domain_conditions()
            .iter()
            .chain(extra_conditions)
            .cloned(),
    )
}

/// Constructs a parametric closed-form stabilizing CARE candidate for one or
/// two states. A Hamiltonian spectral projector gives its invariant graph;
/// its associated real formula checks that the graph solves the actual CARE.
pub fn lqr_family(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    r: &SymbolicExprMatrix,
) -> Result<LqrFamily, ControlError> {
    let n = validate_care_shapes(a, b, q, r)?;
    if n > 2 {
        return Err(ControlError::ClosedFormOrder);
    }
    let feedback = r.inverse()?.mul(&b.transpose()?)?;
    let g = b.mul(&feedback)?;
    let h = hamiltonian(a, q, &g)?;
    let symbols = [a, b, q, r].into_iter().flat_map(matrix_symbols).collect();
    let variable = fresh_symbol("__care_u_", &symbols);
    let root = StableFactor::from_coefficients(&characteristic_coefficients(&h)?, variable)?;
    let p = root.invariant_graph(&h)?;
    let gain = feedback.mul(&p)?;
    let certified = verify_lqr_candidate(a, b, q, r, &p)?;
    Ok(LqrFamily {
        lifted: LqrSolution { p, gain },
        root,
        certified,
    })
}

/// Returns exactly the domain where a supplied rational-function matrix `P`
/// is a stabilizing CARE solution: zero residual, symmetric `P`, `Q ⪰ 0`,
/// `R ≻ 0`, and Hurwitz `A − BR⁻¹BᵀP`. Under these conditions `P ⪰ 0`
/// follows from the closed-loop Lyapunov equation. Supports orders above two.
pub fn verify_lqr_candidate(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    r: &SymbolicExprMatrix,
    p: &SymbolicExprMatrix,
) -> Result<RealFormula, ControlError> {
    let n = validate_care_shapes(a, b, q, r)?;
    if p.shape() != (n, n) {
        return Err(ControlError::Shape("P"));
    }
    let mut tests = vec![
        weight_region(q, RelationOp::Ge)?,
        weight_region(r, RelationOp::Gt)?,
        symmetric_region(p)?,
    ];
    if tests.contains(&RealFormula::False) {
        return Ok(RealFormula::False);
    }
    let g = b.mul(&r.inverse()?.mul(&b.transpose()?)?)?;
    tests.push(riccati_region(a, q, &g, p)?);
    Ok(conjunction(tests))
}

pub(super) fn riccati_region(
    a: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    g: &SymbolicExprMatrix,
    p: &SymbolicExprMatrix,
) -> Result<RealFormula, ControlError> {
    let closed = closed_loop(a, g, p)?;
    let residual = a.transpose()?.mul(p)?.add(&p.mul(&closed)?)?.add(q)?;
    let mut tests = vec![
        domain_formula(residual.domain_conditions())?,
        hurwitz_region(&closed)?,
    ];
    for (_, _, entry) in residual.iter_stored() {
        tests.push(field_relation(&field(entry)?, RelationOp::Eq)?);
    }
    Ok(conjunction(tests))
}

fn hurwitz_region(matrix: &SymbolicExprMatrix) -> Result<RealFormula, ControlError> {
    let tests = hurwitz_conditions(&characteristic_coefficients(matrix)?)?
        .iter()
        .map(|value| field_relation(value, RelationOp::Gt))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(conjunction(tests))
}

fn validate_lyapunov_shape(
    a: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
) -> Result<usize, ControlError> {
    let n = a.rows();
    if n == 0 || a.columns() != n {
        return Err(ControlError::Shape("A"));
    }
    if q.shape() != (n, n) {
        return Err(ControlError::Shape("Q"));
    }
    check_order(n)?;
    Ok(n)
}

fn validate_care_shapes(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    r: &SymbolicExprMatrix,
) -> Result<usize, ControlError> {
    let n = validate_lyapunov_shape(a, q)?;
    let m = b.columns();
    if m == 0 || b.rows() != n {
        return Err(ControlError::Shape("B"));
    }
    if r.shape() != (m, m) {
        return Err(ControlError::Shape("R"));
    }
    check_order(m)?;
    Ok(n)
}

fn lyapunov_operator(a: &SymbolicExprMatrix, n: usize) -> Result<SymbolicExprMatrix, ControlError> {
    let one_term = a
        .iter_stored()
        .flat_map(|(r, c, value)| (0..n).map(move |j| (c * n + j, r * n + j, value.clone())));
    let other_term = a
        .iter_stored()
        .flat_map(|(r, c, value)| (0..n).map(move |i| (i * n + c, i * n + r, value.clone())));
    matrix_with_domain(
        n * n,
        n * n,
        one_term.chain(other_term),
        a.domain_conditions().iter().cloned(),
    )
}

pub(super) fn hamiltonian(
    a: &SymbolicExprMatrix,
    q: &SymbolicExprMatrix,
    g: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, ControlError> {
    let n = a.rows();
    let blocks = [
        (a, 0, 0, false),
        (g, 0, n, false),
        (q, n, 0, false),
        (a, n, n, true),
    ];
    let entries = blocks
        .into_iter()
        .flat_map(|(block, row, column, transpose)| {
            block.iter_stored().map(move |(i, j, value)| {
                let (i, j) = if transpose { (j, i) } else { (i, j) };
                let entry = if row == 0 && column == 0 {
                    value.clone()
                } else {
                    Expr::mul([Expr::integer(-1), value.clone()])
                };
                (row + i, column + j, entry)
            })
        });
    matrix_with_domain(
        2 * n,
        2 * n,
        entries,
        [a, q, g]
            .into_iter()
            .flat_map(SymbolicExprMatrix::domain_conditions)
            .cloned(),
    )
}

#[derive(Clone, Debug)]
pub(super) struct StableFactor {
    variable: Symbol,
    equation: Polynomial,
    condition: RealFormula,
    constant: Expr,
    quadratic: Option<Expr>,
}

impl StableFactor {
    pub(super) fn from_coefficients(
        coefficients: &[RationalFunction],
        variable: Symbol,
    ) -> Result<Self, ControlError> {
        let constant = coefficients
            .last()
            .expect("characteristic has coefficients");
        let u = RationalFunction::variable(variable.clone());
        let u_squared = u.mul(&u)?;
        let positive_u = field_relation(&u, RelationOp::Gt)?;
        let (eq, quadratic, branch) = if coefficients.len() == 3 {
            (u_squared.add(constant)?, None, positive_u)
        } else {
            let h2 = &coefficients[2];
            let twice_v = bounded_field(u_squared.add(h2)?)?;
            let four = RationalFunction::from_rational(BigRational::from_integer(4.into()));
            let eq = bounded_field(twice_v.mul(&twice_v)?.sub(&four.mul(constant)?)?)?;
            let branch = conjunction([positive_u, field_relation(&twice_v, RelationOp::Gt)?]);
            (eq, Some(h2.to_expr()?), branch)
        };
        let condition = conjunction([branch, field_relation(&eq, RelationOp::Eq)?]);
        Ok(Self {
            variable,
            equation: eq.numerator().clone(),
            condition,
            constant: constant.to_expr()?,
            quadratic,
        })
    }

    pub(super) fn invariant_graph(
        &self,
        h: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        graph_of_projector(&self.projector_numerator(h)?, h.rows() / 2)
    }

    fn projector_numerator(
        &self,
        h: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        let u = Expr::symbol(self.variable.name());
        let identity = SymbolicExprMatrix::identity(h.rows())?;
        let ui = scaled_matrix(&identity, &u)?;
        let Some(h2) = &self.quadratic else {
            return Ok(ui.add(&scaled_matrix(h, &Expr::integer(-1))?)?);
        };
        // For f(s)=s²+us+v and g(s)=s²−us+v, g(s)(s+u)=2uv mod f and 0 mod g.
        let v = Expr::mul([
            Expr::rational(1, 2)?,
            Expr::add([Expr::pow(u.clone(), 2)?, h2.clone()]),
        ]);
        let g = h
            .mul(h)?
            .add(&scaled_matrix(h, &Expr::mul([Expr::integer(-1), u]))?)?
            .add(&scaled_matrix(&identity, &v)?)?;
        Ok(g.mul(&h.add(&ui)?)?)
    }

    pub(super) fn substitute_radical(
        &self,
        p: &SymbolicExprMatrix,
        gain: &SymbolicExprMatrix,
    ) -> Result<(SymbolicExprMatrix, SymbolicExprMatrix), ControlError> {
        let radical = self.radical()?;
        // With no control channel the feedback is an empty linear map on the
        // family domain, and has no entries to specialize.
        let gain = if gain.rows() == 0 {
            SymbolicExprMatrix::zeros(0, gain.columns())?
        } else {
            specialize_matrix(gain, &self.variable, &radical)?
        };
        Ok((specialize_matrix(p, &self.variable, &radical)?, gain))
    }

    pub(super) fn eliminate_from(
        &self,
        certificate: &RealFormula,
        limits: CadLimits,
    ) -> Result<RealFormula, ControlError> {
        let condition = conjunction([self.condition.clone(), certificate.clone()]);
        let formula = RealFormula::Exists(self.variable.clone(), Box::new(condition));
        Ok(eliminate_quantifiers(&formula, limits)?)
    }

    pub(super) fn certify(
        &self,
        certificate: &RealFormula,
    ) -> Result<Option<CertifiedFactor<'_>>, ControlError> {
        let limits = CadLimits::default();
        for root in real_roots(&self.equation)? {
            let sample = [(self.variable.clone(), root)];
            if self.condition.evaluate(&sample, limits)? && certificate.evaluate(&sample, limits)? {
                let extension = self.root_extension(&sample, limits)?;
                return Ok(Some(CertifiedFactor {
                    factor: self,
                    extension,
                    radical: self.radical()?,
                }));
            }
        }
        Ok(None)
    }

    fn root_extension(
        &self,
        sample: &[(Symbol, RealAlgebraic)],
        limits: CadLimits,
    ) -> Result<AlgebraicExtension, ControlError> {
        let factorization = match factor_univariate_polynomial(&self.equation)? {
            FactorizationOutcome::Complete(factorization) => factorization,
            FactorizationOutcome::ResourceExhausted(limit) => {
                return Err(ControlError::RiccatiFactorizationLimit(limit));
            }
            _ => unreachable!("certified root equation is nonzero and univariate"),
        };
        for factor in factorization.factors() {
            let polynomial = factor.polynomial();
            if RealFormula::atom(polynomial.clone(), RelationOp::Eq).evaluate(sample, limits)? {
                let modulus = UniPolynomial::from_polynomial(polynomial, &self.variable, 4)
                    .expect("a factor of the univariate spectral equation has degree at most four");
                return Ok(AlgebraicExtension::new(
                    (0..=modulus.degree().expect("nonconstant irreducible factor"))
                        .map(|degree| modulus.coefficient(degree)),
                    Expr::symbol(self.variable.name()),
                )?);
            }
        }
        unreachable!("a root of the equation belongs to a certified factor")
    }

    fn radical(&self) -> Result<Expr, ControlError> {
        let half = BigRational::new(1.into(), 2.into());
        let radicand = if let Some(h2) = &self.quadratic {
            let v = Expr::pow_rational(self.constant.clone(), half.clone())?;
            Expr::add([
                Expr::mul([Expr::integer(2), v]),
                Expr::mul([Expr::integer(-1), h2.clone()]),
            ])
        } else {
            Expr::mul([Expr::integer(-1), self.constant.clone()])
        };
        Ok(Expr::pow_rational(radicand, half)?)
    }
}

pub(super) struct CertifiedFactor<'a> {
    factor: &'a StableFactor,
    extension: AlgebraicExtension,
    radical: Expr,
}

impl CertifiedFactor<'_> {
    #[allow(clippy::mutable_key_type)] // Expr is immutable apart from its derived hash cache.
    pub(super) fn materialize(
        &self,
        matrix: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        let replacement = HashMap::from([(
            Expr::symbol(self.factor.variable.name()),
            self.radical.clone(),
        )]);
        let entries = matrix
            .iter_stored()
            .map(|(i, j, expression)| {
                let reduced = self.extension.from_expr(expression)?.to_expr();
                let value = substitute(&reduced, &replacement)?;
                // The selected root and matrix domain are certified before materializing.
                let value = AlgebraicRewrite.simplify(&value, &[], 0)?.expression;
                Ok((i, j, value))
            })
            .collect::<Result<Vec<_>, ControlError>>()?;
        Ok(SymbolicExprMatrix::from_triplets(
            matrix.rows(),
            matrix.columns(),
            entries,
        )?)
    }
}

fn graph_of_projector(
    projector: &SymbolicExprMatrix,
    n: usize,
) -> Result<SymbolicExprMatrix, ControlError> {
    let block = |start| {
        matrix_with_domain(
            n,
            2 * n,
            projector
                .iter_stored()
                .filter(|(i, _, _)| (start..start + n).contains(i))
                .map(|(i, j, value)| (i - start, j, value.clone())),
            projector.domain_conditions().iter().cloned(),
        )
    };
    let top = block(0)?;
    let bottom = block(n)?;
    let top_t = top.transpose()?;
    // The full-row-rank top block has a right inverse Tᵀ(TTᵀ)⁻¹.
    let gram = top.mul(&top_t)?;
    Ok(gram.solve(&bottom.mul(&top_t)?.transpose()?)?.transpose()?)
}

pub(super) fn weight_region(
    matrix: &SymbolicExprMatrix,
    sign: RelationOp,
) -> Result<RealFormula, ControlError> {
    let mut tests = vec![
        symmetric_region(matrix)?,
        domain_formula(matrix.domain_conditions())?,
    ];
    // For a real symmetric weight, coefficients of det(sI+W) characterize
    // nonnegative eigenvalues; strict positivity also excludes a zero eigenvalue.
    for value in characteristic_coefficients(&scaled_matrix(matrix, &Expr::integer(-1))?)?
        .iter()
        .skip(1)
    {
        tests.push(field_relation(value, sign)?);
    }
    Ok(conjunction(tests))
}

fn symmetric_region(matrix: &SymbolicExprMatrix) -> Result<RealFormula, ControlError> {
    let mut tests = Vec::new();
    for i in 0..matrix.rows() {
        for j in 0..i {
            let diff =
                bounded_field(field(&matrix.entry(i, j)?)?.sub(&field(&matrix.entry(j, i)?)?)?)?;
            tests.push(field_relation(&diff, RelationOp::Eq)?);
        }
    }
    Ok(conjunction(tests))
}

pub(super) fn characteristic_coefficients(
    matrix: &SymbolicExprMatrix,
) -> Result<Vec<RationalFunction>, ControlError> {
    let name = fresh_symbol("__control_s_", &matrix_symbols(matrix));
    let value = field(&characteristic(matrix, &name)?)?;
    let denominator = RationalFunction::from_polynomial(value.denominator().clone());
    polynomial_coefficients(value.numerator(), &name, matrix.rows())?
        .iter()
        .map(|coefficient| bounded_field(field(coefficient)?.div(&denominator)?))
        .collect()
}

#[allow(clippy::mutable_key_type)] // Expr is immutable apart from its derived hash cache.
fn specialize_matrix(
    matrix: &SymbolicExprMatrix,
    from: &Symbol,
    to: &Expr,
) -> Result<SymbolicExprMatrix, ControlError> {
    let replacement = HashMap::from([(Expr::symbol(from.name()), to.clone())]);
    let entries = matrix
        .iter_stored()
        .map(|(i, j, value)| Ok((i, j, substitute(value, &replacement)?)))
        .collect::<Result<Vec<_>, ControlError>>()?;
    let source_guard = Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned());
    let guard = substitute(&source_guard, &replacement)?;
    matrix_with_domain(
        matrix.rows(),
        matrix.columns(),
        entries,
        guard.domain_conditions().iter().cloned(),
    )
}
