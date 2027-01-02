//! Exact polynomial-ideal operations and a bounded univariate syzygy module.
//!
//! Ideals use the reduced graded reverse lexicographic basis. The explicit
//! ring is over Q and ordered by Symbol name, just like Polynomial and the
//! Groebner layer. Intersection is implemented by one-variable elimination;
//! two-entry syzygies use the univariate PID case and are certified against
//! the existing sparse rational-function nullspace implementation.

use thiserror::Error;

use crate::rational_function::exact_quotient;
use crate::{Expr, Polynomial, PolynomialError, RationalFunction, RationalFunctionError, Symbol};
use crate::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, GroebnerResource, MonomialOrder,
    SparseMatrixError, SparseMatrixLimits, SparseRationalFunctionMatrix,
};

/// Work limits for ideal operations and the univariate syzygy slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModuleIdealLimits {
    /// Limits for every Groebner computation and normal-form reduction.
    pub groebner: GroebnerLimits,
    /// Limits for sparse rational-function nullspace certification.
    pub sparse_matrix: SparseMatrixLimits,
    /// Maximum degree accepted in either univariate syzygy input.
    pub max_univariate_syzygy_degree: usize,
}

impl Default for ModuleIdealLimits {
    fn default() -> Self {
        Self {
            groebner: GroebnerLimits::default(),
            sparse_matrix: SparseMatrixLimits::default(),
            max_univariate_syzygy_degree: usize::MAX,
        }
    }
}

impl ModuleIdealLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            groebner: GroebnerLimits::unbounded(),
            sparse_matrix: SparseMatrixLimits::unbounded(),
            max_univariate_syzygy_degree: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_groebner(mut self, value: GroebnerLimits) -> Self {
        self.groebner = value;
        self
    }

    #[must_use]
    pub const fn with_sparse_matrix(mut self, value: SparseMatrixLimits) -> Self {
        self.sparse_matrix = value;
        self
    }

    #[must_use]
    pub const fn with_max_univariate_syzygy_degree(mut self, value: usize) -> Self {
        self.max_univariate_syzygy_degree = value;
        self
    }
}

/// An additional resource bound specific to the module-operation slice.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ModuleIdealResource {
    /// A univariate syzygy input exceeded its selected-variable degree bound.
    #[error("univariate syzygy degree")]
    SyzygyDegree,
}

/// Errors from exact polynomial ideal and bounded module operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ModuleIdealError {
    /// The active cancellation token or deadline stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The explicit variable list contains a duplicate symbol.
    #[error("duplicate polynomial-ring variable {0}")]
    DuplicateRingVariable(String),
    /// An input polynomial uses a symbol outside the declared ring.
    #[error("polynomial uses undeclared ring variable {0}")]
    UndeclaredVariable(String),
    /// The two ideals use different explicitly declared polynomial rings.
    #[error("ideal operation requires identical declared variable lists")]
    RingMismatch,
    /// The elimination auxiliary symbol must sort before every user symbol.
    #[error("intersection does not support empty or NUL-prefixed symbol names")]
    AuxiliarySymbolOrder,
    /// A syzygy request is outside the Q[x] two-entry class.
    #[error("two-entry syzygies are supported only for polynomials in the selected variable")]
    NotUnivariate,
    /// An explicit module-slice degree limit was reached.
    #[error("module operation exceeded {resource} limit {limit}")]
    ResourceLimit {
        /// The exhausted resource.
        resource: ModuleIdealResource,
        /// The configured bound.
        limit: usize,
    },
    /// Sparse polynomial arithmetic failed.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The existing exact Groebner computation or reduction failed.
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    /// Sparse rational-function matrix certification failed.
    #[error(transparent)]
    SparseMatrix(#[from] SparseMatrixError),
    /// Existing exact polynomial quotient or rational-function arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// An internal exact ideal or syzygy invariant was violated.
    #[error("module/ideal invariant failed: {0}")]
    Invariant(&'static str),
}

/// An ideal of a fixed polynomial ring over Q, represented by its certified
/// reduced graded reverse lexicographic basis. Other orders are computed on demand.
#[derive(Clone, Debug)]
pub struct PolynomialIdeal {
    graded: GradedIdeal,
}

impl PolynomialIdeal {
    /// Construct a reduced lexicographic ideal over the rational function field
    /// in `parameters`. The ambient polynomial variables retain canonical order.
    pub fn over_parameters(
        generators: &[Expr],
        variables: &[Symbol],
        parameters: &[Symbol],
        limits: GroebnerLimits,
    ) -> Result<crate::groebner::ParametricIdeal, ModuleIdealError> {
        let mut variables = variables.to_vec();
        variables.sort_unstable();
        Ok(crate::groebner::ParametricIdeal::compute(
            generators,
            Some(&variables),
            parameters,
            MonomialOrder::Lex,
            limits,
        )?)
    }

    /// Constructs the ideal generated by the input polynomials in an explicit ring.
    ///
    /// The declared variable list is sorted canonically. Every generator must
    /// use only declared variables. The zero ideal can retain a nonempty ring
    /// by passing no generators and an explicit variable list.
    pub fn new(
        generators: impl IntoIterator<Item = Polynomial>,
        variables: impl IntoIterator<Item = Symbol>,
    ) -> Result<Self, ModuleIdealError> {
        Self::new_with_limits(generators, variables, ModuleIdealLimits::default())
    }

    /// Constructs an ideal subject to exact Groebner, sparse-matrix, and
    /// univariate syzygy limits.
    pub fn new_with_limits(
        generators: impl IntoIterator<Item = Polynomial>,
        variables: impl IntoIterator<Item = Symbol>,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        GradedIdeal::new_with_limits(generators, variables, limits).map(Self::from_graded)
    }

    /// Work bounds used when the ideal was constructed.
    pub fn groebner_limits(&self) -> GroebnerLimits {
        self.graded.limits.groebner
    }

    /// Returns the explicitly declared variables, in canonical lexicographic order.
    pub fn variables(&self) -> &[Symbol] {
        self.graded.variables()
    }

    /// Returns the certified reduced Grevlex basis that represents this ideal.
    pub fn basis(&self) -> &GroebnerBasis {
        &self.graded.basis
    }

    /// Computes the reduced Gröbner basis in the requested monomial order.
    pub fn groebner_basis(&self, order: MonomialOrder) -> Result<GroebnerBasis, ModuleIdealError> {
        self.groebner_basis_with_limits(order, self.graded.limits.groebner)
    }

    /// Computes a reduced Gröbner basis with explicit work limits, including
    /// a bound on the number of ambient ring variables.
    pub fn groebner_basis_with_limits(
        &self,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<GroebnerBasis, ModuleIdealError> {
        self.graded.ordered_basis(order, limits)
    }

    /// Returns whether this is the zero ideal.
    pub fn is_zero(&self) -> bool {
        self.graded.is_zero()
    }

    /// Returns whether this is the whole declared polynomial ring.
    pub fn is_unit_ideal(&self) -> bool {
        self.graded.is_unit_ideal()
    }

    /// Checks that two ideals are declared over exactly the same polynomial ring.
    pub fn require_same_ring(&self, other: &Self) -> Result<(), ModuleIdealError> {
        self.graded.require_same_ring(other.graded())
    }

    /// A snapshot of the reduced Grevlex basis, in canonical order.
    pub fn generators(&self) -> Vec<Polynomial> {
        self.graded.generators()
    }

    /// Computes the unique Grevlex remainder; this is zero exactly for members of the ideal.
    pub fn normal_form(&self, polynomial: &Polynomial) -> Result<Polynomial, ModuleIdealError> {
        self.graded.normal_form(polynomial)
    }

    /// Tests ideal membership by exact Groebner normal-form reduction.
    pub fn contains(&self, polynomial: &Polynomial) -> Result<bool, ModuleIdealError> {
        self.graded.contains(polynomial)
    }

    /// Tests equality of ideals in the same declared ring.
    ///
    /// For equal rings, equality is exact basis equality: reduced Groebner
    /// bases are unique for the fixed order. A ring mismatch is rejected rather
    /// than silently identifying ideals in different ambient rings.
    pub fn equals(&self, other: &Self) -> Result<bool, ModuleIdealError> {
        self.graded.equals(other.graded())
    }

    /// Computes the sum of two ideals in the same declared ring.
    pub fn sum(&self, other: &Self) -> Result<Self, ModuleIdealError> {
        self.sum_with_limits(other, self.graded.limits)
    }

    /// Computes an ideal sum with caller-selected work bounds.
    pub fn sum_with_limits(
        &self,
        other: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        self.graded
            .sum_with_limits(other.graded(), limits)
            .map(Self::from_graded)
    }

    /// Computes the intersection of two ideals in the same declared ring.
    ///
    /// A fresh lexicographically first auxiliary variable forms
    /// t*I + (1-t)*J; the auxiliary-free elements of its Groebner basis
    /// generate the intersection. After same-ring validation and the zero/unit
    /// shortcuts, the elimination path rejects empty and NUL-prefixed user
    /// symbol names because they can precede the reserved elimination variable
    /// in the fixed symbol ordering; the zero and unit shortcuts return their
    /// standard intersections without that name check.
    pub fn intersection(&self, other: &Self) -> Result<Self, ModuleIdealError> {
        self.intersection_with_limits(other, self.graded.limits)
    }

    /// Computes an ideal intersection with caller-selected work bounds.
    pub fn intersection_with_limits(
        &self,
        other: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        self.graded
            .intersection_with_limits(other.graded(), limits)
            .map(Self::from_graded)
    }

    pub(super) fn graded(&self) -> &GradedIdeal {
        &self.graded
    }

    pub(super) fn from_graded(graded: GradedIdeal) -> Self {
        Self { graded }
    }
}

/// Certified reduced Grevlex presentation in an explicit ambient ring.
#[derive(Clone, Debug)]
pub(super) struct GradedIdeal {
    variables: Vec<Symbol>,
    // The original presentation can be much sparser than a reduced basis.
    inputs: std::sync::Arc<[Polynomial]>,
    basis: GroebnerBasis,
    limits: ModuleIdealLimits,
}

impl GradedIdeal {
    pub(super) fn new_with_limits(
        generators: impl IntoIterator<Item = Polynomial>,
        variables: impl IntoIterator<Item = Symbol>,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        symrs_core::check_cancelled()?;
        let mut ring = Vec::new();
        for variable in variables {
            symrs_core::check_cancelled()?;
            check_groebner_variable_limit(ring.len() + 1, limits.groebner)?;
            ring.push(variable);
        }
        let mut variables = ring;
        variables.sort_unstable();
        if let Some(duplicate) = variables.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(ModuleIdealError::DuplicateRingVariable(
                duplicate[0].name().to_owned(),
            ));
        }

        let mut inputs = Vec::new();
        for polynomial in generators {
            symrs_core::check_cancelled()?;
            if inputs.len() == limits.groebner.max_generators {
                return Err(groebner_resource_error(
                    GroebnerResource::Generators,
                    limits.groebner.max_generators,
                ));
            }
            check_polynomial_in_ring(&polynomial, &variables)?;
            inputs.push(polynomial);
        }
        let basis = GroebnerBasis::compute_with_order(
            inputs.iter().cloned(),
            MonomialOrder::Grevlex,
            limits.groebner,
        )?;
        Ok(Self {
            variables,
            inputs: inputs.into(),
            basis,
            limits,
        })
    }

    pub(super) fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    pub(super) fn is_zero(&self) -> bool {
        self.basis.is_zero_ideal()
    }

    pub(super) fn is_unit_ideal(&self) -> bool {
        self.basis.is_unit_ideal()
    }

    pub(super) fn derive(
        &self,
        generators: impl IntoIterator<Item = Polynomial>,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        Self::new_with_limits(generators, self.variables.iter().cloned(), limits)
    }

    pub(super) fn require_same_ring(&self, other: &Self) -> Result<(), ModuleIdealError> {
        check_same_ring(self, other)
    }

    pub(super) fn validate_polynomial(
        &self,
        polynomial: &Polynomial,
    ) -> Result<(), ModuleIdealError> {
        check_polynomial_in_ring(polynomial, &self.variables)
    }

    pub(super) fn ambient_dimension(&self) -> usize {
        self.variables.len()
    }

    pub(super) fn coordinate_symbols(&self) -> impl ExactSizeIterator<Item = &Symbol> {
        self.variables.iter()
    }

    pub(super) fn has_coordinate(&self, variable: &Symbol) -> bool {
        self.variables.binary_search(variable).is_ok()
    }

    pub(super) fn generators(&self) -> Vec<Polynomial> {
        self.basis.cloned_polynomials_where(|_| true)
    }

    pub(super) fn ordered_basis(
        &self,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<GroebnerBasis, ModuleIdealError> {
        symrs_core::check_cancelled()?;
        check_groebner_variable_limit(self.ambient_dimension(), limits)?;
        if limits == self.limits.groebner {
            match order {
                MonomialOrder::Grevlex => return Ok(self.basis.clone()),
                MonomialOrder::Lex => return Ok(self.basis.grevlex_to_lex()?),
                MonomialOrder::Grlex => {}
            }
        }
        Ok(GroebnerBasis::compute_with_order(
            self.inputs.iter().cloned(),
            order,
            limits,
        )?)
    }

    pub(super) fn presentation(&self) -> &[Polynomial] {
        &self.inputs
    }

    pub(super) fn initial_monomials(&self) -> Vec<Vec<u32>> {
        self.basis
            .leading_monomials(&self.variables)
            .expect("ideal basis is in its declared ring")
    }

    pub(super) fn is_zero_dimensional(&self) -> bool {
        !self.is_unit_ideal() && self.basis.is_zero_dimensional(&self.variables)
    }

    pub(super) fn univariate_eliminant(&self, variable: &Symbol) -> Option<Polynomial> {
        self.basis.univariate_eliminant(variable).cloned()
    }

    pub(super) fn normal_form(
        &self,
        polynomial: &Polynomial,
    ) -> Result<Polynomial, ModuleIdealError> {
        check_polynomial_in_ring(polynomial, &self.variables)?;
        Ok(self.basis.normal_form(polynomial)?)
    }

    pub(super) fn contains(&self, polynomial: &Polynomial) -> Result<bool, ModuleIdealError> {
        Ok(self.normal_form(polynomial)?.is_zero())
    }

    pub(super) fn equals(&self, other: &Self) -> Result<bool, ModuleIdealError> {
        check_same_ring(self, other)?;
        Ok(self.basis.same_basis(&other.basis))
    }

    pub(super) fn sum_with_limits(
        &self,
        other: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        check_same_ring(self, other)?;
        let mut generators = self.basis.cloned_polynomials_where(|_| true);
        generators.extend(other.basis.cloned_polynomials_where(|_| true));
        Self::new_with_limits(generators, self.variables.clone(), limits)
    }

    pub(super) fn intersection_with_limits(
        &self,
        other: &Self,
        limits: ModuleIdealLimits,
    ) -> Result<Self, ModuleIdealError> {
        symrs_core::check_cancelled()?;
        check_same_ring(self, other)?;
        if self.is_zero() || other.is_zero() {
            return Self::new_with_limits([], self.variables.clone(), limits);
        }
        if self.is_unit_ideal() {
            return Self::new_with_limits(
                other.basis.cloned_polynomials_where(|_| true),
                self.variables.clone(),
                limits,
            );
        }
        if other.is_unit_ideal() {
            return Self::new_with_limits(
                self.basis.cloned_polynomials_where(|_| true),
                self.variables.clone(),
                limits,
            );
        }

        let auxiliary = intersection_auxiliary_symbol(&self.variables)?;
        let extended_variable_count = self.variables.len().checked_add(1).ok_or_else(|| {
            groebner_resource_error(GroebnerResource::Variables, limits.groebner.max_variables)
        })?;
        check_groebner_variable_limit(extended_variable_count, limits.groebner)?;

        let auxiliary_expr = Expr::symbol(auxiliary.name());
        let auxiliary_polynomial = Polynomial::from_expr(&auxiliary_expr)?;
        let one_minus_auxiliary = Polynomial::from_expr(&Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), auxiliary_expr]),
        ]))?;

        let mut generators = self
            .basis
            .map_polynomials(|polynomial| auxiliary_polynomial.mul(polynomial))?;
        generators.extend(
            other
                .basis
                .map_polynomials(|polynomial| one_minus_auxiliary.mul(polynomial))?,
        );

        let elimination_basis = GroebnerBasis::compute_with_limits(generators, limits.groebner)?;
        let intersection_generators = elimination_basis
            .cloned_polynomials_where(|polynomial| !polynomial.variables().contains(&auxiliary));
        Self::new_with_limits(intersection_generators, self.variables.clone(), limits)
    }
}

/// Returns generators for the syzygy module of a two-entry row over Q[x].
///
/// For inputs f,g in the selected variable, the result is a basis of vectors
/// (u,v) satisfying u*f + v*g = 0 in Q[x]. Two nonzero inputs return the
/// primitive generator (g/gcd(f,g), -f/gcd(f,g)); one zero input has the
/// corresponding free-coordinate basis, and two zero inputs return the
/// standard basis of Q[x]^2. The Groebner layer computes the univariate gcd;
/// sparse rational-function nullspace verifies the returned module basis over
/// Q(x). Multivariate and higher-rank module syzygies are outside this slice.
pub fn univariate_syzygy_generators(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
) -> Result<Vec<[Polynomial; 2]>, ModuleIdealError> {
    univariate_syzygy_generators_with_limits(left, right, variable, ModuleIdealLimits::default())
}

/// Computes a two-entry univariate syzygy basis under explicit work limits.
pub fn univariate_syzygy_generators_with_limits(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
    limits: ModuleIdealLimits,
) -> Result<Vec<[Polynomial; 2]>, ModuleIdealError> {
    symrs_core::check_cancelled()?;
    check_univariate_degree(left, variable, limits)?;
    check_univariate_degree(right, variable, limits)?;

    let syzygies = if left.is_zero() && right.is_zero() {
        vec![
            [Polynomial::one(), Polynomial::zero()],
            [Polynomial::zero(), Polynomial::one()],
        ]
    } else {
        let gcd =
            GroebnerBasis::compute_with_limits([left.clone(), right.clone()], limits.groebner)?
                .principal_generator()
                .cloned()
                .ok_or(ModuleIdealError::Invariant(
                    "a nonzero univariate ideal has an empty Groebner basis",
                ))?;
        let right_cofactor = exact_quotient(right, &gcd)?;
        let left_cofactor = exact_quotient(left, &gcd)?;
        vec![[right_cofactor, negate_polynomial(&left_cofactor)]]
    };

    certify_syzygy_basis(left, right, &syzygies, limits.sparse_matrix)?;
    Ok(syzygies)
}

fn check_groebner_variable_limit(
    count: usize,
    limits: GroebnerLimits,
) -> Result<(), ModuleIdealError> {
    if count > limits.max_variables {
        return Err(groebner_resource_error(
            GroebnerResource::Variables,
            limits.max_variables,
        ));
    }
    Ok(())
}

fn groebner_resource_error(resource: GroebnerResource, limit: usize) -> ModuleIdealError {
    ModuleIdealError::Groebner(GroebnerBasisError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    })
}

fn check_polynomial_in_ring(
    polynomial: &Polynomial,
    variables: &[Symbol],
) -> Result<(), ModuleIdealError> {
    for variable in polynomial.variables() {
        if variables.binary_search(variable).is_err() {
            return Err(ModuleIdealError::UndeclaredVariable(
                variable.name().to_owned(),
            ));
        }
    }
    Ok(())
}

fn check_same_ring(left: &GradedIdeal, right: &GradedIdeal) -> Result<(), ModuleIdealError> {
    if left.variables != right.variables {
        return Err(ModuleIdealError::RingMismatch);
    }
    Ok(())
}

fn intersection_auxiliary_symbol(variables: &[Symbol]) -> Result<Symbol, ModuleIdealError> {
    if variables
        .iter()
        .any(|variable| variable.name().is_empty() || variable.name().starts_with('\0'))
    {
        return Err(ModuleIdealError::AuxiliarySymbolOrder);
    }
    Ok(Symbol::new("\0cas::math::ideal_intersection"))
}

fn check_univariate_degree(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: ModuleIdealLimits,
) -> Result<u32, ModuleIdealError> {
    if polynomial
        .variables()
        .iter()
        .any(|candidate| candidate != variable)
    {
        return Err(ModuleIdealError::NotUnivariate);
    }
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|candidate| candidate == variable);
    let degree = polynomial
        .terms()
        .map(|(exponents, _)| variable_index.map_or(0, |index| exponents[index]))
        .max()
        .unwrap_or(0);
    if usize::try_from(degree).unwrap_or(usize::MAX) > limits.max_univariate_syzygy_degree {
        return Err(ModuleIdealError::ResourceLimit {
            resource: ModuleIdealResource::SyzygyDegree,
            limit: limits.max_univariate_syzygy_degree,
        });
    }
    Ok(degree)
}

fn negate_polynomial(polynomial: &Polynomial) -> Polynomial {
    Polynomial {
        variables: polynomial.variables.clone(),
        terms: polynomial
            .terms
            .iter()
            .map(|(monomial, coefficient)| (monomial.clone(), -coefficient))
            .collect(),
    }
}

fn certify_syzygy_basis(
    left: &Polynomial,
    right: &Polynomial,
    syzygies: &[[Polynomial; 2]],
    limits: SparseMatrixLimits,
) -> Result<(), ModuleIdealError> {
    let entries = [left, right]
        .into_iter()
        .enumerate()
        .filter(|(_, polynomial)| !polynomial.is_zero())
        .map(|(column, polynomial)| {
            (
                0,
                column,
                RationalFunction::from_polynomial(polynomial.clone()),
            )
        })
        .collect::<Vec<_>>();
    let row = SparseRationalFunctionMatrix::from_triplets_with_limits(1, 2, entries, limits)?;
    let kernel = row.nullspace_basis_with_limits(limits)?;
    if left.is_zero() && right.is_zero() {
        if kernel.shape() != (2, 2) || syzygies.len() != 2 {
            return Err(ModuleIdealError::Invariant(
                "zero row has the wrong free-module kernel rank",
            ));
        }
        return Ok(());
    }
    if kernel.shape() != (2, 1) || syzygies.len() != 1 {
        return Err(ModuleIdealError::Invariant(
            "nonzero two-entry row has the wrong field-kernel dimension",
        ));
    }

    let kernel_vector = [
        kernel
            .get(0, 0)
            .cloned()
            .unwrap_or_else(RationalFunction::zero),
        kernel
            .get(1, 0)
            .cloned()
            .unwrap_or_else(RationalFunction::zero),
    ];
    let syzygy = &syzygies[0];
    let actual = [
        RationalFunction::from_polynomial(syzygy[0].clone()),
        RationalFunction::from_polynomial(syzygy[1].clone()),
    ];
    let pivot = kernel_vector
        .iter()
        .position(|entry| !entry.is_zero())
        .ok_or(ModuleIdealError::Invariant(
            "nonzero row has a zero nullspace basis vector",
        ))?;
    if actual[pivot].is_zero() {
        return Err(ModuleIdealError::Invariant(
            "computed primitive syzygy does not span the field kernel",
        ));
    }
    let scale = actual[pivot].div(&kernel_vector[pivot])?;
    for index in 0..2 {
        if kernel_vector[index].mul(&scale)? != actual[index] {
            return Err(ModuleIdealError::Invariant(
                "computed syzygy does not span the sparse-matrix field kernel",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        ModuleIdealError, ModuleIdealLimits, ModuleIdealResource, PolynomialIdeal,
        univariate_syzygy_generators, univariate_syzygy_generators_with_limits,
    };
    use crate::{Expr, Polynomial, Symbol};
    use crate::{GroebnerBasisError, GroebnerLimits, GroebnerResource, SparseMatrixLimits};

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a plain Q-polynomial")
    }

    fn power(variable: &Symbol, exponent: u32) -> Expr {
        Expr::pow(Expr::symbol(variable.name()), exponent).expect("nonnegative symbol power")
    }

    fn ring(x: &Symbol, y: &Symbol) -> Vec<Symbol> {
        vec![x.clone(), y.clone()]
    }

    #[test]
    fn syzygy_degree_is_explicit_not_a_fixed_ceiling() {
        let x = Symbol::new("x");
        let left = polynomial(power(&x, 65));
        let right = Polynomial::zero();
        let expected = vec![[Polynomial::zero(), -Polynomial::one()]];
        for limits in [ModuleIdealLimits::default(), ModuleIdealLimits::unbounded()] {
            assert_eq!(
                univariate_syzygy_generators_with_limits(&left, &right, &x, limits).unwrap(),
                expected
            );
        }
        let limits = ModuleIdealLimits::unbounded().with_max_univariate_syzygy_degree(64);
        assert_eq!(
            univariate_syzygy_generators_with_limits(&left, &right, &x, limits),
            Err(ModuleIdealError::ResourceLimit {
                resource: ModuleIdealResource::SyzygyDegree,
                limit: 64
            })
        );
    }

    #[test]
    fn normal_forms_membership_and_equality_use_the_reduced_basis() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let x_polynomial = polynomial(Expr::symbol("x"));
        let y_polynomial = polynomial(Expr::symbol("y"));
        let ideal =
            PolynomialIdeal::new([x_polynomial.clone()], ring(&x, &y)).expect("principal ideal");
        let multiple = polynomial(Expr::add([
            Expr::mul([Expr::symbol("x"), Expr::symbol("y")]),
            Expr::symbol("y"),
        ]));
        assert_eq!(
            ideal.normal_form(&multiple).expect("normal form"),
            y_polynomial
        );
        assert!(ideal.contains(&x_polynomial).expect("generator membership"));
        assert!(!ideal.contains(&y_polynomial).expect("nonmember"));

        let sum_expression = polynomial(Expr::add([Expr::symbol("x"), Expr::symbol("y")]));
        let first =
            PolynomialIdeal::new([x_polynomial.clone(), y_polynomial.clone()], ring(&x, &y))
                .expect("two-generator ideal");
        let redundant = PolynomialIdeal::new(
            [
                x_polynomial,
                y_polynomial,
                sum_expression,
                polynomial(Expr::mul([Expr::symbol("x"), Expr::symbol("y")])),
            ],
            ring(&x, &y),
        )
        .expect("redundant-generator ideal");
        assert!(first.equals(&redundant).expect("ideal equality"));
        assert_eq!(
            first
                .normal_form(&multiple)
                .expect("first canonical remainder"),
            redundant
                .normal_form(&multiple)
                .expect("equivalent ideal canonical remainder")
        );
    }

    #[test]
    fn ideal_sum_and_intersection_match_exact_identities() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let variables = ring(&x, &y);
        let x_ideal = PolynomialIdeal::new([polynomial(Expr::symbol("x"))], variables.clone())
            .expect("x ideal");
        let y_ideal = PolynomialIdeal::new([polynomial(Expr::symbol("y"))], variables.clone())
            .expect("y ideal");
        let sum = x_ideal.sum(&y_ideal).expect("ideal sum");
        let maximal = PolynomialIdeal::new(
            [polynomial(Expr::symbol("x")), polynomial(Expr::symbol("y"))],
            variables.clone(),
        )
        .expect("maximal ideal");
        assert!(sum.equals(&maximal).expect("sum identity"));

        let xy_ideal = PolynomialIdeal::new(
            [polynomial(Expr::mul([
                Expr::symbol("x"),
                Expr::symbol("y"),
            ]))],
            variables.clone(),
        )
        .expect("product ideal");
        assert!(
            x_ideal
                .intersection(&y_ideal)
                .expect("intersection")
                .equals(&xy_ideal)
                .expect("intersection identity")
        );
        assert!(
            x_ideal
                .intersection(&maximal)
                .expect("nested intersection")
                .equals(&x_ideal)
                .expect("nested ideal identity")
        );

        let zero_ideal = PolynomialIdeal::new([], variables.clone()).expect("zero ideal");
        assert!(
            zero_ideal
                .intersection(&maximal)
                .expect("zero intersection")
                .is_zero()
        );
        let unit_ideal = PolynomialIdeal::new([Polynomial::one()], variables).expect("unit ideal");
        assert!(
            unit_ideal
                .intersection(&maximal)
                .expect("unit intersection")
                .equals(&maximal)
                .expect("unit intersection identity")
        );
    }

    #[test]
    fn univariate_syzygies_generate_the_exact_module_kernel() {
        let x = Symbol::new("x");
        let left = polynomial(Expr::add([power(&x, 2), Expr::integer(-1)]));
        let right = polynomial(Expr::add([Expr::symbol("x"), Expr::integer(-1)]));
        let syzygies = univariate_syzygy_generators(&left, &right, &x).expect("univariate syzygy");
        assert_eq!(syzygies.len(), 1);
        assert_eq!(syzygies[0][0], Polynomial::one());
        assert_eq!(
            syzygies[0][1],
            polynomial(Expr::add([
                Expr::integer(-1),
                Expr::mul([Expr::integer(-1), Expr::symbol("x")])
            ]))
        );

        let zero = Polynomial::zero();
        let free = univariate_syzygy_generators(&zero, &zero, &x).expect("zero-row syzygy module");
        assert_eq!(free.len(), 2);
        assert_eq!(free[0], [Polynomial::one(), Polynomial::zero()]);
        assert_eq!(free[1], [Polynomial::zero(), Polynomial::one()]);

        let one_zero =
            univariate_syzygy_generators(&zero, &left, &x).expect("one-zero-entry syzygy module");
        assert_eq!(one_zero, vec![[Polynomial::one(), Polynomial::zero()]]);
    }

    #[test]
    fn ring_and_resource_limits_reject_out_of_scope_operations() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let ideal = PolynomialIdeal::new([polynomial(Expr::symbol("x"))], vec![x.clone()])
            .expect("univariate ideal");
        assert!(matches!(
            ideal.normal_form(&polynomial(Expr::symbol("y"))),
            Err(ModuleIdealError::UndeclaredVariable(name)) if name == "y"
        ));
        assert!(matches!(
            univariate_syzygy_generators(&polynomial(Expr::symbol("y")), &Polynomial::one(), &x,),
            Err(ModuleIdealError::NotUnivariate)
        ));
        assert!(matches!(
            PolynomialIdeal::new([], [x.clone(), x.clone()]),
            Err(ModuleIdealError::DuplicateRingVariable(name)) if name == "x"
        ));
        let other_ring =
            PolynomialIdeal::new([polynomial(Expr::symbol("x"))], vec![x.clone(), y.clone()])
                .expect("larger ring");
        assert!(matches!(
            ideal.equals(&other_ring),
            Err(ModuleIdealError::RingMismatch)
        ));

        let reserved = Symbol::new("\0user");
        let reserved_variables = vec![reserved.clone(), y.clone()];
        let reserved_ideal = PolynomialIdeal::new(
            [polynomial(Expr::symbol(reserved.name()))],
            reserved_variables.clone(),
        )
        .expect("NUL-named ring variable");
        let y_in_reserved_ring =
            PolynomialIdeal::new([polynomial(Expr::symbol("y"))], reserved_variables)
                .expect("second ideal in NUL-named ring");
        assert!(matches!(
            reserved_ideal.intersection(&y_in_reserved_ring),
            Err(ModuleIdealError::AuxiliarySymbolOrder)
        ));

        let limited = ModuleIdealLimits {
            groebner: GroebnerLimits {
                max_variables: 2,
                ..GroebnerLimits::default()
            },
            ..ModuleIdealLimits::default()
        };
        let bivariate_x = PolynomialIdeal::new_with_limits(
            [polynomial(Expr::symbol("x"))],
            ring(&x, &y),
            limited,
        )
        .expect("input bases fit variable limit");
        let bivariate_y = PolynomialIdeal::new_with_limits(
            [polynomial(Expr::symbol("y"))],
            ring(&x, &y),
            limited,
        )
        .expect("input bases fit variable limit");
        assert!(matches!(
            bivariate_x.intersection_with_limits(&bivariate_y, limited),
            Err(ModuleIdealError::Groebner(
                GroebnerBasisError::ResourceLimit {
                    resource: GroebnerResource::Variables,
                    limit: 2,
                }
            ))
        ));

        let syzygy_limits = ModuleIdealLimits {
            max_univariate_syzygy_degree: 0,
            ..ModuleIdealLimits::default()
        };
        assert!(matches!(
            univariate_syzygy_generators_with_limits(
                &polynomial(Expr::symbol("x")),
                &Polynomial::one(),
                &x,
                syzygy_limits,
            ),
            Err(ModuleIdealError::ResourceLimit {
                resource: ModuleIdealResource::SyzygyDegree,
                limit: 0,
            })
        ));

        let matrix_limited = ModuleIdealLimits {
            sparse_matrix: SparseMatrixLimits {
                max_rows: 0,
                ..SparseMatrixLimits::default()
            },
            ..ModuleIdealLimits::default()
        };
        assert!(matches!(
            univariate_syzygy_generators_with_limits(
                &polynomial(Expr::symbol("x")),
                &Polynomial::one(),
                &x,
                matrix_limited,
            ),
            Err(ModuleIdealError::SparseMatrix(_))
        ));
    }
}
