//! Algebraic-coefficient polynomial ideals backed by `symrs_algebra::ideal`.

use symrs::math::GroebnerLimits;
use symrs::{Expr, MonomialOrder, Symbol};
use symrs_algebra::commutative::CommutativeAlgebraError;
use symrs_algebra::ideal::{
    eliminate_exprs_with_limits, groebner_basis_exprs_with_limits, normal_form_expr_with_limits,
};
use symrs_algebra::ideals::ModuleIdealError;

#[derive(Clone)]
pub(super) struct AlgebraicIdeal {
    generators: Vec<Expr>,
    variables: Vec<Symbol>,
    limits: GroebnerLimits,
}

impl AlgebraicIdeal {
    pub(super) fn new(
        generators: &[Expr],
        variables: &[Symbol],
        limits: GroebnerLimits,
    ) -> Result<Self, CommutativeAlgebraError> {
        let basis =
            groebner_basis_exprs_with_limits(generators, variables, MonomialOrder::Lex, limits)?;
        let mut ordered = variables.to_vec();
        ordered.sort_unstable();
        Ok(Self {
            generators: basis,
            variables: ordered,
            limits,
        })
    }

    pub(super) fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    pub(super) fn generators(&self) -> &[Expr] {
        &self.generators
    }

    pub(super) const fn groebner_limits(&self) -> GroebnerLimits {
        self.limits
    }

    pub(super) fn is_zero(&self) -> bool {
        self.generators.is_empty()
    }

    pub(super) fn is_unit_ideal(&self) -> bool {
        self.generators.len() == 1 && self.generators[0] == Expr::integer(1)
    }

    pub(super) fn same_basis(&self, other: &Self) -> bool {
        self.variables == other.variables && self.generators == other.generators
    }

    pub(super) fn groebner_basis_with_limits(
        &self,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Vec<Expr>, CommutativeAlgebraError> {
        groebner_basis_exprs_with_limits(&self.generators, &self.variables, order, limits)
    }

    pub(super) fn normal_form(&self, query: &Expr) -> Result<Expr, CommutativeAlgebraError> {
        normal_form_expr_with_limits(
            &self.generators,
            &self.variables,
            query,
            MonomialOrder::Lex,
            self.limits,
        )
    }

    pub(super) fn eliminate(&self, eliminated: &[Symbol]) -> Result<Self, CommutativeAlgebraError> {
        let basis = eliminate_exprs_with_limits(
            &self.generators,
            &self.variables,
            eliminated,
            self.limits,
        )?;
        let remaining: Vec<Symbol> = self
            .variables
            .iter()
            .filter(|v| !eliminated.contains(v))
            .cloned()
            .collect();
        Ok(Self {
            generators: basis,
            variables: remaining,
            limits: self.limits,
        })
    }

    pub(super) fn sum(&self, other: &Self) -> Result<Self, CommutativeAlgebraError> {
        if self.variables != other.variables {
            return Err(ModuleIdealError::RingMismatch.into());
        }
        let mut combined = self.generators.clone();
        combined.extend(other.generators.iter().cloned());
        Self::new(&combined, &self.variables, self.limits)
    }
}
