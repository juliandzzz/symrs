//! Exact algebraic coefficients in otherwise rational expressions.

use std::collections::{BTreeSet, HashMap};

use num_traits::{Signed, ToPrimitive, Zero};
use symrs_core::{TryFold, check_cancelled, substitute};

use super::embedding::Embedding;
use super::{AlgExtElem, AlgebraicExtension, ExtensionError, Qqbar, merge_extensions_with_limits};
use crate::factorization::FactorizationLimits;
use crate::{Expr, ExprError, ExprView, Polynomial, Symbol, UniPolynomial};

/// A common number field and a fresh indeterminate representing its generator.
///
/// Discover once across all inputs. Lift to ordinary rational functions, reduce
/// modulo the minimal polynomial after arithmetic (especially before testing
/// for zero), then lower back to the original embedding.
#[derive(Clone, Debug)]
pub struct AlgebraicLift {
    field: AlgebraicExtension,
    symbol: Symbol,
    to_basis: HashMap<Expr, Expr>,
    from_basis: HashMap<Expr, Expr>,
}

impl AlgebraicLift {
    /// Discover indexed roots, `I`, square roots, and real rational powers of exact
    /// constants, including those in guards. No field is built for rational inputs.
    pub fn from_exprs<'a>(
        exprs: impl IntoIterator<Item = &'a Expr>,
        limits: FactorizationLimits,
    ) -> Result<Option<Self>, ExtensionError> {
        Self::from_exprs_reserving(exprs, [], limits)
    }

    pub(crate) fn from_exprs_reserving<'a, 'b>(
        exprs: impl IntoIterator<Item = &'a Expr>,
        reserved: impl IntoIterator<Item = &'b Symbol>,
        limits: FactorizationLimits,
    ) -> Result<Option<Self>, ExtensionError> {
        const PREFIX: &str = "_alpha";
        let mut symbols = BTreeSet::new();
        let mut atoms = BTreeSet::new();
        for expr in exprs {
            check_cancelled()?;
            // A later radical may still need a fresh generator disjoint
            // from symbols in earlier, entirely rational entries.
            if !expr.may_have_algebraic_constants() && !expr.has_underscore_symbol() {
                continue;
            }
            for node in expr.subexprs() {
                check_cancelled()?;
                match node.view() {
                    ExprView::Symbol(s) if s.name().starts_with(PREFIX) => {
                        symbols.insert(s.name());
                    }
                    ExprView::Function {
                        function,
                        args: [_, _],
                    } if matches!(function.name(), "Root" | "ComplexRoot") => {
                        atoms.insert(node.without_conditions());
                    }
                    ExprView::Function { function, args: [] } if function.name() == "I" => {
                        atoms.insert(node.without_conditions());
                    }
                    ExprView::Function {
                        function,
                        args: [base],
                    } if function.name() == "sqrt"
                        && !base.is_zero()
                        && base.free_symbols_iter().next().is_none() =>
                    {
                        atoms.insert(node.without_conditions());
                    }
                    ExprView::RationalPow { base, .. } if base.as_rational().is_some() => {
                        atoms.insert(node.without_conditions());
                    }
                    _ => {}
                }
            }
        }
        let mut fields = Vec::new();
        for atom in atoms {
            match coefficient_field(atom, limits) {
                Ok(field) => fields.push(field),
                Err(ExtensionError::NotPolynomial) => continue,
                Err(error) => return Err(error),
            }
        }
        if fields.is_empty() {
            return Ok(None);
        }
        let (field, images) = merge_extensions_with_limits(&fields, limits)?;
        for symbol in reserved {
            check_cancelled()?;
            if symbol.name().starts_with(PREFIX) {
                symbols.insert(symbol.name());
            }
        }
        let symbol = (0..)
            .map(|i: usize| format!("{PREFIX}{i}"))
            .find(|name| !symbols.contains(name.as_str()))
            .map(Symbol::new)
            .expect("finite input symbol set");
        let mut to_basis = HashMap::new();
        let mut from_basis =
            HashMap::from([(Expr::symbol(symbol.name()), field.generator_expr().clone())]);
        for (source, image) in fields.iter().zip(images) {
            let name = source.generator_expr();
            let polynomial = image.power_basis().to_polynomial(&symbol).to_expr();
            if polynomial.as_rational().is_none() {
                from_basis
                    .entry(polynomial.clone())
                    .or_insert_with(|| name.clone());
            }
            to_basis.insert(name.clone(), polynomial);
        }
        Ok(Some(Self {
            field,
            symbol,
            to_basis,
            from_basis,
        }))
    }

    /// Discover a common field with the default factorization budget.
    pub fn from_exprs_default<'a>(
        exprs: impl IntoIterator<Item = &'a Expr>,
    ) -> Result<Option<Self>, ExtensionError> {
        Self::from_exprs(exprs, FactorizationLimits::default())
    }

    pub fn extension(&self) -> &AlgebraicExtension {
        &self.field
    }
    pub fn generator_symbol(&self) -> &Symbol {
        &self.symbol
    }
    pub fn generator_expr(&self) -> &Expr {
        self.field.generator_expr()
    }
    pub fn minimal_polynomial(&self) -> &UniPolynomial {
        self.field.modulus()
    }

    /// Whether a monomial contains a variable other than the field generator.
    /// Reduce first to classify the residue rather than its representative.
    pub fn contains_parameters(&self, polynomial: &Polynomial) -> bool {
        polynomial
            .variables()
            .iter()
            .enumerate()
            .any(|(axis, symbol)| {
                symbol != &self.symbol && polynomial.terms().any(|(powers, _)| powers[axis] != 0)
            })
    }

    /// Evaluate a constant, checking all denominator guards in the common field.
    pub fn lift_constant(&self, expr: &Expr) -> Result<AlgExtElem, ExtensionError> {
        self.field.from_expr(expr)
    }

    /// Replace the discovered atoms simultaneously, retaining all other variables and guards.
    pub fn lift_expr(&self, expr: &Expr) -> Result<Expr, ExtensionError> {
        substitute(expr, &self.to_basis).map_err(expression_error)
    }

    /// Substitute the distinguished root, preserving expression domain restrictions.
    pub fn lower_expr(&self, expr: &Expr) -> Result<Expr, ExtensionError> {
        substitute(expr, &self.from_basis).map_err(expression_error)
    }

    /// Render a field element, preferring its input radical over expanded coordinates.
    pub fn lower_element(&self, elem: &AlgExtElem) -> Expr {
        if elem.field() == &self.field && self.from_basis.len() > 1 {
            let coordinates = elem.power_basis().to_polynomial(&self.symbol).to_expr();
            if let Some(name) = self.from_basis.get(&coordinates) {
                return name.clone();
            }
        }
        elem.to_expr()
    }
}

fn coefficient_field(
    atom: Expr,
    limits: FactorizationLimits,
) -> Result<AlgebraicExtension, ExtensionError> {
    let (modulus, embedding) = match atom.view() {
        ExprView::Function {
            function,
            args: [polynomial, index],
        } if matches!(function.name(), "Root" | "ComplexRoot") => {
            Embedding::certified_indexed_root(
                polynomial,
                index,
                function.name() == "ComplexRoot",
                limits,
            )?
        }
        _ => {
            let value = Radical(limits).try_fold(&atom)?;
            (value.monic_polynomial(), Embedding::isolated(value))
        }
    };
    Ok(AlgebraicExtension::from_certified(
        modulus,
        atom,
        Some(embedding),
    ))
}

/// Only folded under candidate radical heads, never over the free polynomial variables.
struct Radical(FactorizationLimits);

impl TryFold for Radical {
    type Output = Qqbar;
    type Error = ExtensionError;

    fn fold(&mut self, node: &Expr, children: Vec<Qqbar>) -> Result<Qqbar, ExtensionError> {
        match node.view() {
            ExprView::Rational(value) => Ok(Qqbar::from_rational(value.clone())),
            ExprView::Function { function, args: [] } if function.name() == "I" => Ok(Qqbar::i()),
            ExprView::Function {
                function,
                args: [_],
            } if function.name() == "sqrt" => children[0].nth_root_with_limits(2, self.0),
            ExprView::RationalPow { base, exponent } => {
                let base = base.as_rational().ok_or(ExtensionError::NotPolynomial)?;
                let degree = exponent
                    .denom()
                    .to_u32()
                    .ok_or(ExtensionError::ResourceLimit)?;
                let power = exponent
                    .numer()
                    .to_i64()
                    .ok_or(ExtensionError::ResourceLimit)?;
                // Real odd roots of negatives are not principal complex roots.
                let root = Qqbar::from_rational(base.abs()).nth_root_with_limits(degree, self.0)?;
                if base.is_negative() {
                    root.neg()?.pow(power)
                } else {
                    root.pow(power)
                }
            }
            ExprView::Add(_) => children
                .iter()
                .try_fold(Qqbar::from_rational(Zero::zero()), |acc, term| {
                    acc.add(term)
                }),
            ExprView::Mul(_) => children
                .iter()
                .try_fold(Qqbar::from_rational(num_traits::One::one()), |acc, term| {
                    acc.mul(term)
                }),
            ExprView::Pow { exponent, .. } => {
                children[0].pow(exponent.to_i64().ok_or(ExtensionError::ResourceLimit)?)
            }
            _ => Err(ExtensionError::NotPolynomial),
        }
    }
}

fn expression_error(error: ExprError) -> ExtensionError {
    match error {
        ExprError::Cancelled(e) => e.into(),
        ExprError::NegativeBaseEvenDenominator => ExtensionError::AmbiguousEmbedding,
        _ => ExtensionError::DivisionByZero,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RationalFunction;
    use num_rational::BigRational;
    use symrs_core::ExactConstant;

    fn sqrt(n: i64) -> Expr {
        Expr::apply("sqrt", [Expr::integer(n)])
    }
    fn i() -> Expr {
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    }
    fn power(n: i64, p: i64, d: i64) -> Expr {
        Expr::pow_rational(Expr::integer(n), BigRational::new(p.into(), d.into())).unwrap()
    }
    fn lift(expr: &Expr) -> AlgebraicLift {
        AlgebraicLift::from_exprs_default([expr]).unwrap().unwrap()
    }

    #[test]
    fn indexed_roots_select_the_certified_embedding_and_preserve_the_label() {
        let u = Expr::symbol("u");
        let square = Expr::pow(u.clone(), 2).unwrap();
        for (head, constant, companion) in [("Root", 2, sqrt(2)), ("ComplexRoot", -1, i())] {
            let root = Expr::apply(
                head,
                [square.clone() - Expr::integer(constant), Expr::integer(0)],
            );
            let field = lift(&root);
            assert_eq!(
                field.lower_expr(&field.lift_expr(&root).unwrap()).unwrap(),
                root
            );
            let common = AlgebraicLift::from_exprs_default([&root, &companion])
                .unwrap()
                .unwrap();
            let selected = common.lift_constant(&root).unwrap();
            let other = common.lift_constant(&companion).unwrap();
            assert_eq!(selected, if head == "Root" { other.neg() } else { other });
        }
        let invalid = Expr::apply("Root", [square - Expr::integer(2), Expr::integer(2)]);
        assert!(matches!(
            AlgebraicLift::from_exprs_default([&invalid]),
            Err(ExtensionError::RootIndexOutOfBounds { .. })
        ));
        let radical = Expr::apply("Root", [u, Expr::integer(3)]);
        assert!(
            AlgebraicLift::from_exprs_default([&radical])
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn discovers_guard_atoms_and_reserves_names_from_skipped_inputs() {
        let reserved = Expr::symbol("_alpha0") + Expr::integer(1);
        let guarded = Expr::integer(1).with_domain_condition(
            symrs_core::DomainCondition::predicate("test.domain", [i(), Expr::symbol("_alpha1")]),
        );
        let lift = AlgebraicLift::from_exprs_default([&reserved, &guarded])
            .unwrap()
            .unwrap();
        assert_eq!(lift.generator_symbol().name(), "_alpha2");
        assert_eq!(lift.extension().degree(), 2);
    }

    #[test]
    fn discovers_only_constants_and_reserves_all_input_symbols() {
        let x = Expr::symbol("_alpha0");
        let symbolic = Expr::apply("sqrt", [x.clone()]);
        assert!(
            AlgebraicLift::from_exprs_default([&symbolic, &Expr::integer(2)])
                .unwrap()
                .is_none()
        );
        let l = AlgebraicLift::from_exprs_default([&x, &sqrt(3), &sqrt(3)])
            .unwrap()
            .unwrap();
        assert_ne!(Some(l.generator_symbol()), x.as_symbol());
        assert_eq!(l.extension().degree(), 2);
        let expr = Expr::mul([x, Expr::pow(sqrt(3), -1).unwrap()]);
        let lifted = l.lift_expr(&expr).unwrap();
        assert!(lifted.contains_symbol(l.generator_symbol()));
        assert_eq!(l.lower_expr(&lifted).unwrap(), expr);
        assert!(l.lift_constant(&symbolic).is_err());
    }

    #[test]
    fn exact_rational_radicals_preserve_powers_and_embedding() {
        for (atom, degree, result) in [
            (i(), 2, -1),
            (sqrt(3), 2, 3),
            (sqrt(-3), 2, -3),
            (power(2, 1, 3), 3, 2),
            (power(-2, 2, 3), 3, 4),
        ] {
            let l = lift(&atom);
            assert_eq!(l.minimal_polynomial().degree(), Some(degree));
            assert_eq!(l.generator_expr(), &atom);
            let value = l.lift_constant(&atom).unwrap();
            assert_eq!(l.lower_element(&value), atom);
            assert_eq!(
                value.pow(degree as i64).unwrap().to_expr(),
                Expr::integer(result)
            );
        }
        let atom = power(2, -1, 3);
        assert_eq!(
            lift(&atom)
                .lift_constant(&atom)
                .unwrap()
                .pow(-3)
                .unwrap()
                .to_expr(),
            Expr::integer(2)
        );
        let expr = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(2), sqrt(2)])]);
        let l = lift(&expr);
        assert_eq!(l.lower_element(&l.lift_constant(&expr).unwrap()), expr);
    }

    #[test]
    fn compositum_recovers_the_selected_generators_and_nested_roots() {
        let sum = Expr::add([i(), sqrt(2)]);
        let l = lift(&sum);
        assert_eq!(l.extension().degree(), 4);
        assert_eq!(l.generator_expr(), &sum);
        for atom in [i(), sqrt(2)] {
            let value = l.lift_constant(&atom).unwrap();
            assert_eq!(l.lower_element(&value), atom);
            assert_eq!(l.lower_expr(&l.lift_expr(&atom).unwrap()).unwrap(), atom);
            assert_eq!(
                l.lift_expr(&atom).unwrap(),
                value
                    .power_basis()
                    .to_polynomial(l.generator_symbol())
                    .to_expr()
            );
        }
        let z = Expr::mul([i(), sqrt(3)]);
        let l = AlgebraicLift::from_exprs_default([&z, &sqrt(-3)])
            .unwrap()
            .unwrap();
        assert_eq!(
            l.lift_constant(&z).unwrap(),
            l.lift_constant(&sqrt(-3)).unwrap()
        );
        let nested = Expr::apply("sqrt", [sqrt(2)]);
        let l = lift(&nested);
        assert_eq!(
            l.lift_constant(&nested).unwrap().pow(2).unwrap(),
            l.lift_constant(&sqrt(2)).unwrap()
        );
        assert!(matches!(
            AlgebraicLift::from_exprs([&sum], FactorizationLimits::default().with_max_degree(3)),
            Err(ExtensionError::ResourceLimit)
        ));
    }

    #[test]
    fn reduces_rational_and_parametric_denominators_exactly() {
        for (x, n) in [(Expr::integer(1), 2), (Expr::symbol("x"), 3)] {
            let root = sqrt(n);
            let l = lift(&root);
            let denominator = Expr::add([x.clone(), root.clone()]);
            let inverse = Expr::pow(denominator, -1).unwrap();
            let rf =
                RationalFunction::from_expr_algebraic(&l.lift_expr(&inverse).unwrap()).unwrap();
            assert_eq!(
                l.contains_parameters(rf.denominator()),
                x.as_symbol().is_some()
            );
            assert!(!l.contains_parameters(rf.numerator()));
            let reduced = l.reduce_rational(&rf).unwrap();
            assert!(
                !reduced
                    .denominator()
                    .variables()
                    .contains(l.generator_symbol())
            );
            let expected = Expr::mul([
                x.clone() - root,
                Expr::pow(Expr::pow(x, 2).unwrap() - Expr::integer(n), -1).unwrap(),
            ]);
            assert_eq!(
                reduced,
                RationalFunction::from_expr_algebraic(&l.lift_expr(&expected).unwrap()).unwrap()
            );
            assert_eq!(
                l.reduce_rational(&reduced.mul(&rf.reciprocal().unwrap()).unwrap())
                    .unwrap(),
                RationalFunction::one()
            );
        }
    }

    #[test]
    fn cubic_inverse_over_two_indeterminates_has_no_generator_poles() {
        let l = lift(&power(2, 1, 3));
        let alpha = Expr::symbol(l.generator_symbol().name());
        let denom = Expr::symbol("x") + Expr::symbol("y") * alpha;
        let value = RationalFunction::from_expr_algebraic(&denom).unwrap();
        let inverse = l.reduce_rational(&value.reciprocal().unwrap()).unwrap();
        assert!(
            !inverse
                .denominator()
                .variables()
                .contains(l.generator_symbol())
        );
        let product = value.mul(&inverse).unwrap();
        assert_eq!(
            l.reduce_rational(&product).unwrap(),
            RationalFunction::one()
        );
    }

    #[test]
    fn reduces_sparse_powers_and_rejects_a_pole_in_the_quotient() {
        let l = lift(&i());
        let alpha = Expr::symbol(l.generator_symbol().name());
        let p = Polynomial::from_expr(&Expr::pow(alpha.clone(), u32::MAX).unwrap()).unwrap();
        assert_eq!(l.reduce_polynomial(&p).unwrap().to_expr(), -alpha);
        let modulus = l.minimal_polynomial().to_polynomial(l.generator_symbol());
        assert!(l.reduce_polynomial(&modulus).unwrap().is_zero());
        let pole = RationalFunction::new(Polynomial::one(), modulus).unwrap();
        assert_eq!(
            l.reduce_rational(&pole),
            Err(ExtensionError::DivisionByZero)
        );
    }
}
