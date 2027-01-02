//! Expression ideals over the common embedded number field.

use super::error::CommutativeAlgebraError as Error;
use super::ring::{check_ring, lex_symbols, rename};
use crate::ideal::groebner::{RowOrder, basis_in_chart, reduce_in_ring};
use crate::parametric::sparse::split_variable;
use crate::{
    AlgebraicLift, Expr, ExtensionError, GroebnerLimits, ModuleIdealError, MonomialOrder,
    Polynomial, PolynomialError, RationalFunction, Symbol,
};
use symrs_core::{DomainCondition, ExactConstant, check_cancelled};

/// A common coefficient field for a batch of polynomial expressions.
/// Rational inputs require neither a field extension nor an auxiliary variable.
#[derive(Debug, Clone)]
pub struct AlgebraicCoefficients(Option<AlgebraicLift>);

impl AlgebraicCoefficients {
    /// Reserve even unused ring coordinates against collisions with the generator.
    pub fn discover<'a>(
        expressions: impl IntoIterator<Item = &'a Expr>,
        variables: &[Symbol],
    ) -> Result<Self, ExtensionError> {
        AlgebraicLift::from_exprs_reserving(expressions, variables, Default::default()).map(Self)
    }

    pub(crate) fn lift(&self) -> Option<&AlgebraicLift> {
        self.0.as_ref()
    }

    /// The distinguished generator, if one is needed, in the original embedding.
    pub fn generator_expr(&self) -> Option<&Expr> {
        self.lift().map(AlgebraicLift::generator_expr)
    }

    /// Convert a polynomial, allowing division by nonzero field constants but
    /// never silently cancelling a domain restriction on an indeterminate.
    pub fn polynomial(&self, expression: &Expr) -> Result<Polynomial, Error> {
        check_cancelled()?;
        let Some(lift) = &self.0 else {
            return Ok(Polynomial::from_expr(expression)?);
        };
        for guard in expression.domain_conditions() {
            match guard {
                DomainCondition::NonZero(x) if x.free_symbols_iter().next().is_none() => {
                    if lift.lift_constant(x)?.is_zero() {
                        return Err(ExtensionError::DivisionByZero.into());
                    }
                }
                _ => return Err(PolynomialError::DomainRestricted.into()),
            }
        }
        Ok(self.rational(expression)?.to_polynomial()?)
    }

    /// Interpret a value in the rational function field. Callers handling
    /// equations must separately retain all original domain restrictions.
    pub fn rational(&self, expression: &Expr) -> Result<RationalFunction, Error> {
        let Some(lift) = &self.0 else {
            return Ok(RationalFunction::from_expr_algebraic(expression)?);
        };
        let lifted = lift.lift_expr(expression)?;
        let value = RationalFunction::from_expr_algebraic(&lifted)?;
        Ok(lift.reduce_rational(&value)?)
    }

    /// Compare a recovered coordinate to the distinguished root by embedding
    /// both number fields in their certified compositum.
    pub fn matches_generator(
        &self,
        coordinate: &crate::AlgExtElem,
    ) -> Result<bool, ExtensionError> {
        let Some(lift) = &self.0 else {
            return Ok(true);
        };
        let (_, images) =
            crate::merge_extensions(&[lift.extension().clone(), coordinate.field().clone()])?;
        Ok(images[0] == coordinate.map_generator(&images[1])?)
    }

    /// Append the auxiliary coordinate and its defining relation, in that order
    /// within their respective lists. Solvers must select the distinguished
    /// embedding before projecting the last coordinate away.
    pub fn adjoin(&self, variables: &mut Vec<Symbol>, generators: &mut Vec<Polynomial>) {
        if let Some(lift) = &self.0 {
            lift.adjoin_relation(variables, generators);
        }
    }

    /// Equations on Q-valued tuples: each independent power-basis component
    /// must vanish. This restriction is stronger than adjoining a variable
    /// satisfying the minimal polynomial, which need not have rational roots.
    pub fn rational_constraints(&self, polynomial: &Polynomial) -> Result<Vec<Polynomial>, Error> {
        match &self.0 {
            None => Ok(vec![polynomial.clone()]),
            Some(lift) => Ok(lift.components(polynomial)?.into_values().collect()),
        }
    }

    pub(crate) fn lower(&self, polynomial: &Polynomial) -> Result<Expr, ExtensionError> {
        match &self.0 {
            Some(lift) => lift.lower_expr(&lift.reduce_polynomial(polynomial)?.to_expr()),
            None => Ok(polynomial.to_expr()),
        }
    }
}

impl AlgebraicLift {
    fn adjoin_relation(&self, variables: &mut Vec<Symbol>, equations: &mut Vec<Polynomial>) {
        variables.push(self.generator_symbol().clone());
        equations.push(
            self.minimal_polynomial()
                .to_polynomial(self.generator_symbol()),
        );
    }

    fn components(
        &self,
        p: &Polynomial,
    ) -> Result<std::collections::BTreeMap<u32, Polynomial>, Error> {
        Ok(split_variable::<u32>(
            &self.reduce_polynomial(p)?,
            self.generator_symbol(),
        )?)
    }
}

/// Keep the Gaussian coordinate separate: over real unknowns both parts of
/// each residual must vanish, not the impossible real equation i² + 1 = 0.
pub struct RealCoefficients {
    real: AlgebraicCoefficients,
    imaginary: Option<AlgebraicLift>,
}

impl RealCoefficients {
    pub fn discover(expressions: &[Expr], variables: &[Symbol]) -> Result<Self, ExtensionError> {
        if !expressions.iter().any(Expr::has_imaginary_unit) {
            return Ok(Self {
                real: AlgebraicCoefficients::discover(expressions, variables)?,
                imaginary: None,
            });
        }
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let reserved = variables.iter().chain(
            expressions
                .iter()
                .filter(|e| e.has_underscore_symbol())
                .flat_map(Expr::free_symbols_iter),
        );
        let imaginary = AlgebraicLift::from_exprs_reserving([&i], reserved, Default::default())?
            .expect("I generates the Gaussian field");
        let masked = expressions
            .iter()
            .map(|e| imaginary.lift_expr(e))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            real: AlgebraicCoefficients::discover(&masked, variables)?,
            imaginary: Some(imaginary),
        })
    }

    pub fn is_rational(&self) -> bool {
        self.imaginary.is_none() && self.real.generator_expr().is_none()
    }

    pub fn rational(&self, expression: &Expr) -> Result<RationalFunction, Error> {
        let Some(i) = &self.imaginary else {
            return self.real.rational(expression);
        };
        let value = self.real.rational(&i.lift_expr(expression)?)?;
        Ok(i.reduce_rational(&value)?)
    }

    /// Split real and imaginary equations before adjoining the real field.
    /// The original residual indices stay first, followed by any nonzero
    /// imaginary components, then the minimal polynomial.
    pub fn adjoin(
        &self,
        variables: &mut Vec<Symbol>,
        equations: &mut Vec<Polynomial>,
    ) -> Result<Option<&Expr>, Error> {
        if let Some(i) = &self.imaginary {
            let mut imaginary = Vec::new();
            for equation in &mut *equations {
                let (re, im) = cartesian_parts(i, equation)?;
                *equation = re;
                if let Some(im) = im {
                    imaginary.push(im);
                }
            }
            equations.extend(imaginary);
        }
        self.real.adjoin(variables, equations);
        Ok(self.real.generator_expr())
    }

    /// On real points, a complex guard is nonzero exactly when its norm is.
    pub fn guard(&self, p: &Polynomial) -> Result<Polynomial, Error> {
        let Some(i) = &self.imaginary else {
            return Ok(p.clone());
        };
        let (re, im) = cartesian_parts(i, p)?;
        let Some(im) = im else {
            return Ok(re);
        };
        Ok(re.mul(&re)? + im.mul(&im)?)
    }
}

fn cartesian_parts(
    i: &AlgebraicLift,
    p: &Polynomial,
) -> Result<(Polynomial, Option<Polynomial>), Error> {
    let mut parts = i.components(p)?;
    let re = parts.remove(&0).unwrap_or_else(Polynomial::zero);
    let im = parts.remove(&1);
    if !parts.is_empty() {
        return Err(Error::Invariant("unreduced Gaussian coefficient"));
    }
    Ok((re, im))
}

/// Sylvester resultant over the common embedded coefficient field. Other
/// symbols remain parameters. Reduce before determining degrees, since a
/// leading coefficient can vanish modulo the minimal polynomial.
pub fn resultant_exprs(left: &Expr, right: &Expr, variable: &Symbol) -> Result<Expr, Error> {
    let field = AlgebraicCoefficients::discover([left, right], std::slice::from_ref(variable))?;
    let left = field.polynomial(left)?;
    let right = field.polynomial(right)?;
    let result = crate::resultant(&left, &right, variable)?;
    Ok(field.lower(&result)?)
}

/// Reduced monic basis over the number field generated by the coefficients.
/// Problem variables are ordered by name; the field generator is a separate,
/// strictly lower block even for graded orders.
pub fn groebner_basis_exprs_with_limits(
    expressions: &[Expr],
    variables: &[Symbol],
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Expr>, Error> {
    ExpressionBasis::compute(expressions, variables, &[], None, order, limits)?.project(&[])
}

/// Contract to the variables not in `eliminated`, retaining the coefficient field.
pub fn eliminate_exprs_with_limits(
    expressions: &[Expr],
    variables: &[Symbol],
    eliminated: &[Symbol],
    limits: GroebnerLimits,
) -> Result<Vec<Expr>, Error> {
    ExpressionBasis::compute(
        expressions,
        variables,
        eliminated,
        None,
        MonomialOrder::Lex,
        limits,
    )?
    .project(eliminated)
}

/// Unique remainder in the common field of the generators and query. A zero
/// remainder is equivalent to membership, including for a rational ideal and
/// an algebraic query.
pub fn normal_form_expr_with_limits(
    expressions: &[Expr],
    variables: &[Symbol],
    query: &Expr,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Expr, Error> {
    let basis = ExpressionBasis::compute(expressions, variables, &[], Some(query), order, limits)?;
    let input = basis.field.polynomial(query)?;
    check_ring(&input, &basis.sorted_ring())?;
    let query = rename(&input, &basis.source, &basis.chart)?;
    let remainder = reduce_in_ring(&query, &basis.rows, &basis.chart, basis.order, limits)?;
    basis.lower(&remainder)
}

struct ExpressionBasis {
    field: AlgebraicCoefficients,
    source: Vec<Symbol>,
    chart: Vec<Symbol>,
    rows: Vec<Polynomial>,
    order: RowOrder,
}

impl ExpressionBasis {
    fn compute(
        expressions: &[Expr],
        variables: &[Symbol],
        eliminated: &[Symbol],
        query: Option<&Expr>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Self, Error> {
        let field = AlgebraicCoefficients::discover(expressions.iter().chain(query), variables)?;
        let mut source = variables.to_vec();
        source.sort_unstable();
        if let Some(pair) = source.windows(2).find(|p| p[0] == p[1]) {
            return Err(ModuleIdealError::DuplicateRingVariable(pair[0].name().to_owned()).into());
        }
        for v in eliminated {
            if source.binary_search(v).is_err() {
                return Err(ModuleIdealError::UndeclaredVariable(v.name().to_owned()).into());
            }
        }
        source.sort_by_key(|v| !eliminated.contains(v));
        let mut inputs = expressions
            .iter()
            .map(|e| field.polynomial(e))
            .collect::<Result<Vec<_>, _>>()?;
        field.adjoin(&mut source, &mut inputs);
        let chart = lex_symbols(source.len());
        let mut ring = source.clone();
        ring.sort_unstable();
        for input in &mut inputs {
            check_ring(input, &ring)?;
            *input = rename(input, &source, &chart)?;
        }
        let order = if field.0.is_some() {
            RowOrder::over_extension(order)
        } else {
            order.into()
        };
        let rows = basis_in_chart(inputs, &chart, order, limits)?;
        Ok(Self {
            field,
            source,
            chart,
            rows,
            order,
        })
    }

    fn sorted_ring(&self) -> Vec<Symbol> {
        let mut ring = self.source.clone();
        ring.sort_unstable();
        ring
    }

    fn lower(&self, row: &Polynomial) -> Result<Expr, Error> {
        let polynomial = rename(row, &self.chart, &self.source)?;
        Ok(self.field.lower(&polynomial)?)
    }

    fn project(&self, eliminated: &[Symbol]) -> Result<Vec<Expr>, Error> {
        let prefix = self
            .source
            .iter()
            .take_while(|v| eliminated.contains(v))
            .count();
        let mut result = Vec::new();
        for row in &self.rows {
            check_cancelled()?;
            if row
                .variables()
                .iter()
                .any(|v| self.chart[..prefix].contains(v))
            {
                continue;
            }
            // The standalone minimal polynomial reduces to zero; a unit does not.
            let value = self.lower(row)?;
            if !value.is_zero() {
                result.push(value);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::ExactConstant;

    #[test]
    fn resultant_specializes_coefficients_before_and_after_elimination() {
        let variable = Symbol::new("_alpha0");
        let u = Expr::symbol("_alpha0");
        let s = Expr::symbol("s");
        let a = Expr::apply("sqrt", [Expr::integer(3)]);
        let linear = u.clone() - a.clone();
        let quadratic = Expr::pow(u.clone(), 2).unwrap() - s.clone();
        assert_eq!(
            resultant_exprs(&linear, &quadratic, &variable).unwrap(),
            Expr::integer(3) - s.clone()
        );
        let zero = Expr::pow(a.clone(), 2).unwrap() - Expr::integer(3);
        let constant = zero * u.clone() + a.clone();
        assert_eq!(
            resultant_exprs(&constant, &quadratic, &variable).unwrap(),
            Expr::integer(3)
        );
        assert_eq!(
            resultant_exprs(&linear, &(u.clone() - s.clone()), &variable).unwrap(),
            a - s
        );
        let guarded = u.clone() * Expr::pow(u, -1).unwrap();
        assert!(matches!(
            resultant_exprs(&guarded, &linear, &variable),
            Err(Error::Polynomial(PolynomialError::DomainRestricted))
        ));
    }

    #[test]
    fn resultant_respects_the_selected_embedding_at_multiple_degrees() {
        let variable = Symbol::new("x");
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let linear = &x - &y;
        for degree in [2, 5, 16] {
            let f = Expr::pow(x.clone(), degree).unwrap() - &a;
            let power = Expr::pow(y.clone(), degree).unwrap();
            let value = &power - &a;
            assert_eq!(resultant_exprs(&linear, &f, &variable).unwrap(), value);
            let signed = if degree % 2 == 0 { value } else { &a - power };
            assert_eq!(resultant_exprs(&f, &linear, &variable).unwrap(), signed);
        }
        let g = &x * &x - &a;
        let f = Expr::pow(x, 4).unwrap() - 2;
        assert!(resultant_exprs(&g, &f, &variable).unwrap().is_zero());
    }

    #[test]
    fn algebraic_basis_uses_a_coefficient_block_in_every_order() {
        let variables = ["_alpha0", "λ"].map(Symbol::new);
        let x = Expr::symbol("_alpha0");
        let y = Expr::symbol("λ");
        let a = Expr::pow_rational(
            Expr::integer(2),
            num_rational::BigRational::new(1.into(), 3.into()),
        )
        .unwrap();
        let a2 = Expr::pow(a.clone(), 2).unwrap();
        let relation = x.clone() - a2.clone() * y.clone();
        let query = x.clone() * a;
        for order in [
            MonomialOrder::Lex,
            MonomialOrder::Grlex,
            MonomialOrder::Grevlex,
        ] {
            let limits = GroebnerLimits::default();
            let rows = groebner_basis_exprs_with_limits(
                std::slice::from_ref(&relation),
                &variables,
                order,
                limits,
            )
            .unwrap();
            assert_eq!(rows.as_slice(), std::slice::from_ref(&relation));
            let remainder =
                normal_form_expr_with_limits(&rows, &variables, &query, order, limits).unwrap();
            assert_eq!(remainder, Expr::integer(2) * y.clone());
        }
    }

    #[test]
    fn algebraic_elimination_contracts_only_the_requested_variables() {
        let vars = ["x", "y"].map(Symbol::new);
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let limits = GroebnerLimits::default();
        for (root, square) in [(a, 2), (i, -1)] {
            let system = [
                y.clone() - root.clone(),
                x.clone() - Expr::pow(y.clone(), 2).unwrap(),
            ];
            assert_eq!(
                eliminate_exprs_with_limits(&system, &vars, &vars[1..], limits).unwrap(),
                [x.clone() - Expr::integer(square)]
            );
            assert_eq!(
                eliminate_exprs_with_limits(&system, &vars, &vars[..1], limits).unwrap(),
                [y.clone() - root]
            );
            assert!(
                eliminate_exprs_with_limits(&system, &vars, &vars, limits)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn algebraic_membership_inverts_constants_and_respects_limits_and_poles() {
        let vars = [Symbol::new("x")];
        let x = Expr::symbol("x");
        let a = Expr::apply("sqrt", [Expr::integer(2)]);
        let system = [x.clone() * Expr::pow(a.clone(), -1).unwrap() - Expr::integer(1)];
        let order = MonomialOrder::Lex;
        let limits = GroebnerLimits::default();
        assert!(
            normal_form_expr_with_limits(&system, &vars, &(x.clone() - a), order, limits)
                .unwrap()
                .is_zero()
        );
        assert!(matches!(
            groebner_basis_exprs_with_limits(&system, &vars, order, limits.with_max_variables(1)),
            Err(Error::Groebner(_))
        ));
        let guarded = x.clone() * Expr::pow(x, -1).unwrap();
        assert!(normal_form_expr_with_limits(&system, &vars, &guarded, order, limits).is_err());
    }
}
