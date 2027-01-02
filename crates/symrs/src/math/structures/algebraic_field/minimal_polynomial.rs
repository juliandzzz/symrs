//! Elimination and branch certification for real algebraic expressions.

use std::collections::{BTreeMap, HashMap, HashSet};

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::ball::{self, BallEvalLimits};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationOutcome, factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::{
    BinaryPrecision, CompactPoly, EliminationError, GroebnerBasis, GroebnerBasisError,
    RationalFunctionError, resultant,
};
use symrs_core::check_cancelled;

use crate::math::special::orthogonal_polynomials::{
    OrthogonalPolynomialError, chebyshev_t_polynomial,
};
use crate::{ExactConstant, Expr, ExprView, Polynomial, RationalFunction, Symbol};

/// Failures are explicit: an annihilator alone need not be minimal.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MinimalPolynomialError {
    #[error("the polynomial variable {0} occurs in the input")]
    VariableConflict(Symbol),
    #[error(
        "expected rational arithmetic, real radicals or sines/cosines of rational multiples of pi"
    )]
    UnsupportedExpression,
    #[error("radical or angle degree exceeds polynomial representation")]
    DegreeOverflow,
    #[error("could not certify a unique irreducible factor for the specified branch")]
    UncertifiedBranch,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] crate::PolynomialError),
    #[error(transparent)]
    Chebyshev(#[from] OrthogonalPolynomialError),
    #[error(transparent)]
    Elimination(#[from] EliminationError),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error(transparent)]
    Reduction(#[from] GroebnerBasisError),
    #[error(transparent)]
    Enclosure(#[from] ball::Error),
}

use MinimalPolynomialError as Error;
type Result<T> = std::result::Result<T, Error>;

/// Primitive integer minimal polynomial in `var`, with the other symbols
/// treated as independent parameters. The leading coefficient in `var` has
/// positive lexicographic leading term. This is a generic field identity:
/// it neither extends the input's domain nor promises minimality at specializations.
///
/// Supports rational operations, real rational powers, and sine and cosine
/// at rational multiples of π. Numeric factors are separated by certified
/// intervals; symbolic factors must vanish modulo the defining equations.
///
/// # Errors
/// Rejects a variable occurring in the input, unsupported expressions, and
/// ambiguous branches (e.g. a sign choice requiring parameter inequalities).
pub fn expr_minimal_polynomial(expr: &Expr, var: &Symbol) -> Result<Expr> {
    check_cancelled()?;
    Tower::new(expr, var)?.eliminate(expr, var)
}

fn primitive(polynomial: &Polynomial, var: &Symbol) -> Result<Expr> {
    let axis = polynomial
        .variables()
        .binary_search(var)
        .map_err(|_| Error::UncertifiedBranch)?;
    let (_, coefficient) = polynomial
        .terms()
        .max_by_key(|(powers, _)| powers[axis])
        .ok_or(Error::UncertifiedBranch)?;
    let expression = CompactPoly::from_polynomial(polynomial)
        .0
        .primitive_part()
        .to_expr();
    Ok(if coefficient.is_negative() {
        -expression
    } else {
        expression
    })
}

fn irreducible_factors(polynomial: &Polynomial, var: &Symbol) -> Result<Vec<Polynomial>> {
    let outcome = factor_multivariate_polynomial_with_limits(
        polynomial,
        MultivariateFactorizationLimits::unbounded(),
    )?;
    let MultivariateFactorizationOutcome::Complete(factorization) = outcome else {
        return Err(Error::UncertifiedBranch);
    };
    Ok(factorization
        .factors()
        .iter()
        .map(|factor| factor.polynomial())
        .filter(|p| p.variables().contains(var))
        .cloned()
        .collect())
}

// Elimination proves that some factor vanishes. A zero-containing interval
// only identifies it once all other distinct factors have been excluded.
fn numeric_factor<'a>(
    expr: &Expr,
    var: &Symbol,
    factors: &'a [Polynomial],
) -> Result<&'a Polynomial> {
    let mut bits = 64;
    let limits = BallEvalLimits::unbounded();
    loop {
        check_cancelled()?;
        let precision = BinaryPrecision::new(bits).map_err(|_| Error::UncertifiedBranch)?;
        let value = ball::evaluate_expr(expr, precision, &BTreeMap::new(), limits)?;
        let bindings = BTreeMap::from([(var.clone(), value)]);
        let mut candidates = Vec::new();
        for factor in factors {
            if ball::evaluate_polynomial(factor, precision, &bindings, limits)?.contains_zero() {
                candidates.push(factor);
            }
        }
        match candidates.as_slice() {
            [factor] => return Ok(factor),
            [] => return Err(Error::UncertifiedBranch),
            _ => bits *= 2,
        }
    }
}

#[derive(Default)]
struct Tower {
    occupied: HashSet<Symbol>,
    orders: HashMap<Expr, BigInt>,
    roots: HashMap<Expr, Expr>,
    // Every right-hand side depends only on earlier generators.
    relations: Vec<(Symbol, Polynomial)>,
}

impl Tower {
    fn new(expr: &Expr, var: &Symbol) -> Result<Self> {
        let mut tower = Self::default();
        tower.occupied.insert(var.clone());
        // All powers of one base must use a common generator. Independent
        // equations for fourth and square roots would permit spurious signs.
        for node in expr.subexprs() {
            check_cancelled()?;
            let (base, order) = match node.view() {
                ExprView::Symbol(symbol) => {
                    if symbol == var {
                        return Err(Error::VariableConflict(var.clone()));
                    }
                    tower.occupied.insert(symbol.clone());
                    continue;
                }
                ExprView::RationalPow { base, exponent } => (base, exponent.denom().clone()),
                ExprView::Function {
                    function,
                    args: [base],
                } if function.name() == "sqrt" => (base, BigInt::from(2)),
                _ => continue,
            };
            tower
                .orders
                .entry(base.clone())
                .and_modify(|d| *d = d.lcm(&order))
                .or_insert(order);
        }
        Ok(tower)
    }

    fn eliminate(&mut self, expr: &Expr, var: &Symbol) -> Result<Expr> {
        let numeric = self.occupied.len() == 1;
        let value = RationalFunction::from_expr_algebraic(&self.lower(expr)?)?;
        let equation = RationalFunction::variable(var.clone()).sub(&value)?;
        let mut polynomial = equation.numerator().clone();
        if self.relations.is_empty() {
            return primitive(&polynomial, var);
        }
        for (symbol, relation) in self.relations.iter().rev() {
            if polynomial.variables().contains(symbol) {
                polynomial = resultant(&polynomial, relation, symbol)?;
            }
        }
        let factors = irreducible_factors(&polynomial, var)?;
        let selected = if numeric {
            numeric_factor(expr, var, &factors)?
        } else {
            self.verify_factor(value, var, &factors)?
        };
        primitive(selected, var)
    }

    fn lower(&mut self, expr: &Expr) -> Result<Expr> {
        check_cancelled()?;
        match expr.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expr.clone()),
            ExprView::Add(terms) => Ok(Expr::add(
                terms
                    .iter()
                    .map(|term| self.lower(term))
                    .collect::<Result<Vec<_>>>()?,
            )),
            ExprView::Mul(terms) => Ok(Expr::mul(
                terms
                    .iter()
                    .map(|term| self.lower(term))
                    .collect::<Result<Vec<_>>>()?,
            )),
            ExprView::Pow { base, exponent } => Ok(Expr::pow(self.lower(base)?, exponent.clone())?),
            ExprView::RationalPow { base, exponent } => {
                let root = self.radical(base, exponent.denom())?;
                Ok(Expr::pow(root, exponent.numer().clone())?)
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sqrt", [base]) => self.radical(base, &2.into()),
                (name @ ("cos" | "sin"), [angle]) => self.trig(expr, name, angle),
                _ => Err(Error::UnsupportedExpression),
            },
        }
    }

    fn fresh(&mut self) -> Symbol {
        let mut index = self.occupied.len();
        loop {
            let symbol = Symbol::new(format!("__minpoly{index}"));
            if self.occupied.insert(symbol.clone()) {
                return symbol;
            }
            index += 1;
        }
    }

    fn radical(&mut self, base: &Expr, degree: &BigInt) -> Result<Expr> {
        let order = self.orders[base].to_u32().ok_or(Error::DegreeOverflow)?;
        let exponent = BigInt::from(order) / degree;
        if let Some(root) = self.roots.get(base) {
            return Ok(Expr::pow(root.clone(), exponent)?);
        }
        let rhs = self.lower(base)?;
        let symbol = self.fresh();
        let root = Expr::from(&symbol);
        let equation =
            RationalFunction::from_expr_algebraic(&(Expr::pow(root.clone(), order)? - rhs))?;
        self.relations.push((symbol, equation.numerator().clone()));
        self.roots.insert(base.clone(), root.clone());
        Ok(Expr::pow(root, exponent)?)
    }

    fn trig(&mut self, expr: &Expr, name: &str, angle: &Expr) -> Result<Expr> {
        let pi = Expr::exact_constant(ExactConstant::Pi);
        let mut multiple = match angle.view() {
            _ if angle == &pi => BigRational::one(),
            ExprView::Mul([q, constant]) if constant == &pi => q
                .as_rational()
                .cloned()
                .ok_or(Error::UnsupportedExpression)?,
            _ => return Err(Error::UnsupportedExpression),
        };
        if name == "sin" {
            multiple = BigRational::new(1.into(), 2.into()) - multiple;
        }
        // T_q(cos(pπ/q)) = (-1)^p. Select the actual factor before
        // adjoining it, so mixed symbolic expressions retain this branch.
        let symbol = self.fresh();
        let degree = multiple.denom().to_u32().ok_or(Error::DegreeOverflow)?;
        let sign = if multiple.numer().bit(0) { -1 } else { 1 };
        let polynomial =
            Polynomial::from_expr(&(chebyshev_t_polynomial(degree as usize, &symbol)? - sign))?;
        let factors = irreducible_factors(&polynomial, &symbol)?;
        let relation = numeric_factor(expr, &symbol, &factors)?;
        self.relations.push((symbol.clone(), relation.clone()));
        Ok(Expr::symbol(symbol.name()))
    }

    fn verify_factor<'a>(
        &self,
        value: RationalFunction,
        var: &Symbol,
        factors: &'a [Polynomial],
    ) -> Result<&'a Polynomial> {
        let basis = GroebnerBasis::compute_grevlex(self.relations.iter().map(|(_, p)| p.clone()))?;
        let substitution = HashMap::from([(var.clone(), value)]);
        let mut selected = None;
        for factor in factors {
            check_cancelled()?;
            let residual =
                RationalFunction::from_polynomial(factor.clone()).substitute(&substitution)?;
            if basis.contains(residual.numerator())? && selected.replace(factor).is_some() {
                return Err(Error::UncertifiedBranch);
            }
        }
        selected.ok_or(Error::UncertifiedBranch)
    }
}
