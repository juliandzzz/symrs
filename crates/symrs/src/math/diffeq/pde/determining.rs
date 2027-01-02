//! Exact coefficient matching for polynomial point-symmetry ansätze.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeMap, HashMap};

use crate::math::SparseMatrixLimits;
use crate::{Expr, Polynomial, Symbol, substitute};

use super::super::coefficients::{determining_matrix, symmetry_basis};
use super::analysis::{PdeAnalysisError, normal_form, zero};
use super::jet::{FieldJetSpace, JetAxis, JetCoordinate, JetFrame, SolvedJetEquation};
use super::lie_symmetry::{JetGenerator, LiePointSymmetry};

use super::super::{
    diff_algebra::{
        self, DiffAlgebraLimits, DifferentialComponent, DifferentialRing, Ranking,
        ThomasDecomposition,
    },
    variational,
};
use crate::differentiate;

/// Equations solved simultaneously for distinct positive-order jet coordinates.
/// Tangency is tested on this explicit submanifold, without additional consequences.
#[derive(Clone, Debug)]
pub struct JetSystem<'a> {
    jet: &'a FieldJetSpace,
    residuals: Vec<Expr>,
    replacements: HashMap<Expr, Expr>,
}

impl<'a> JetSystem<'a> {
    /// Each pair is `(principal jet, right hand side)`; the right hand sides
    /// must be free of all principals.
    pub fn new(
        jet: &'a FieldJetSpace,
        equations: &[(Expr, Expr)],
    ) -> Result<Self, PdeAnalysisError> {
        if equations.is_empty() {
            return Err(PdeAnalysisError::NotSolved);
        }
        let mut replacements = HashMap::new();
        let mut residuals = Vec::new();
        for (lhs, rhs) in equations {
            symrs_core::check_cancelled()?;
            let symbol = lhs.as_symbol().ok_or(PdeAnalysisError::NotSolved)?;
            let coordinate = jet
                .layout
                .resolve(symbol)?
                .ok_or(PdeAnalysisError::NotSolved)?;
            if coordinate.order == 0
                || !lhs.domain_conditions().is_empty()
                || replacements.insert(lhs.clone(), rhs.clone()).is_some()
            {
                return Err(PdeAnalysisError::NotSolved);
            }
            if coordinate.order > jet.order() {
                return Err(PdeAnalysisError::InvalidJetOrder);
            }
            jet.layout.validate(rhs, Some(jet.order()))?;
            residuals.push(lhs - rhs);
        }
        if replacements.values().any(|rhs| {
            rhs.free_symbols_iter()
                .any(|s| replacements.contains_key(&Expr::from(s)))
        }) {
            return Err(PdeAnalysisError::NotSolved);
        }
        Ok(Self {
            jet,
            residuals,
            replacements,
        })
    }

    fn principals(&self) -> impl Iterator<Item = &Symbol> {
        self.replacements.keys().filter_map(Expr::as_symbol)
    }

    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }

    /// Exact tangency residual for each equation, in input order.
    pub fn invariance_residuals(
        &self,
        generator: &JetGenerator<'_>,
    ) -> Result<Vec<Expr>, PdeAnalysisError> {
        self.tangency(generator, |value, axis| {
            Ok(self.jet.layout.total_axis(value, axis)?)
        })
    }

    fn tangency(
        &self,
        generator: &JetGenerator<'_>,
        derivative: impl Fn(&Expr, usize) -> Result<Expr, PdeAnalysisError>,
    ) -> Result<Vec<Expr>, PdeAnalysisError> {
        if self.jet != generator.chart() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        self.residuals
            .iter()
            .map(|residual| {
                let varied = generator.prolong_with(residual, &derivative)?;
                let restricted = substitute(&varied, &self.replacements)?;
                normal_form(
                    restricted.with_conditions(
                        self.replacements
                            .values()
                            .flat_map(|rhs| rhs.domain_conditions().iter().cloned()),
                    ),
                )
            })
            .collect()
    }

    /// Extract equations for the given names `ξ¹,…,ξⁿ,η¹,…,ηᵐ` in that order.
    pub fn point_determining(
        &'a self,
        unknowns: Vec<Symbol>,
    ) -> Result<DeterminingSystem<'a>, PdeAnalysisError> {
        if unknowns.len() != self.jet.axes().len() + self.jet.fields().len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        DeterminingSystem::extract(self, unknowns, Vec::new())
    }

    /// Extract equations for a scalar contact Hamiltonian, with independent
    /// labels for the first derivatives. All first derivatives must be free.
    pub fn contact_determining(
        &'a self,
        h: Symbol,
        momenta: Vec<Symbol>,
    ) -> Result<DeterminingSystem<'a>, PdeAnalysisError> {
        if self.jet.fields().len() != 1 || momenta.len() != self.jet.axes().len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        if self.principals().any(|s| {
            self.jet
                .layout
                .resolve(s)
                .is_ok_and(|c| c.is_some_and(|c| c.order == 1))
        }) {
            return Err(PdeAnalysisError::Unsupported(
                "contact determining equations require unconstrained first jets",
            ));
        }
        DeterminingSystem::extract(self, vec![h], momenta)
    }
}

/// Linear determining equations on the independent arguments of the generator.
/// For point fields these are `(x,u)`; for contact Hamiltonians `(x,u,p)`.
/// Equations use the differential ring’s symmetric jet notation.
#[derive(Clone, Debug)]
pub struct DeterminingSystem<'a> {
    system: &'a JetSystem<'a>,
    functions: FieldJetSpace,
    arguments: Vec<Expr>,
    equations: Vec<Expr>,
}

impl<'a> DeterminingSystem<'a> {
    pub fn equations(&self) -> &[Expr] {
        &self.equations
    }
    pub fn functions(&self) -> &FieldJetSpace {
        &self.functions
    }

    /// Complete the equations over Q(arguments), retaining non-degeneracy branches.
    /// Specialize any additional symbolic constants before differential decomposition.
    pub fn decompose(
        &self,
        limits: DiffAlgebraLimits,
    ) -> Result<Vec<DifferentialComponent>, PdeAnalysisError> {
        let (ring, equations) = self.differential_system()?;
        Ok(diff_algebra::decompose(&ring, &equations, &[], limits)?)
    }

    /// Compute the full disjoint Janet/Thomas case-splitting tree (`rifsimp`) over Q(arguments).
    pub fn rifsimp(
        &self,
        limits: DiffAlgebraLimits,
    ) -> Result<ThomasDecomposition, PdeAnalysisError> {
        let (ring, equations) = self.differential_system()?;
        Ok(diff_algebra::rifsimp(&ring, &equations, &[], limits)?)
    }

    fn differential_system(&self) -> Result<(DifferentialRing, Vec<Polynomial>), PdeAnalysisError> {
        let ring = DifferentialRing::new(
            self.functions.axes().to_vec(),
            self.functions.fields().to_vec(),
            Ranking::Orderly,
        )?;
        let equations = self
            .equations
            .iter()
            .map(|e| ring.polynomial(e))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((ring, equations))
    }

    /// Solve the linear determining system in polynomials of total degree ≤ `degree`.
    /// Parameters belong to the generic rational-function coefficient field.
    /// Each resulting vector field is checked on the original equation manifold.
    pub fn polynomial_basis(
        &self,
        degree: usize,
    ) -> Result<Vec<JetGenerator<'a>>, PdeAnalysisError> {
        let monomials = monomial_basis(&self.arguments, degree)?;
        let width = monomials.len();
        let size = self
            .functions
            .fields()
            .len()
            .checked_mul(width)
            .ok_or(PdeAnalysisError::ResourceLimit)?;
        let (tagged, variables) = self.tagged_equations()?;
        let columns = (0..size).map(|i| self.column(&tagged, i / width, &monomials[i % width]));
        let limits = SparseMatrixLimits::unbounded();
        let matrix =
            determining_matrix(columns, &variables, limits, PdeAnalysisError::ResourceLimit)?;
        let kernel = matrix.nullspace_basis_with_limits(limits)?;
        let mut result = Vec::new();
        for column in 0..kernel.columns() {
            symrs_core::check_cancelled()?;
            let mut components = Vec::new();
            for part in 0..self.functions.fields().len() {
                let mut terms = Vec::new();
                for (i, monomial) in monomials.iter().enumerate() {
                    if let Some(weight) = kernel.get(part * width + i, column) {
                        terms.push(weight.to_expr()? * monomial);
                    }
                }
                components.push(Expr::add(terms));
            }
            let jet = self.system.jet;
            let generator = if self.is_contact() {
                JetGenerator::contact(jet, &components[0])?
            } else {
                let vertical = components.split_off(jet.axes().len());
                JetGenerator::point(jet, components, vertical)?
            };
            if !self
                .system
                .invariance_residuals(&generator)?
                .iter()
                .all(zero)
            {
                return Err(PdeAnalysisError::VerificationFailed(
                    "polynomial jet symmetry",
                ));
            }
            result.push(generator);
        }
        Ok(result)
    }

    fn extract(
        system: &'a JetSystem<'a>,
        unknowns: Vec<Symbol>,
        momenta: Vec<Symbol>,
    ) -> Result<Self, PdeAnalysisError> {
        let jet = system.jet;
        for name in unknowns.iter().chain(&momenta) {
            if !matches!(
                jet.layout.resolve(name),
                Err(variational::VariationalError::UnknownVariable(_))
            ) {
                return Err(PdeAnalysisError::InvalidCoordinates);
            }
        }
        let mut axes: Vec<_> = jet.axes().iter().chain(jet.fields()).cloned().collect();
        let mut arguments: Vec<_> = axes.iter().map(Expr::from).collect();
        for (i, name) in momenta.into_iter().enumerate() {
            axes.push(name);
            arguments.push(jet.coordinate(0, &jet.unit(i))?);
        }
        let functions = super::jet::JetSpace::general(axes, unknowns, jet.order())?;
        let mut determining = Self {
            system,
            functions,
            arguments,
            equations: Vec::new(),
        };
        let generator = determining.formal_generator()?;
        let residuals = system.tangency(&generator, |v, i| determining.total_axis(v, i))?;
        for residual in residuals {
            determining.split(&as_polynomial(&residual)?)?;
        }
        if determining.is_contact() {
            let labels: HashMap<_, _> = determining
                .arguments
                .iter()
                .cloned()
                .zip(determining.functions.axes().iter().map(Expr::from))
                .collect();
            for equation in &mut determining.equations {
                *equation = substitute(equation, &labels)?;
            }
        }
        Ok(determining)
    }

    fn is_contact(&self) -> bool {
        self.functions.fields().len() == 1
    }

    fn formal_generator(&self) -> Result<JetGenerator<'a>, PdeAnalysisError> {
        let jet = self.system.jet;
        let fields = self.functions.fields();
        if self.is_contact() {
            return JetGenerator::contact_from_partials(jet, &Expr::from(&fields[0]), |variable| {
                let mut orders = vec![0; self.arguments.len()];
                let i = self
                    .arguments
                    .iter()
                    .position(|v| v.as_symbol() == Some(variable))
                    .ok_or(PdeAnalysisError::InvalidCoordinates)?;
                orders[i] = 1;
                self.functions.coordinate(0, &orders)
            });
        }
        let (base, vertical) = fields.split_at(jet.axes().len());
        Ok(JetGenerator::from_components(
            jet,
            base.iter().map(Expr::from).collect(),
            vertical.iter().map(Expr::from).collect(),
            None,
        ))
    }

    // Chain rule on the pullback of a generator jet to the physical chart.
    fn total_axis(&self, value: &Expr, axis: usize) -> Result<Expr, PdeAnalysisError> {
        let jet = self.system.jet;
        let mut terms = Vec::new();
        for symbol in &crate::free_symbols(value) {
            symrs_core::check_cancelled()?;
            let partial = differentiate(value, symbol)?;
            if let Some(mut coord) = self.function_jet(symbol)? {
                for (i, argument) in self.arguments.iter().enumerate() {
                    let velocity = jet.layout.total_axis(argument, axis)?;
                    if zero(&velocity) {
                        continue;
                    }
                    coord.orders[i] += 1;
                    let next = self.functions.coordinate(coord.field, &coord.orders)?;
                    coord.orders[i] -= 1;
                    terms.push(&partial * next * velocity);
                }
            } else {
                terms.push(partial * jet.layout.total_axis(&Expr::from(symbol), axis)?);
            }
        }
        normal_form(Expr::add(terms))
    }

    fn function_jet(
        &self,
        symbol: &Symbol,
    ) -> Result<Option<variational::Coordinate>, PdeAnalysisError> {
        match self.functions.layout.resolve(symbol) {
            Ok(c) => Ok(c),
            Err(variational::VariationalError::UnknownVariable(_)) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    // Match only the free physical derivatives. Generator jets, their arguments
    // and constant parameters stay in the coefficients.
    fn split(&mut self, residual: &Polynomial) -> Result<(), PdeAnalysisError> {
        let mut groups = BTreeMap::new();
        let mut free = Vec::new();
        for s in residual.variables() {
            free.push(
                self.function_jet(s)?.is_none()
                    && !self.arguments.contains(&Expr::from(s))
                    && self.system.jet.layout.resolve(s)?.is_some(),
            );
        }
        for (powers, coefficient) in residual.terms() {
            symrs_core::check_cancelled()?;
            let mut key = Vec::new();
            let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
            for ((s, &power), &is_free) in residual.variables().iter().zip(powers).zip(&free) {
                if is_free {
                    key.push(power);
                } else if power != 0 {
                    factors.push(Expr::pow(Expr::from(s), power)?);
                }
            }
            groups
                .entry(key)
                .or_insert_with(Vec::new)
                .push(Expr::mul(factors));
        }
        self.equations.extend(groups.into_values().map(Expr::add));
        Ok(())
    }

    // Distinct tag powers keep equation rows independent when assembling the
    // sparse matrix with the same coefficient matcher as the scalar solver.
    fn tagged_equations(&self) -> Result<(Expr, Vec<Symbol>), PdeAnalysisError> {
        let mut tag = Symbol::new("_pde_row");
        while self
            .equations
            .iter()
            .chain(&self.arguments)
            .any(|e| e.contains_symbol(&tag))
            || self.functions.axes().contains(&tag)
            || self.functions.fields().contains(&tag)
        {
            symrs_core::check_cancelled()?;
            tag = Symbol::new(format!("_{}", tag.name()));
        }
        let mut terms = Vec::new();
        for (i, equation) in self.equations.iter().enumerate() {
            symrs_core::check_cancelled()?;
            terms.push(equation * Expr::pow(Expr::from(&tag), i)?);
        }
        let mut variables: Vec<_> = self
            .arguments
            .iter()
            .filter_map(|e| e.as_symbol().cloned())
            .collect();
        variables.push(tag);
        Ok((Expr::add(terms), variables))
    }

    fn column(
        &self,
        tagged: &Expr,
        field: usize,
        monomial: &Expr,
    ) -> Result<Polynomial, PdeAnalysisError> {
        symrs_core::check_cancelled()?;
        let mut replacements = HashMap::new();
        for (symbol, value) in self.functions.axes().iter().zip(&self.arguments) {
            if value.as_symbol() != Some(symbol) {
                replacements.insert(Expr::from(symbol), value.clone());
            }
        }
        for symbol in tagged.free_symbols_iter() {
            let Some(coord) = self.function_jet(symbol)? else {
                continue;
            };
            let mut value = if coord.field == field {
                monomial.clone()
            } else {
                Expr::integer(0)
            };
            for (&count, variable) in coord.orders.iter().zip(&self.arguments) {
                let variable = variable
                    .as_symbol()
                    .ok_or(PdeAnalysisError::InvalidCoordinates)?;
                for _ in 0..count {
                    if zero(&value) {
                        break;
                    }
                    value = differentiate(&value, variable)?;
                }
            }
            replacements.insert(Expr::from(symbol), value);
        }
        as_polynomial(&substitute(tagged, &replacements)?)
    }
}

/// Computes a basis of point symmetries with `xi`, `tau`, and `eta` polynomial
/// in `(x,t,u)` through total degree `degree`. The PDE must
/// be polynomial or affine in `sin(u)` and `cos(u)` with polynomial jet
/// coefficients. Other symbols are generic constant parameters, so
/// specializing them can enlarge the symmetry space.
/// Each returned generator is rechecked on its own domain.
pub fn polynomial_point_symmetries(
    equation: &SolvedJetEquation,
    degree: u8,
) -> Result<Vec<LiePointSymmetry>, PdeAnalysisError> {
    let jet = equation;
    let mut jet_symbols: Vec<_> = jet.all_symbols().cloned().collect();
    let residual = normal_form(equation.residual())?;
    let trig = TrigAtoms::in_residual(&residual, jet.coordinate(JetCoordinate::U), &jet_symbols);
    if let Some(trig) = &trig {
        jet_symbols.extend(trig.symbols.iter().cloned());
    }
    determining_polynomial(&residual, trig.as_ref())?;
    let vars = [
        Expr::symbol(jet.independent(JetAxis::X).name()),
        Expr::symbol(jet.independent(JetAxis::T).name()),
        jet.coordinate(JetCoordinate::U),
    ];
    let monomials = monomial_basis(&vars, usize::from(degree))?;
    let result = symmetry_basis(
        &monomials,
        &jet_symbols,
        SparseMatrixLimits::unbounded(),
        PdeAnalysisError::ResourceLimit,
        |[xi, tau, eta]: [Expr; 3]| LiePointSymmetry::new(xi, tau, eta),
        |generator| {
            let residual = generator.invariance_residual(equation)?;
            determining_polynomial(&residual, trig.as_ref())
        },
    )?;
    for generator in &result {
        if !generator.is_symmetry(equation)? {
            return Err(PdeAnalysisError::VerificationFailed(
                "determining-equation nullspace",
            ));
        }
    }
    Ok(result)
}

struct TrigAtoms {
    symbols: [Symbol; 2],
    replacements: HashMap<Expr, Expr>,
}

impl TrigAtoms {
    fn in_residual(expression: &Expr, value: Expr, jets: &[Symbol]) -> Option<Self> {
        let functions = ["sin", "cos"].map(|head| Expr::apply(head, [value.clone()]));
        let mut present = false;
        expression.visit_unique(|node| present |= functions.contains(node));
        if !present {
            return None;
        }
        let symbols = ["_pde_sin", "_pde_cos"].map(|name| {
            let mut symbol = Symbol::new(name);
            while expression.contains_symbol(&symbol) || jets.contains(&symbol) {
                symbol = Symbol::new(format!("_{}", symbol.name()));
            }
            symbol
        });
        let replacements = functions
            .into_iter()
            .zip(symbols.iter().map(|symbol| Expr::symbol(symbol.name())))
            .collect();
        Some(Self {
            symbols,
            replacements,
        })
    }
}

fn determining_polynomial(
    expression: &Expr,
    trig: Option<&TrigAtoms>,
) -> Result<Polynomial, PdeAnalysisError> {
    let Some(trig) = trig else {
        return as_polynomial(expression);
    };
    let polynomial = as_polynomial(&substitute(expression, &trig.replacements)?)?;
    let indices: Vec<_> = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter_map(|(i, symbol)| trig.symbols.contains(symbol).then_some(i))
        .collect();
    // 1, sin(u), cos(u) are independent over polynomials in the jets and u.
    // Higher powers do not have this property (e.g. sin(u)^2 + cos(u)^2 = 1).
    if polynomial
        .terms()
        .any(|(powers, _)| indices.iter().map(|&i| u64::from(powers[i])).sum::<u64>() > 1)
    {
        return Err(PdeAnalysisError::Unsupported(
            "determining residuals must be affine in sin(u), cos(u)",
        ));
    }
    Ok(polynomial)
}

fn as_polynomial(expression: &Expr) -> Result<Polynomial, PdeAnalysisError> {
    Polynomial::from_expr(expression).map_err(|error| match error {
        crate::PolynomialError::DomainRestricted
        | crate::PolynomialError::UnsupportedExpression(_) => PdeAnalysisError::Unsupported(
            "determining equations require an unguarded polynomial or supported trigonometric PDE",
        ),
        _ => PdeAnalysisError::Polynomial(error),
    })
}

fn monomial_basis(variables: &[Expr], degree: usize) -> Result<Vec<Expr>, PdeAnalysisError> {
    let mut monomials = vec![Expr::integer(1)];
    let mut frontier = vec![0];
    for _ in 0..degree {
        let start = monomials.len() - frontier.len();
        let mut next = Vec::new();
        for (i, lower) in frontier.into_iter().enumerate() {
            for (j, x) in variables.iter().enumerate().skip(lower) {
                symrs_core::check_cancelled()?;
                monomials.push(&monomials[start + i] * x);
                next.push(j);
            }
        }
        frontier = next;
    }
    Ok(monomials)
}
