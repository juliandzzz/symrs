//! Jet coordinates, total derivatives, and explicit equation reduction.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeSet, HashMap};

use num_traits::{Signed, Zero};

use crate::{Expr, Symbol, differentiate, free_symbols, substitute};

use super::super::variational;
use super::analysis::{PdeAnalysisError, neg, normal_form, zero};

/// The two independent directions of a scalar jet space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JetAxis {
    X,
    T,
}

/// A dependent coordinate or a symmetric mixed partial derivative.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JetCoordinate {
    U,
    Ux,
    Ut,
    Uxx,
    Uxt,
    Utt,
    Uxxx,
    Uxxt,
    Uxtt,
    Uttt,
}

/// A finite jet chart. The default layout preserves the two-axis scalar names;
/// [`JetSpace::general`] uses the same symmetric coordinates as differential algebra.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JetSpace<Layout = ScalarJets> {
    pub(super) layout: Layout,
    order: usize,
}

/// Named scalar coordinates used by the two-variable equation interface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScalarJets {
    independent: [Symbol; 2],
    dependent: [Symbol; 10],
}

/// Arbitrary-dimensional, multi-field jets generated on demand.
pub type FieldJetSpace = JetSpace<variational::JetSpace>;

impl JetSpace {
    /// Constructs a chart with no constant parameters. Unlike the scalar shorthand,
    /// every symbol occurring in a field expression must be declared.
    pub fn general(
        axes: Vec<Symbol>,
        fields: Vec<Symbol>,
        order: usize,
    ) -> Result<FieldJetSpace, PdeAnalysisError> {
        FieldJetSpace::with_parameters(axes, fields, order, Vec::new())
    }
}

impl FieldJetSpace {
    /// Declares constants annihilated by every total derivative.
    pub fn with_parameters(
        axes: Vec<Symbol>,
        fields: Vec<Symbol>,
        order: usize,
        parameters: Vec<Symbol>,
    ) -> Result<Self, PdeAnalysisError> {
        let layout = variational::JetSpace::new(axes, fields, parameters)?;
        Ok(Self { layout, order })
    }

    pub fn axes(&self) -> &[Symbol] {
        self.layout.axes()
    }
    pub fn fields(&self) -> &[Symbol] {
        self.layout.fields()
    }
    pub fn order(&self) -> usize {
        self.order
    }

    /// Evaluates a symmetric coordinate by field index and per-axis derivative counts.
    pub fn coordinate(&self, field: usize, orders: &[usize]) -> Result<Expr, PdeAnalysisError> {
        let field = self
            .fields()
            .get(field)
            .ok_or(PdeAnalysisError::InvalidCoordinates)?;
        if self.multi_order(orders)? > self.order {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        Ok(self.layout.coordinate(field, orders)?)
    }

    /// Applies a mixed total derivative, rejecting expressions outside the chart
    /// rather than dropping the highest derivatives.
    pub fn total_derivative(
        &self,
        expression: &Expr,
        orders: &[usize],
    ) -> Result<Expr, PdeAnalysisError> {
        let order = self.multi_order(orders)?;
        let maximum = self
            .order
            .checked_sub(order)
            .ok_or(PdeAnalysisError::InvalidJetOrder)?;
        self.layout.validate(expression, Some(maximum))?;
        let mut result = expression.clone();
        for (axis, &count) in orders.iter().enumerate() {
            for _ in 0..count {
                symrs_core::check_cancelled()?;
                if zero(&result) {
                    return Ok(result);
                }
                result = self.layout.total_axis(&result, axis)?;
            }
        }
        Ok(result)
    }

    /// Contracts a current in axis order using free, not on-shell, derivatives.
    pub fn divergence(&self, components: &[Expr]) -> Result<Expr, PdeAnalysisError> {
        if components.len() != self.axes().len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut terms = Vec::with_capacity(components.len());
        for (axis, component) in components.iter().enumerate() {
            terms.push(self.total_derivative(component, &self.unit(axis))?);
        }
        normal_form(Expr::add(terms))
    }

    pub(super) fn unit(&self, axis: usize) -> Vec<usize> {
        let mut orders = vec![0; self.axes().len()];
        orders[axis] = 1;
        orders
    }

    fn multi_order(&self, orders: &[usize]) -> Result<usize, PdeAnalysisError> {
        if orders.len() != self.axes().len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        orders.iter().try_fold(0usize, |n, &m| {
            n.checked_add(m).ok_or(PdeAnalysisError::InvalidJetOrder)
        })
    }
}

/// Type of the real second-order principal form at the requested point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SecondOrderPdeType {
    Elliptic,
    Parabolic,
    Hyperbolic,
    /// The entire second-order principal form vanishes.
    Degenerate,
    /// The symbolic coefficients do not determine one type.
    Undetermined,
}

/// An explicit PDE `principal = rhs` of order one or two.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SolvedJetEquation {
    jet: JetSpace,
    principal: JetCoordinate,
    rhs: Expr,
    rhs_order: u8,
}

impl JetSpace {
    /// Constructs jet coordinates named `u_x`, `u_t`, ..., `u_ttt`, using the
    /// actual name of the supplied dependent variable in place of `u`. These
    /// derivative names are reserved and cannot coincide with `x` or `t`.
    pub fn new(x: Symbol, t: Symbol, u: Symbol) -> Result<Self, PdeAnalysisError> {
        let dependent = COORDINATES.map(|coordinate| {
            if coordinate == JetCoordinate::U {
                u.clone()
            } else {
                Symbol::new(format!("{}_{}", u.name(), coordinate.suffix()))
            }
        });
        let independent = [x, t];
        if independent
            .iter()
            .chain(&dependent)
            .collect::<BTreeSet<_>>()
            .len()
            != 12
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        Ok(Self {
            layout: ScalarJets {
                independent,
                dependent,
            },
            order: 3,
        })
    }

    /// Returns the independent symbol for an axis.
    pub fn independent(&self, axis: JetAxis) -> &Symbol {
        &self.layout.independent[axis as usize]
    }

    /// Returns the formal symbol for a dependent jet coordinate.
    pub fn coordinate_symbol(&self, coordinate: JetCoordinate) -> &Symbol {
        &self.layout.dependent[coordinate as usize]
    }

    /// Returns the exact expression representing a formal jet coordinate.
    pub fn coordinate(&self, coordinate: JetCoordinate) -> Expr {
        Expr::symbol(self.coordinate_symbol(coordinate).name())
    }

    /// Calculates `D_x` or `D_t`. An input of order two can produce
    /// an output of order three; inputs containing order-three jets are rejected.
    pub fn total_derivative(
        &self,
        expression: &Expr,
        axis: JetAxis,
    ) -> Result<Expr, PdeAnalysisError> {
        JetFrame::total_derivative(self, expression, axis)
    }
}

pub(super) trait JetFrame {
    fn independent(&self, axis: JetAxis) -> &Symbol;
    fn coordinate_symbol(&self, coordinate: JetCoordinate) -> &Symbol;

    fn coordinate(&self, coordinate: JetCoordinate) -> Expr {
        Expr::symbol(self.coordinate_symbol(coordinate).name())
    }

    fn total_derivative(&self, expression: &Expr, axis: JetAxis) -> Result<Expr, PdeAnalysisError> {
        let symbols = self.validate_order(expression, 2)?;
        let mut terms = vec![differentiate(expression, self.independent(axis))?];
        for coordinate in coordinates_through(2) {
            let symbol = self.coordinate_symbol(coordinate);
            if symbols.contains(symbol) {
                terms.push(Expr::mul([
                    self.coordinate(coordinate.next(axis)),
                    differentiate(expression, symbol)?,
                ]));
            }
        }
        let result = Expr::add(terms);
        symrs_core::check_cancelled()?;
        Ok(result)
    }

    fn validate_order(
        &self,
        expression: &Expr,
        max_order: u8,
    ) -> Result<BTreeSet<Symbol>, PdeAnalysisError> {
        symrs_core::check_cancelled()?;
        let symbols = free_symbols(expression);
        if COORDINATES
            .into_iter()
            .any(|c| c.order() > max_order && symbols.contains(self.coordinate_symbol(c)))
        {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        Ok(symbols)
    }

    fn all_symbols(&self) -> impl Iterator<Item = &Symbol> {
        [JetAxis::X, JetAxis::T]
            .into_iter()
            .map(|axis| self.independent(axis))
            .chain(COORDINATES.into_iter().map(|c| self.coordinate_symbol(c)))
    }
}

impl JetFrame for JetSpace {
    fn independent(&self, axis: JetAxis) -> &Symbol {
        self.independent(axis)
    }
    fn coordinate_symbol(&self, coordinate: JetCoordinate) -> &Symbol {
        self.coordinate_symbol(coordinate)
    }
}

impl JetFrame for SolvedJetEquation {
    fn independent(&self, axis: JetAxis) -> &Symbol {
        self.jet.independent(axis)
    }
    fn coordinate_symbol(&self, coordinate: JetCoordinate) -> &Symbol {
        self.jet.coordinate_symbol(coordinate)
    }
}

impl SolvedJetEquation {
    /// Builds an equation solved for a positive-order principal derivative.
    /// The right-hand side must not contain that derivative or jets above order two.
    pub fn new(
        jet: JetSpace,
        principal: JetCoordinate,
        rhs: Expr,
    ) -> Result<Self, PdeAnalysisError> {
        if !(1..=2).contains(&principal.order()) {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        let symbols = jet.validate_order(&rhs, 2)?;
        if symbols.contains(jet.coordinate_symbol(principal)) {
            return Err(PdeAnalysisError::NotSolved);
        }
        let rhs_order = coordinates_through(2)
            .filter(|&c| symbols.contains(jet.coordinate_symbol(c)))
            .map(JetCoordinate::order)
            .max()
            .unwrap_or(0);
        Ok(Self {
            jet,
            principal,
            rhs,
            rhs_order,
        })
    }

    /// Returns the highest derivative order in the PDE.
    pub fn order(&self) -> u8 {
        self.principal.order().max(self.rhs_order)
    }

    /// Returns the left-minus-right PDE residual on free jets.
    pub fn residual(&self) -> Expr {
        Expr::add([self.jet.coordinate(self.principal), neg(self.rhs.clone())])
    }

    /// Computes `B^2 - A*C` for `A*u_xx + 2*B*u_xt + C*u_tt` and its type.
    /// Optionally substitutes a point `(x,t)` before testing the sign. Use the
    /// returned discriminant to split symbolic regions when its sign is unknown.
    pub fn classify_second_order(
        &self,
        at: Option<[&Expr; 2]>,
    ) -> Result<(SecondOrderPdeType, Expr), PdeAnalysisError> {
        use SecondOrderPdeType::*;
        if self.order() != 2 {
            return Err(PdeAnalysisError::Unsupported(
                "classification requires a second-order PDE",
            ));
        }
        let mut replacements = HashMap::new();
        if let Some(point) = at {
            symrs_core::check_cancelled()?;
            let coordinates = [JetAxis::X, JetAxis::T].map(|axis| self.independent(axis));
            replacements.extend(
                coordinates
                    .into_iter()
                    .zip(point)
                    .map(|(coordinate, value)| (Expr::symbol(coordinate.name()), value.clone())),
            );
        }
        let residual = normal_form(self.residual())?;
        let second_jets = [JetCoordinate::Uxx, JetCoordinate::Uxt, JetCoordinate::Utt]
            .map(|coordinate| self.jet.coordinate_symbol(coordinate));
        let coefficient = |symbol| -> Result<Expr, PdeAnalysisError> {
            let coefficient = normal_form(differentiate(&residual, symbol)?)?;
            if second_jets
                .iter()
                .any(|jet| coefficient.contains_symbol(jet))
            {
                return Err(PdeAnalysisError::Unsupported(
                    "nonlinear second-order principal part",
                ));
            }
            normal_form(substitute(&coefficient, &replacements)?)
        };
        let [a, mixed, c] = [
            coefficient(second_jets[0])?,
            coefficient(second_jets[1])?,
            coefficient(second_jets[2])?,
        ];
        let degenerate = [&a, &mixed, &c].into_iter().all(zero);
        let has_nonzero_coefficient = [&a, &mixed, &c].into_iter().any(|value| {
            value
                .as_rational()
                .is_some_and(|rational| !rational.is_zero())
        });
        let b = Expr::mul([Expr::rational(1, 2)?, mixed]);
        let discriminant = normal_form(Expr::add([Expr::pow(b, 2)?, neg(Expr::mul([a, c]))]))?;
        let kind = match discriminant.as_rational() {
            Some(sign) if sign.is_positive() => Hyperbolic,
            Some(sign) if sign.is_negative() => Elliptic,
            Some(_) if degenerate => Degenerate,
            Some(_) if has_nonzero_coefficient => Parabolic,
            _ => Undetermined,
        };
        Ok((kind, discriminant))
    }

    /// Restricts to the explicit hypersurface in the PDE's jet space,
    /// without imposing differential consequences.
    pub fn restrict(&self, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.jet.validate_order(expression, self.order())?;
        let map = HashMap::from([(self.jet.coordinate(self.principal), self.rhs.clone())]);
        Ok(normal_form(substitute(expression, &map)?)?
            .with_conditions(self.rhs.domain_conditions().iter().cloned()))
    }

    /// Reduces on the equation and, through order three, its differential
    /// consequences. Implicit dependencies among prolonged equations are
    /// rejected rather than being treated as independent free jets.
    pub fn reduce(&self, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        symrs_core::check_cancelled()?;
        let symbols = free_symbols(expression);
        let Some(max_order) = COORDINATES
            .into_iter()
            .filter(|c| {
                c.difference(self.principal).is_some()
                    && symbols.contains(self.jet.coordinate_symbol(*c))
            })
            .map(JetCoordinate::order)
            .max()
        else {
            return normal_form(
                expression
                    .clone()
                    .with_conditions(self.rhs.domain_conditions().iter().cloned()),
            );
        };

        let mut consequences =
            self.differential_consequences(if max_order > self.principal.order() {
                3
            } else {
                max_order
            })?;
        let mut replacements = HashMap::new();
        while !consequences.is_empty() {
            let previous = consequences.len();
            for (coordinate, rhs) in std::mem::take(&mut consequences) {
                let value = normal_form(substitute(&rhs, &replacements)?)?;
                if self.contains_principal_family(&value) {
                    consequences.push((coordinate, value));
                } else {
                    replacements.insert(self.jet.coordinate(coordinate), value);
                }
            }
            if consequences.len() == previous {
                break;
            }
        }
        let mut reduced = normal_form(substitute(expression, &replacements)?)?;
        if self.contains_principal_family(&reduced) {
            return Err(PdeAnalysisError::Unsupported(
                "implicit differential consequences",
            ));
        }
        if let Some(rhs) = replacements.get(&self.jet.coordinate(self.principal)) {
            reduced = reduced.with_conditions(rhs.domain_conditions().iter().cloned());
        }
        Ok(reduced)
    }

    /// Computes `D_t density + D_x flux` on the equation and its differential
    /// consequences. An exact zero value certifies conservation on this domain.
    pub fn conservation_residual(
        &self,
        density: &Expr,
        flux: &Expr,
    ) -> Result<Expr, PdeAnalysisError> {
        let divergence = Expr::add([
            self.jet.total_derivative(density, JetAxis::T)?,
            self.jet.total_derivative(flux, JetAxis::X)?,
        ]);
        self.reduce(&divergence)
    }

    fn differential_consequences(
        &self,
        max_order: u8,
    ) -> Result<Vec<(JetCoordinate, Expr)>, PdeAnalysisError> {
        let mut equations = Vec::new();
        for coordinate in coordinates_through(max_order) {
            if let Some([dx, dt]) = coordinate.difference(self.principal) {
                if self.rhs_order + dx + dt > 3 {
                    continue;
                }
                let mut rhs = self.rhs.clone();
                for (axis, count) in [(JetAxis::X, dx), (JetAxis::T, dt)] {
                    for _ in 0..count {
                        rhs = self.jet.total_derivative(&rhs, axis)?;
                    }
                }
                equations.push((coordinate, rhs));
            }
        }
        Ok(equations)
    }

    fn contains_principal_family(&self, expression: &Expr) -> bool {
        expression.free_symbols_iter().any(|symbol| {
            COORDINATES.into_iter().any(|c| {
                c.difference(self.principal).is_some() && self.jet.coordinate_symbol(c) == symbol
            })
        })
    }
}

const COORDINATES: [JetCoordinate; 10] = {
    use JetCoordinate::*;
    [U, Ux, Ut, Uxx, Uxt, Utt, Uxxx, Uxxt, Uxtt, Uttt]
};

pub(super) fn coordinates_through(order: u8) -> impl Iterator<Item = JetCoordinate> {
    COORDINATES
        .into_iter()
        .take_while(move |c| c.order() <= order)
}

impl JetCoordinate {
    /// The total derivative order.
    pub fn order(self) -> u8 {
        self.powers().iter().sum()
    }

    fn difference(self, base: Self) -> Option<[u8; 2]> {
        let [x, t] = self.powers();
        let [base_x, base_t] = base.powers();
        Some([x.checked_sub(base_x)?, t.checked_sub(base_t)?])
    }

    fn next(self, axis: JetAxis) -> Self {
        let mut powers = self.powers();
        powers[axis as usize] += 1;
        COORDINATES
            .into_iter()
            .find(|c| c.powers() == powers)
            .expect("total derivatives take input jets through order two")
    }

    fn suffix(self) -> &'static str {
        ["", "x", "t", "xx", "xt", "tt", "xxx", "xxt", "xtt", "ttt"][self as usize]
    }

    fn powers(self) -> [u8; 2] {
        [
            [0, 0],
            [1, 0],
            [0, 1],
            [2, 0],
            [1, 1],
            [0, 2],
            [3, 0],
            [2, 1],
            [1, 2],
            [0, 3],
        ][self as usize]
    }
}
