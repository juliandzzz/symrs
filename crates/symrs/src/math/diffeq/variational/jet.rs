//! Validated multi-field, symmetric jet coordinates and total derivatives.

use std::collections::BTreeMap;

use crate::{Expr, Symbol, differentiate, free_symbols, simplify_full};

use super::{VariationalError, guarded_zero, is_zero};

const JET_SEPARATOR: &str = "__jet_";

/// A formal jet space over ordered independent axes and dependent fields.
///
/// All free symbols, including those in domain guards, must be axes, fields,
/// generated jets, or declared constant parameters. Names containing
/// `__jet_` are reserved for generated jets (`q__jet_1_2`, for example).
/// Coordinates are generated on demand; the space is not truncated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JetSpace {
    axes: Vec<Symbol>,
    fields: Vec<Symbol>,
    variables: BTreeMap<Symbol, Variable>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Variable {
    Axis,
    Field(usize),
    Parameter,
}

#[derive(Clone, Debug)]
pub(in crate::math::diffeq) struct Coordinate {
    pub(in crate::math::diffeq) field: usize,
    pub(in crate::math::diffeq) orders: Vec<usize>,
    pub(in crate::math::diffeq) order: usize,
}

impl JetSpace {
    /// Declares nonempty independent axes and dependent fields.
    ///
    /// # Errors
    /// Returns an error if either list is empty or if any symbol is repeated
    /// or uses the reserved jet separator.
    pub fn new(
        axes: Vec<Symbol>,
        fields: Vec<Symbol>,
        parameters: Vec<Symbol>,
    ) -> Result<Self, VariationalError> {
        if axes.is_empty() || fields.is_empty() {
            return Err(VariationalError::EmptyJetLayout);
        }
        let mut variables = BTreeMap::new();
        for (symbol, role) in axes
            .iter()
            .cloned()
            .map(|symbol| (symbol, Variable::Axis))
            .chain(fields.iter().cloned().zip((0..).map(Variable::Field)))
            .chain(
                parameters
                    .into_iter()
                    .map(|symbol| (symbol, Variable::Parameter)),
            )
        {
            if symbol.name().contains(JET_SEPARATOR)
                || variables.insert(symbol.clone(), role).is_some()
            {
                return Err(VariationalError::InvalidLayoutSymbol(symbol));
            }
        }
        Ok(Self {
            axes,
            fields,
            variables,
        })
    }

    /// Returns the independent axes in multi-index order.
    pub fn axes(&self) -> &[Symbol] {
        &self.axes
    }

    /// Returns the dependent fields in result-vector order.
    pub fn fields(&self) -> &[Symbol] {
        &self.fields
    }

    /// Returns the symbol for the specified symmetric partial derivative of a field.
    /// A zero multi-index returns the field itself.
    ///
    /// # Errors
    /// Rejects an unknown field, a wrong multi-index dimension, or an overflowing order.
    pub fn coordinate(&self, field: &Symbol, orders: &[usize]) -> Result<Expr, VariationalError> {
        let Some(Variable::Field(field_index)) = self.variables.get(field) else {
            return Err(VariationalError::UnknownField(field.clone()));
        };
        let order = self.multi_order(orders)?;
        Ok(self.coordinate_at(*field_index, orders, order))
    }

    /// Applies the mixed total derivative `D^orders`, where the order vector
    /// has one entry for each independent axis.
    ///
    /// # Errors
    /// Rejects invalid variables and multi-indices or an overflowing jet order;
    /// propagates unsupported symbolic differentiation.
    pub fn total_derivative(
        &self,
        expression: &Expr,
        orders: &[usize],
    ) -> Result<Expr, VariationalError> {
        self.multi_order(orders)?;
        self.validate(expression, None)?;
        self.apply_derivative(expression, orders)
    }

    /// Returns the dimension of the independent space.
    pub fn dimension(&self) -> usize {
        self.axes.len()
    }

    /// Returns the number of dependent fields.
    pub fn field_count(&self) -> usize {
        self.fields.len()
    }

    pub(in crate::math::diffeq) fn validate(
        &self,
        expression: &Expr,
        maximum: Option<usize>,
    ) -> Result<(), VariationalError> {
        for symbol in expression.free_symbols_iter() {
            if let Some(coordinate) = self.resolve(symbol)?
                && let Some(maximum) = maximum
                && coordinate.order > maximum
            {
                return Err(VariationalError::JetOrder {
                    symbol: symbol.clone(),
                    order: coordinate.order,
                    maximum,
                });
            }
        }
        Ok(())
    }

    pub(super) fn is_parameter(&self, symbol: &Symbol) -> bool {
        self.variables.get(symbol) == Some(&Variable::Parameter)
    }

    pub(super) fn coordinate_at(&self, field: usize, orders: &[usize], order: usize) -> Expr {
        if order == 0 {
            return Expr::symbol(self.fields[field].name());
        }
        let suffix = orders
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("_");
        Expr::symbol(format!(
            "{}{JET_SEPARATOR}{suffix}",
            self.fields[field].name()
        ))
    }

    pub(super) fn apply_derivative(
        &self,
        expression: &Expr,
        orders: &[usize],
    ) -> Result<Expr, VariationalError> {
        let mut value = expression.clone();
        for (axis, &n) in orders.iter().enumerate() {
            for _ in 0..n {
                if is_zero(&value) {
                    return Ok(value);
                }
                value = self.total_axis(&value, axis)?;
            }
        }
        Ok(value)
    }

    pub(in crate::math::diffeq) fn total_axis(
        &self,
        expression: &Expr,
        axis: usize,
    ) -> Result<Expr, VariationalError> {
        let mut terms = vec![guarded_zero(expression)];
        for symbol in &free_symbols(expression) {
            if symbol == &self.axes[axis] {
                terms.push(differentiate(expression, symbol)?);
            } else if let Some(mut coordinate) = self.resolve(symbol)? {
                let partial = differentiate(expression, symbol)?;
                if is_zero(&partial) {
                    terms.push(partial);
                } else {
                    let next_order = coordinate
                        .order
                        .checked_add(1)
                        .ok_or(VariationalError::OrderOverflow)?;
                    coordinate.orders[axis] += 1;
                    terms.push(Expr::mul([
                        partial,
                        self.coordinate_at(coordinate.field, &coordinate.orders, next_order),
                    ]));
                }
            }
        }
        Ok(simplify_full(&Expr::add(terms), None))
    }

    pub(in crate::math::diffeq) fn resolve(
        &self,
        symbol: &Symbol,
    ) -> Result<Option<Coordinate>, VariationalError> {
        if let Some(role) = self.variables.get(symbol) {
            return Ok(match role {
                Variable::Field(field) => Some(Coordinate {
                    field: *field,
                    orders: vec![0; self.axes.len()],
                    order: 0,
                }),
                Variable::Axis | Variable::Parameter => None,
            });
        }
        let unknown = || VariationalError::UnknownVariable(symbol.clone());
        let (name, suffix) = symbol
            .name()
            .split_once(JET_SEPARATOR)
            .ok_or_else(unknown)?;
        let Some(Variable::Field(field)) = self.variables.get(name) else {
            return Err(unknown());
        };
        let orders: Vec<usize> = suffix
            .split('_')
            .map(|digits| {
                if digits.is_empty()
                    || (digits.starts_with('0') && digits.len() > 1)
                    || !digits.bytes().all(|digit| digit.is_ascii_digit())
                {
                    return Err(unknown());
                }
                digits.parse().map_err(|_| VariationalError::OrderOverflow)
            })
            .collect::<Result<_, _>>()?;
        let order = self.multi_order(&orders)?;
        if order == 0 {
            return Err(unknown());
        }
        Ok(Some(Coordinate {
            field: *field,
            orders,
            order,
        }))
    }

    fn multi_order(&self, orders: &[usize]) -> Result<usize, VariationalError> {
        if orders.len() != self.axes.len() {
            return Err(VariationalError::Dimension {
                role: "jet multi-index",
                expected: self.axes.len(),
                actual: orders.len(),
            });
        }
        orders.iter().try_fold(0_usize, |sum, &order| {
            sum.checked_add(order)
                .ok_or(VariationalError::OrderOverflow)
        })
    }
}
