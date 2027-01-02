//! Typed abstract index spaces and the dimension context used for contractions.
//!
//! Indices are purely symbolic labels: an [`Index`] records which space it lives
//! in, its label, and whether it is an upper or lower index. Actual dimensions are
//! supplied by [`Dimensions`] so the same index algebra works for symbolic `d`,
//! fixed four dimensions, and symbolic `N_c`.

use std::fmt;

use symrs_core::{Expr, Symbol};

/// An index-space dimension, represented as an exact scalar expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Dimension(Expr);

impl Dimension {
    /// Creates a symbolic dimension such as `d` or `Nc`.
    pub fn symbolic(name: impl AsRef<str>) -> Self {
        Self(Expr::symbol(name))
    }

    /// Creates an exact integer dimension.
    pub fn exact(value: u32) -> Self {
        Self(Expr::integer(value))
    }

    /// Creates a formal dimension expression, such as `4 - 2*eps`.
    pub fn from_expr(expression: Expr) -> Self {
        Self(expression)
    }

    /// Returns the dimension as an exact expression.
    pub fn expr(&self) -> &Expr {
        &self.0
    }

    /// Returns the squared dimension.
    pub fn squared(&self) -> Self {
        Self(Expr::mul([self.0.clone(), self.0.clone()]))
    }

    /// Returns the dimension minus one.
    pub fn minus_one(&self) -> Self {
        Self(Expr::add([self.0.clone(), Expr::integer(-1)]))
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The index spaces tracked by the HEP algebra.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IndexSpace {
    /// The `d`-dimensional Lorentz vector space.
    Lorentz,
    /// The four-dimensional Dirac spinor space (trace convention `Tr(1) = 4`).
    Spinor,
    /// The fundamental representation of `SU(N_c)`.
    ColorFund,
    /// The adjoint representation of `SU(N_c)` (dimension `N_c^2 - 1`).
    ColorAdj,
    /// The physical four-dimensional Lorentz subspace.
    Lorentz4,
    /// The evanescent Lorentz subspace of dimension `d - 4`.
    LorentzEps,
}

impl fmt::Display for IndexSpace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.name())
    }
}

impl IndexSpace {
    /// Returns a short human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Lorentz => "lorentz",
            Self::Spinor => "spinor",
            Self::ColorFund => "fundamental",
            Self::ColorAdj => "adjoint",
            Self::Lorentz4 => "lorentz4",
            Self::LorentzEps => "lorentz_eps",
        }
    }

    /// Returns whether this space is a color representation.
    pub fn is_color(self) -> bool {
        matches!(self, Self::ColorFund | Self::ColorAdj)
    }

    /// Returns whether this is the full Lorentz space or one of its subspaces.
    pub fn is_lorentz(self) -> bool {
        matches!(self, Self::Lorentz | Self::Lorentz4 | Self::LorentzEps)
    }

    pub(crate) fn intersection(self, other: Self) -> Option<Self> {
        match (self, other) {
            (left, right) if left == right => Some(left),
            (Self::Lorentz, space) | (space, Self::Lorentz) if space.is_lorentz() => Some(space),
            _ => None,
        }
    }
}

/// Dimensions used to evaluate traces of Kronecker deltas.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Dimensions {
    lorentz: Dimension,
    color_fund: Dimension,
}

impl Dimensions {
    /// Creates a dimension context from the Lorentz and fundamental color dimensions.
    pub fn new(lorentz: Dimension, color_fund: Dimension) -> Self {
        Self {
            lorentz,
            color_fund,
        }
    }

    /// Symbolic dimensions `d` and `Nc`.
    pub fn symbolic() -> Self {
        Self::new(Dimension::symbolic("d"), Dimension::symbolic("Nc"))
    }

    /// Symbolic `Nc` but exactly four Lorentz dimensions.
    pub fn four_dimensional() -> Self {
        Self::new(Dimension::exact(4), Dimension::symbolic("Nc"))
    }

    /// Returns the Lorentz dimension.
    pub fn lorentz(&self) -> &Dimension {
        &self.lorentz
    }

    /// Returns the fundamental color dimension.
    pub fn color_fund(&self) -> &Dimension {
        &self.color_fund
    }

    /// Returns the dimension of an index space.
    pub fn dimension(&self, space: IndexSpace) -> Expr {
        match space {
            IndexSpace::Lorentz => self.lorentz.expr().clone(),
            IndexSpace::Lorentz4 => Expr::integer(4),
            IndexSpace::LorentzEps => Expr::add([self.lorentz.expr().clone(), Expr::integer(-4)]),
            IndexSpace::Spinor => Expr::integer(4),
            IndexSpace::ColorFund => self.color_fund.expr().clone(),
            IndexSpace::ColorAdj => {
                let square = Expr::mul([
                    self.color_fund.expr().clone(),
                    self.color_fund.expr().clone(),
                ]);
                Expr::add([square, Expr::integer(-1)])
            }
        }
    }
}

impl Default for Dimensions {
    fn default() -> Self {
        Self::symbolic()
    }
}

/// Whether an index is raised or lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IndexPosition {
    /// A contravariant (upper) index.
    Upper,
    /// A covariant (lower) index.
    Lower,
}

impl IndexPosition {
    /// Returns the opposite position.
    pub fn flipped(self) -> Self {
        match self {
            Self::Upper => Self::Lower,
            Self::Lower => Self::Upper,
        }
    }
}

/// A typed abstract index.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Index {
    space: IndexSpace,
    label: Symbol,
    position: IndexPosition,
}

impl Index {
    /// Creates an index from its space, label, and position.
    pub fn new(space: IndexSpace, label: impl AsRef<str>, position: IndexPosition) -> Self {
        Self {
            space,
            label: Symbol::new(label),
            position,
        }
    }

    /// Creates an upper index.
    pub fn up(space: IndexSpace, label: impl AsRef<str>) -> Self {
        Self::new(space, label, IndexPosition::Upper)
    }

    /// Creates a lower index.
    pub fn down(space: IndexSpace, label: impl AsRef<str>) -> Self {
        Self::new(space, label, IndexPosition::Lower)
    }

    /// Creates an upper Lorentz index.
    pub fn lorentz(label: impl AsRef<str>) -> Self {
        Self::up(IndexSpace::Lorentz, label)
    }

    /// Creates a lower Lorentz index.
    pub fn lorentz_down(label: impl AsRef<str>) -> Self {
        Self::down(IndexSpace::Lorentz, label)
    }

    /// Creates an upper spinor index.
    pub fn spinor(label: impl AsRef<str>) -> Self {
        Self::up(IndexSpace::Spinor, label)
    }

    /// Creates a fundamental color index.
    pub fn color_fund(label: impl AsRef<str>) -> Self {
        Self::up(IndexSpace::ColorFund, label)
    }

    /// Creates an adjoint color index.
    pub fn color_adj(label: impl AsRef<str>) -> Self {
        Self::up(IndexSpace::ColorAdj, label)
    }

    /// Returns the index space.
    pub fn space(&self) -> IndexSpace {
        self.space
    }

    /// Returns the index label.
    pub fn label(&self) -> &Symbol {
        &self.label
    }

    /// Returns the index position.
    pub fn position(&self) -> IndexPosition {
        self.position
    }

    /// Returns the index with the opposite position.
    pub fn flipped(&self) -> Self {
        Self {
            space: self.space,
            label: self.label.clone(),
            position: self.position.flipped(),
        }
    }

    /// Returns the index with an explicit position.
    pub fn with_position(&self, position: IndexPosition) -> Self {
        Self {
            space: self.space,
            label: self.label.clone(),
            position,
        }
    }

    /// Returns whether two indices carry the same space and label, ignoring position.
    pub fn same_leg(&self, other: &Self) -> bool {
        self.space == other.space && self.label == other.label
    }
}
