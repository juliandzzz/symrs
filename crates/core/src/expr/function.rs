//! Interned function heads and exact named constants.

use std::{
    borrow::Borrow,
    fmt,
    sync::{Arc, OnceLock},
};

/// The name of a symbolic function. Function semantics are supplied separately.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FunctionSymbol(Arc<str>);

impl FunctionSymbol {
    /// Creates a function head from its name.
    pub fn new(name: impl AsRef<str>) -> Self {
        const NAMES: [&str; 32] = [
            "ArcCos",
            "ArcCosh",
            "ArcCot",
            "ArcCoth",
            "ArcCsc",
            "ArcSec",
            "ArcSin",
            "ArcSinh",
            "ArcTan",
            "ArcTanh",
            "Derivative",
            "E",
            "I",
            "Pi",
            "abs",
            "cos",
            "cosh",
            "cot",
            "coth",
            "csc",
            "csch",
            "exp",
            "ln",
            "log",
            "log_abs",
            "sec",
            "sech",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
        ];
        static HEADS: OnceLock<[FunctionSymbol; NAMES.len()]> = OnceLock::new();
        let name = name.as_ref();
        if let Ok(index) = NAMES.binary_search(&name) {
            return HEADS.get_or_init(|| NAMES.map(|s| FunctionSymbol(Arc::from(s))))[index]
                .clone();
        }
        Self(Arc::from(name))
    }
    /// Returns the function name.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for FunctionSymbol {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for FunctionSymbol {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for FunctionSymbol {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

impl From<String> for FunctionSymbol {
    fn from(name: String) -> Self {
        Self::new(name)
    }
}

impl From<&String> for FunctionSymbol {
    fn from(name: &String) -> Self {
        Self::new(name)
    }
}

impl fmt::Display for FunctionSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An exact named mathematical constant represented symbolically.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExactConstant {
    /// Euler's number, conventionally written E.
    EulerNumber,
    /// The circle constant, conventionally written Pi.
    Pi,
    /// The imaginary unit, conventionally written I.
    ImaginaryUnit,
}

impl ExactConstant {
    /// Returns the canonical symbolic name for this constant.
    pub fn name(self) -> &'static str {
        match self {
            Self::EulerNumber => "E",
            Self::Pi => "Pi",
            Self::ImaginaryUnit => "I",
        }
    }

    /// Recognizes a canonical exact-constant name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "E" => Some(Self::EulerNumber),
            "Pi" => Some(Self::Pi),
            "I" => Some(Self::ImaginaryUnit),
            _ => None,
        }
    }
}
