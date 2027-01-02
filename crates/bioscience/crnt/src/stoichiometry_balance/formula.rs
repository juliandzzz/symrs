use std::collections::BTreeMap;
use std::str::FromStr;

use num_traits::{One, Zero};

use super::StoichiometricInteger;
use crate::CrntError;

/// Limits on parsing a single molecular formula.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FormulaLimits {
    max_bytes: usize,
    max_nesting: usize,
}

impl Default for FormulaLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4096,
            max_nesting: 64,
        }
    }
}

impl FormulaLimits {
    /// Maximum byte length, including the charge suffix.
    #[must_use]
    pub const fn with_max_bytes(mut self, limit: usize) -> Self {
        self.max_bytes = limit;
        self
    }

    /// Maximum simultaneous depth of parenthesized, bracketed, or braced groups.
    #[must_use]
    pub const fn with_max_nesting(mut self, limit: usize) -> Self {
        self.max_nesting = limit;
        self
    }
}

/// Element counts and signed electric charge of a molecular formula.
///
/// Symbols are ASCII `[A-Z][a-z]*` and are not restricted to the periodic
/// table. Parentheses, brackets, and braces may nest. A symbol or group may
/// have a positive decimal suffix. Charge is a final `+`/`-` (unit charge)
/// or `^` followed by an optional positive magnitude and then `+`/`-`;
/// e.g. `Fe^3+`, `NH4+`, `SO4^2-`. Digits without a caret always count
/// atoms or groups. `e-` and `e^-` denote an electron. Internal or surrounding
/// whitespace, phase labels, and hydrate dot notation are not supported.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MolecularFormula {
    elements: BTreeMap<String, StoichiometricInteger>,
    charge: StoichiometricInteger,
}

impl MolecularFormula {
    /// Parses a formula with the caller's resource limits.
    ///
    /// # Errors
    /// Returns an error for invalid syntax or when a parser limit is exceeded.
    pub fn parse_with_limits(input: &str, limits: FormulaLimits) -> Result<Self, CrntError> {
        if input.len() > limits.max_bytes {
            return Err(CrntError::StoichiometryBalanceLimit {
                resource: "formula bytes",
                limit: limits.max_bytes,
            });
        }
        let mut parser = FormulaParser { input, offset: 0 };
        let elements = if matches!(input, "e-" | "e^-") {
            parser.offset = 1;
            BTreeMap::new()
        } else {
            parser.elements(limits.max_nesting)?
        };
        let charge = parser.charge()?;
        Ok(Self { elements, charge })
    }

    /// Element counts, ordered lexicographically by symbol.
    pub fn elements(&self) -> &BTreeMap<String, StoichiometricInteger> {
        &self.elements
    }

    /// Signed electric charge in units of the elementary charge.
    pub fn charge(&self) -> &StoichiometricInteger {
        &self.charge
    }
}

impl FromStr for MolecularFormula {
    type Err = CrntError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        Self::parse_with_limits(input, FormulaLimits::default())
    }
}

struct FormulaParser<'a> {
    input: &'a str,
    offset: usize,
}

impl FormulaParser<'_> {
    fn elements(
        &mut self,
        max_nesting: usize,
    ) -> Result<BTreeMap<String, StoichiometricInteger>, CrntError> {
        let mut current = BTreeMap::new();
        let mut parents = Vec::new();
        loop {
            match self.peek() {
                Some(b'A'..=b'Z') => {
                    let start = self.offset;
                    self.offset += 1;
                    while matches!(self.peek(), Some(b'a'..=b'z')) {
                        self.offset += 1;
                    }
                    let symbol = self.input[start..self.offset].to_owned();
                    *current.entry(symbol).or_default() += self.count()?;
                }
                Some(open @ (b'(' | b'[' | b'{')) => {
                    if parents.len() == max_nesting {
                        return Err(CrntError::StoichiometryBalanceLimit {
                            resource: "formula group depth",
                            limit: max_nesting,
                        });
                    }
                    self.offset += 1;
                    parents.push((open, std::mem::take(&mut current)));
                }
                Some(close @ (b')' | b']' | b'}')) => {
                    let Some((open, mut parent)) = parents.pop() else {
                        return Err(self.invalid("unmatched closing delimiter"));
                    };
                    if !matches!((open, close), (b'(', b')') | (b'[', b']') | (b'{', b'}')) {
                        return Err(self.invalid("mismatched closing delimiter"));
                    }
                    if current.is_empty() {
                        return Err(self.invalid("empty group"));
                    }
                    self.offset += 1;
                    let multiplicity = self.count()?;
                    for (symbol, count) in current {
                        *parent.entry(symbol).or_default() += count * &multiplicity;
                    }
                    current = parent;
                }
                None | Some(b'^' | b'+' | b'-') => break,
                Some(_) => return Err(self.invalid("expected an element symbol or group")),
            }
        }
        if !parents.is_empty() {
            return Err(self.invalid("unclosed group"));
        }
        if current.is_empty() {
            return Err(self.invalid("expected at least one element"));
        }
        Ok(current)
    }

    fn charge(&mut self) -> Result<StoichiometricInteger, CrntError> {
        if self.peek().is_none() {
            return Ok(StoichiometricInteger::zero());
        }
        let magnitude = if self.peek() == Some(b'^') {
            self.offset += 1;
            self.count()?
        } else {
            StoichiometricInteger::one()
        };
        let charge = match self.peek() {
            Some(b'+') => magnitude,
            Some(b'-') => -magnitude,
            _ => return Err(self.invalid("expected a charge sign")),
        };
        self.offset += 1;
        if self.peek().is_some() {
            return Err(self.invalid("unexpected input after the charge"));
        }
        Ok(charge)
    }

    fn count(&mut self) -> Result<StoichiometricInteger, CrntError> {
        let start = self.offset;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.offset += 1;
        }
        if start == self.offset {
            return Ok(StoichiometricInteger::one());
        }
        let digits = &self.input.as_bytes()[start..self.offset];
        let count = StoichiometricInteger::parse_bytes(digits, 10).expect("ASCII decimal digits");
        if count.is_zero() {
            self.offset = start;
            return Err(self.invalid("expected a positive multiplicity"));
        }
        Ok(count)
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.offset).copied()
    }

    fn invalid(&self, reason: &'static str) -> CrntError {
        CrntError::InvalidMolecularFormula {
            input: self.input.to_owned(),
            offset: self.offset,
            reason,
        }
    }
}
