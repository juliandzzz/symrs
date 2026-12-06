use std::str::FromStr;

use num_traits::Signed;
use symrs::{Expr, Symbol};

use crate::CrntError;

use super::{Complex, Reaction, Species};

impl Species {
    pub fn new(name: &str) -> Result<Self, CrntError> {
        let mut chars = name.chars();
        if !chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
            || !chars.all(|c| c == '_' || c.is_alphanumeric())
        {
            return Err(CrntError::InvalidSpecies(name.into()));
        }
        Ok(Self(Symbol::new(name)))
    }

    pub fn symbol(&self) -> &Symbol {
        &self.0
    }
}

impl Complex {
    /// Empty and zero entries are equivalent; repeated species are added exactly.
    pub fn new(entries: impl IntoIterator<Item = (Species, u32)>) -> Result<Self, CrntError> {
        let mut complex = Self::default();
        for (species, count) in entries {
            complex.add_species(species, count)?;
        }
        Ok(complex)
    }

    pub fn coefficient(&self, species: &Species) -> u32 {
        self.0.get(species).copied().unwrap_or(0)
    }

    /// The mass-action monomial, with the empty complex giving one.
    pub fn monomial(&self) -> Result<Expr, CrntError> {
        let factors = self
            .0
            .iter()
            .map(|(species, count)| Expr::pow(Expr::symbol(species.symbol().name()), *count));
        Ok(factors.product::<Result<Expr, _>>()?)
    }

    fn add_species(&mut self, species: Species, count: u32) -> Result<(), CrntError> {
        if count != 0 {
            let entry = self.0.entry(species).or_default();
            *entry = entry
                .checked_add(count)
                .ok_or(CrntError::StoichiometryOverflow)?;
        }
        Ok(())
    }

    pub(super) fn molecularity(&self) -> Result<u64, CrntError> {
        self.0.values().try_fold(0_u64, |sum, &count| {
            sum.checked_add(u64::from(count))
                .ok_or(CrntError::StoichiometryOverflow)
        })
    }
}

impl FromStr for Complex {
    type Err = CrntError;

    /// Accepts `0`, `A`, `2 A`, `2A`, `2*A`, or sums such as `2 A + B`.
    fn from_str(source: &str) -> Result<Self, CrntError> {
        let mut complex = Self::default();
        let source = source.trim();
        if source == "0" {
            return Ok(complex);
        }
        for term in source.split('+') {
            let term = term.trim();
            let digits = term.bytes().take_while(u8::is_ascii_digit).count();
            let (count_text, name) = term.split_at(digits);
            let count = if count_text.is_empty() {
                1
            } else {
                count_text
                    .parse::<u32>()
                    .map_err(|_| CrntError::StoichiometryOverflow)?
            };
            let name = name.trim();
            let name = if count_text.is_empty() {
                name
            } else {
                name.strip_prefix('*').map_or(name, str::trim)
            };
            if count == 0 || name.is_empty() {
                return Err(CrntError::InvalidComplex(source.into()));
            }
            complex.add_species(Species::new(name)?, count)?;
        }
        Ok(complex)
    }
}

impl Reaction {
    /// Rates are positive rationals or symbolic positive parameters. Repeated parameters are allowed.
    pub fn new(reactant: Complex, product: Complex, rate: Expr) -> Result<Self, CrntError> {
        if !rate.domain_conditions().is_empty()
            || !(rate.as_rational().is_some_and(Signed::is_positive) || rate.as_symbol().is_some())
        {
            return Err(CrntError::InvalidRateConstant);
        }
        Ok(Self {
            reactant,
            product,
            rate,
        })
    }

    /// Parses one directed reaction, for example `A + B -> 2 C`.
    pub fn parse(source: &str, rate: Expr) -> Result<Self, CrntError> {
        let (left, right) = source
            .split_once("->")
            .filter(|(left, right)| !left.contains('<') && !right.contains("->"))
            .ok_or_else(|| CrntError::InvalidReaction(source.into()))?;
        Self::new(left.parse()?, right.parse()?, rate)
    }

    pub fn endpoints(&self) -> (&Complex, &Complex) {
        (&self.reactant, &self.product)
    }

    pub fn rate_constant(&self) -> &Expr {
        &self.rate
    }
}
