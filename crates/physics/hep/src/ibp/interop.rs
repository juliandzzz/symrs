//! Exact readers for Kira and FIRE reduction-table wire formats.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::generator::add_coefficient;
use super::{IbpInteropError, IntegralId};

/// An external reduction table, prior to validation against an integral family.
pub type ExternalIbpTables = BTreeMap<IntegralId, BTreeMap<IntegralId, Expr>>;

/// Reads a single-family Kira `kira2math` Mathematica rule list.
///
/// Supports exact rational coefficients, signed linear combinations with
/// explicit multiplication, and zero rules. This does not evaluate Mathematica
/// code or certify the reduction. Cross-family rules cannot be represented.
///
/// # Errors
/// Returns an error on unsupported syntax, malformed indices or coefficients,
/// inconsistent arity, duplicate targets, or a family identifier mismatch.
pub fn parse_kira_tables(
    text: &str,
    family_name: &str,
) -> Result<ExternalIbpTables, IbpInteropError> {
    let mut parser = Parser::new(text, "Kira");
    let mut arity = None;
    let mut tables = BTreeMap::new();
    for (target, expansion) in parser.list("{", "}", |parser| {
        if parser.identifier()? != family_name {
            return Err(parser.error(format!("expected integral from family {family_name:?}")));
        }
        let target = parser.integral("[", "]")?;
        let width = *arity.get_or_insert(target.len());
        if width != target.len() {
            return Err(parser.error("inconsistent integral arity"));
        }
        parser.expect("->")?;
        Ok((target, parser.kira_expansion(family_name, width)?))
    })? {
        if tables.insert(target.clone(), expansion).is_some() {
            return Err(parser.error(format!("duplicate rule for {target}")));
        }
    }
    parser.take(";");
    parser.finish()?;
    Ok(tables)
}

/// Reads a native FIRE `.tables` file containing a reduction list and an ID map.
///
/// `family_index` is the integer stored in the file’s integral-ID map (often
/// `0` for a single C++ family, regardless of FIRE’s configuration problem number).
/// Coefficients are read in characteristic zero; raw modular residues must not
/// be treated as exact reductions. A cross-family RHS cannot be represented.
///
/// # Errors
/// Returns an error on malformed tables, invalid references, inconsistent arity
/// within the selected family, or a requested family absent from a nonempty file.
pub fn parse_fire_tables(
    text: &str,
    family_index: usize,
) -> Result<ExternalIbpTables, IbpInteropError> {
    let mut parser = Parser::new(text, "FIRE");
    parser.expect("{")?;
    let reductions = parser.list("{", "}", Parser::fire_reduction)?;
    parser.expect(",")?;
    let mut references = BTreeMap::new();
    let mut arity = None;
    for (id, (family, integral)) in parser.list("{", "}", Parser::fire_reference)? {
        if family == family_index && *arity.get_or_insert(integral.len()) != integral.len() {
            return Err(parser.error("inconsistent integral arity in selected family"));
        }
        if references.insert(id, (family, integral)).is_some() {
            return Err(parser.error(format!("duplicate integral ID {id}")));
        }
    }
    parser.expect("}")?;
    parser.finish()?;
    if arity.is_none() && !references.is_empty() {
        return Err(parser.error(format!("family index {family_index} is not in the ID map")));
    }
    let mut tables = BTreeMap::new();
    let mut targets = BTreeSet::new();
    let resolve = |id| {
        references
            .get(id)
            .ok_or_else(|| parser.error(format!("unknown integral ID {id}")))
    };
    for (target_id, terms) in reductions {
        if !targets.insert(target_id) {
            return Err(parser.error(format!("duplicate rule for integral ID {target_id}")));
        }
        let (family, target) = resolve(target_id)?;
        let mut expansion = BTreeMap::new();
        for (master_id, coefficient) in terms {
            let (master_family, master) = resolve(master_id)?;
            if *family == family_index {
                if master_family != family {
                    return Err(
                        parser.error(format!("rule for {target} references another family"))
                    );
                }
                add_coefficient(&mut expansion, master.clone(), coefficient)
                    .map_err(|error| parser.error(error.to_string()))?;
            }
        }
        if *family == family_index
            && tables
                .insert(target.clone(), parser.expressions(expansion)?)
                .is_some()
        {
            return Err(parser.error(format!("duplicate rule for {target}")));
        }
    }
    Ok(tables)
}

const MAX_ARITY: usize = 64;
const MAX_DEPTH: usize = 128;
const MAX_INTEGER_DIGITS: usize = 4096;
const MAX_POWER: u32 = 4096;

struct Parser<'a> {
    rest: &'a str,
    total: usize,
    format: &'static str,
}

type Coefficients = BTreeMap<IntegralId, RationalFunction>;
type FireReduction<'a> = (&'a str, Vec<(&'a str, RationalFunction)>);
type FamilyPattern<'a> = Option<(&'a str, usize)>;

impl<'a> Parser<'a> {
    fn new(text: &'a str, format: &'static str) -> Self {
        Self {
            rest: text.trim_start(),
            total: text.len(),
            format,
        }
    }

    fn kira_expansion(
        &mut self,
        family: &str,
        arity: usize,
    ) -> Result<BTreeMap<IntegralId, Expr>, IbpInteropError> {
        let mut expansion = BTreeMap::new();
        loop {
            let (integral, coefficient) = self.product(Some((family, arity)), 0)?;
            if let Some(integral) = integral {
                add_coefficient(&mut expansion, integral, coefficient)
                    .map_err(|error| self.error(error.to_string()))?;
            } else if !coefficient.is_zero() {
                return Err(self.error("a nonzero term must contain an integral"));
            }
            if !self.rest.starts_with(['+', '-']) {
                break;
            }
        }
        self.expressions(expansion)
    }

    fn fire_reduction(&mut self) -> Result<FireReduction<'a>, IbpInteropError> {
        self.expect("{")?;
        let target = self.fire_id()?;
        self.expect(",")?;
        let terms = self.list("{", "}", |parser| {
            parser.expect("{")?;
            let master = parser.fire_id()?;
            parser.expect(",")?;
            parser.expect("\"")?;
            let coefficient = parser.scalar(0)?;
            parser.expect("\"")?;
            parser.expect("}")?;
            Ok((master, coefficient))
        })?;
        self.expect("}")?;
        Ok((target, terms))
    }

    fn fire_reference(&mut self) -> Result<(&'a str, (usize, IntegralId)), IbpInteropError> {
        self.expect("{")?;
        let id = self.fire_id()?;
        self.expect(",")?;
        self.expect("{")?;
        let family = self
            .digits()?
            .parse()
            .map_err(|_| self.error("family index is out of range"))?;
        self.expect(",")?;
        let integral = self.integral("{", "}")?;
        self.expect("}")?;
        self.expect("}")?;
        Ok((id, (family, integral)))
    }

    fn fire_id(&mut self) -> Result<&'a str, IbpInteropError> {
        let id = self.digits()?;
        let normalized = id.trim_start_matches('0');
        Ok(if normalized.is_empty() {
            "0"
        } else {
            normalized
        })
    }

    fn integral(&mut self, open: &str, close: &str) -> Result<IntegralId, IbpInteropError> {
        let mut powers = Vec::new();
        self.expect(open)?;
        loop {
            if powers.len() == MAX_ARITY {
                return Err(self.error("integral has more than 64 powers"));
            }
            powers.push(self.signed_i32()?);
            if self.take(close) {
                break;
            }
            self.expect(",")?;
        }
        Ok(IntegralId::new(powers))
    }

    fn scalar(&mut self, depth: usize) -> Result<RationalFunction, IbpInteropError> {
        if depth == MAX_DEPTH {
            return Err(self.error("coefficient nesting limit exceeded"));
        }
        let (_, mut scalar) = self.product(None, depth)?;
        while self.rest.starts_with(['+', '-']) {
            let (_, rhs) = self.product(None, depth)?;
            scalar = scalar
                .add(&rhs)
                .map_err(|error| self.error(error.to_string()))?;
        }
        Ok(scalar)
    }

    fn product(
        &mut self,
        family: FamilyPattern<'_>,
        depth: usize,
    ) -> Result<(Option<IntegralId>, RationalFunction), IbpInteropError> {
        let (mut integral, mut coefficient) = self.factor(family, depth)?;
        while self.rest.starts_with(['*', '/']) {
            let division = self.take("/");
            if !division {
                self.expect("*")?;
            }
            let (rhs_integral, rhs_coefficient) = self.factor(family, depth)?;
            if let Some(rhs_integral) = rhs_integral {
                if division || integral.is_some() {
                    return Err(self.error("a reduction must be linear in the integrals"));
                }
                integral = Some(rhs_integral);
            }
            coefficient = if division {
                coefficient.div(&rhs_coefficient)
            } else {
                coefficient.mul(&rhs_coefficient)
            }
            .map_err(|error| self.error(error.to_string()))?;
        }
        Ok((integral, coefficient))
    }

    fn factor(
        &mut self,
        family: FamilyPattern<'_>,
        depth: usize,
    ) -> Result<(Option<IntegralId>, RationalFunction), IbpInteropError> {
        let mut negative = false;
        loop {
            if self.take("-") {
                negative = !negative;
            } else if !self.take("+") {
                break;
            }
        }
        let mut integral = None;
        let mut value = if self.take("(") {
            let value = self.scalar(depth + 1)?;
            self.expect(")")?;
            value
        } else if self.rest.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            let digits = self.digits()?;
            if digits.len() > MAX_INTEGER_DIGITS {
                return Err(self.error("coefficient integer has too many digits"));
            }
            let number: BigInt = digits.parse().expect("ASCII digits are a valid BigInt");
            RationalFunction::from_rational(BigRational::from_integer(number))
        } else {
            let name = self.identifier()?;
            if let Some((family, arity)) = family.filter(|_| self.rest.starts_with('[')) {
                if name != family {
                    return Err(self.error(format!("reference to another family {name:?}")));
                }
                let id = self.integral("[", "]")?;
                if id.len() != arity {
                    return Err(self.error("inconsistent integral arity"));
                }
                integral = Some(id);
                RationalFunction::one()
            } else {
                RationalFunction::variable(symrs_algebra::Symbol::new(name))
            }
        };
        if self.take("^") {
            if integral.is_some() {
                return Err(self.error("a reduction must be linear in the integrals"));
            }
            let parenthesized = self.take("(");
            let power = self.signed_i32()?;
            if parenthesized {
                self.expect(")")?;
            }
            if power.unsigned_abs() > MAX_POWER {
                return Err(self.error("coefficient exponent is out of range"));
            }
            if power < 0 {
                value = RationalFunction::one()
                    .div(&value)
                    .map_err(|error| self.error(error.to_string()))?;
            }
            value = value
                .pow(power.unsigned_abs())
                .map_err(|error| self.error(error.to_string()))?;
        }
        Ok((integral, if negative { value.neg() } else { value }))
    }

    fn expressions(
        &self,
        coefficients: Coefficients,
    ) -> Result<BTreeMap<IntegralId, Expr>, IbpInteropError> {
        coefficients
            .into_iter()
            .map(|(id, coefficient)| {
                let coefficient = coefficient
                    .to_expr()
                    .map_err(|error| self.error(error.to_string()))?;
                Ok((id, coefficient))
            })
            .collect()
    }

    fn list<T>(
        &mut self,
        open: &str,
        close: &str,
        mut element: impl FnMut(&mut Self) -> Result<T, IbpInteropError>,
    ) -> Result<Vec<T>, IbpInteropError> {
        self.expect(open)?;
        let mut list = Vec::new();
        if !self.take(close) {
            loop {
                list.push(element(self)?);
                if self.take(close) {
                    break;
                }
                self.expect(",")?;
            }
        }
        Ok(list)
    }

    fn identifier(&mut self) -> Result<&'a str, IbpInteropError> {
        if !self
            .rest
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        {
            return Err(self.error("expected an ASCII identifier"));
        }
        let size = self
            .rest
            .bytes()
            .take_while(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            .count();
        Ok(self.advance(size))
    }

    fn signed_i32(&mut self) -> Result<i32, IbpInteropError> {
        let negative = self.take("-");
        if !negative {
            self.take("+");
        }
        let digits = self.digits()?;
        let magnitude = digits
            .parse::<i64>()
            .map_err(|_| self.error("integer out of range"))?;
        i32::try_from(if negative { -magnitude } else { magnitude })
            .map_err(|_| self.error("integer out of range"))
    }

    fn digits(&mut self) -> Result<&'a str, IbpInteropError> {
        let size = self.rest.bytes().take_while(u8::is_ascii_digit).count();
        if size == 0 {
            return Err(self.error("expected decimal integer"));
        }
        Ok(self.advance(size))
    }

    fn expect(&mut self, token: &str) -> Result<(), IbpInteropError> {
        if self.take(token) {
            Ok(())
        } else {
            Err(self.error(format!("expected {token:?}")))
        }
    }

    fn take(&mut self, token: &str) -> bool {
        if self.rest.starts_with(token) {
            self.advance(token.len());
            true
        } else {
            false
        }
    }

    fn advance(&mut self, length: usize) -> &'a str {
        let (token, rest) = self.rest.split_at(length);
        self.rest = rest.trim_start();
        token
    }

    fn finish(&self) -> Result<(), IbpInteropError> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(self.error("unexpected trailing input"))
        }
    }

    fn error(&self, reason: impl Into<String>) -> IbpInteropError {
        IbpInteropError::Table {
            format: self.format,
            offset: self.total - self.rest.len(),
            reason: reason.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::{
        CacheReductionOptions, IbpReductionCache, IntegralFamily, ReductionError, SeedBounds,
    };

    #[test]
    fn reads_kira2math_output_as_exact_rational_coefficients() {
        // The layout of kira_seeds7.m from arXiv:1705.05610 §5.
        let text = concat!(
            "{topo7[0,1,1,1,-1,0,0,0,0] -> + topo7[0,1,1,1,0,0,0,0,0]*(((-d+2)*t)/d)\n",
            ",topo7[0,1,1,1,0,0,-1,0,0] -> + topo7[0,1,1,1,0,0,0,0,0]*(((d-2)*m1^2+2*s)/d)}\n",
        );
        let rules = parse_kira_tables(text, "topo7").unwrap();
        let master = IntegralId::new(vec![0, 1, 1, 1, 0, 0, 0, 0, 0]);
        let first = &rules[&IntegralId::new(vec![0, 1, 1, 1, -1, 0, 0, 0, 0])];
        let first = RationalFunction::from_expr_algebraic(&first[&master]).unwrap();
        use symrs_algebra::Symbol;
        assert_eq!(
            first
                .evaluate(&std::collections::HashMap::from([
                    (Symbol::new("d"), BigRational::from_integer(4.into())),
                    (Symbol::new("t"), BigRational::from_integer(16.into()))
                ]))
                .unwrap(),
            BigRational::from_integer((-8).into()),
        );
        assert_eq!(rules.len(), 2);
    }

    #[test]
    fn fire_native_ids_are_resolved_by_the_map_not_by_list_order() {
        let text = concat!(
            r#"{{{19, {{7, "(d-2)/2"}}}, {8, {}}, {31, {{30, "-2/3"}}}},"#,
            r#"{{7,{0,{1,0}}}, {31,{5,{2}}}, {19,{0,{2,-1}}}, {8,{0,{0,0}}}, {30,{5,{1}}}}}"#,
        );
        let rules = parse_fire_tables(text, 0).unwrap();
        let kira = parse_kira_tables("{b[2,-1] -> ((d-2)/2)*b[1,0], b[0,0] -> 0}", "b").unwrap();
        assert_eq!(rules, kira);
        let other_rules = parse_fire_tables(text, 5).unwrap();
        assert_eq!(
            other_rules,
            parse_kira_tables("{a[2] -> -2/3*a[1]}", "a").unwrap()
        );
        assert!(parse_fire_tables(text, 1).is_err());
    }

    #[test]
    fn invalid_wire_tables_fail_closed() {
        for text in [
            "{unknown[2] -> f[1]}",
            "{f[2] -> other[1]}",
            "{f[2] -> f[1,0]}",
            "{f[2147483648] -> 0}",
            "{f[2] -> f[1]*f[1]}",
            "{f[2] -> 1/f[1]}",
            "{f[2] -> f[1]/(d*(d+1)-d^2-d)}",
            "{f[2] -> f[1], f[2] -> 0}",
            "{f[2] -> f[1]} f[2] = 0",
        ] {
            assert!(parse_kira_tables(text, "f").is_err(), "{text}");
        }
        for text in [
            r#"{{{19, {{7, "1"}}}}, {{19,{0,{2}}}}}"#,
            r#"{{{19, {{7, "1"}}}}, {{19,{0,{2}}}, {7,{1,{1}}}}}"#,
            r#"{{{19, {{7, "1"}}}}, {{19,{0,{2}}}, {7,{0,{1}}}, {7,{0,{0}}}}}"#,
            r#"{{{19, {{7, "f[1]"}}}}, {{19,{0,{2}}}, {7,{0,{1}}}}}"#,
        ] {
            assert!(parse_fire_tables(text, 0).is_err(), "{text}");
        }
    }

    #[test]
    fn external_import_can_reduce_and_verified_import_rejects_bad_rows_atomically() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let cache = IbpReductionCache::new();
        let specialization = BTreeMap::from([(
            family.dimension(),
            RationalFunction::from_rational(BigRational::from_integer(6.into())),
        )]);
        let target = IntegralId::new(vec![2]);
        let master = IntegralId::new(vec![1]);
        let false_rules =
            parse_kira_tables("{tad[1] -> tad[1], tad[2] -> -tad[1]}", "tad").unwrap();
        let correct = parse_fire_tables(
            r#"{{{19, {{7, "(d-2)/2"}}}}, {{19, {0, {2}}}, {7, {0, {1}}}}}"#,
            0,
        )
        .unwrap();
        let bounds = SeedBounds::new(2, 0);
        assert!(matches!(
            cache.import_and_verify_tables(&family, &specialization, &false_rules, bounds),
            Err(IbpInteropError::Verification(ReductionError::Certification(id))) if id == target,
        ));
        assert!(cache.is_empty());
        cache
            .import_external_tables(&family, &specialization, &false_rules)
            .unwrap();
        assert_eq!(
            cache.lookup(&family, &specialization, &target).unwrap()[&master],
            RationalFunction::one().neg()
        );
        cache
            .import_and_verify_tables(&family, &specialization, &correct, bounds)
            .unwrap();
        let result = cache
            .reduce_with_cache(
                &family,
                std::slice::from_ref(&target),
                &CacheReductionOptions {
                    specialization,
                    ..CacheReductionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(result.stats.hits, 1);
        assert_eq!(result.stats.laporta_targets, 0);
        assert_eq!(
            result.solutions[&target][&master],
            RationalFunction::from_rational(BigRational::from_integer(2.into()))
        );
    }

    #[test]
    fn verification_does_not_ignore_a_nonzero_rhs_of_a_zero_sector() {
        let cache = IbpReductionCache::new();
        let family = IntegralFamily::massless_bubble(RationalFunction::one()).unwrap();
        let rules = parse_kira_tables("{b[1,0] -> b[1,1]}", "b").unwrap();
        let specialization = BTreeMap::new();
        let result =
            cache.import_and_verify_tables(&family, &specialization, &rules, SeedBounds::new(2, 0));
        assert!(matches!(result, Err(IbpInteropError::NonzeroZeroSector(_))));
        assert!(matches!(
            cache.import_external_tables(&family, &specialization, &rules),
            Err(IbpInteropError::NonzeroZeroSector(_))
        ));
        let target = IntegralId::new(vec![1, 0]);
        let rhs = BTreeMap::from([(IntegralId::new(vec![1, 1]), RationalFunction::one())]);
        cache
            .insert(&family, &specialization, &target, rhs)
            .unwrap();
        assert_eq!(
            cache.lookup(&family, &specialization, &target),
            Some(BTreeMap::new())
        );
    }
}
