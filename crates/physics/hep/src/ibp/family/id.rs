//! Loop-integral index tuples.

use std::fmt;

/// Index tuple of a loop integral, one power per denominator line.
///
/// Positive powers are propagator denominators; zero powers are absent
/// lines; negative powers are numerator insertions.  The Laporta ordering
/// key is `(sector complexity, positive-line count t, sector mask, positive
/// power sum r, negative power sum s, lexicographic powers)`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct IntegralId {
    powers: Box<[i32]>,
}

impl IntegralId {
    /// Creates an index tuple.  The empty tuple denotes the vacuum integral.
    pub fn new(powers: Vec<i32>) -> Self {
        Self {
            powers: powers.into_boxed_slice(),
        }
    }

    /// Number of lines, including absent and numerator lines.
    pub fn len(&self) -> usize {
        self.powers.len()
    }

    /// Whether the tuple has no lines.
    pub fn is_empty(&self) -> bool {
        self.powers.is_empty()
    }

    /// Power of one line.
    pub fn power(&self, line: usize) -> i32 {
        self.powers[line]
    }

    /// All powers in line order.
    pub fn powers(&self) -> &[i32] {
        &self.powers
    }

    /// Bitmask of the lines with a positive power.
    pub fn sector(&self) -> u64 {
        let mut mask = 0_u64;
        for (line, &power) in self.powers.iter().enumerate() {
            if power > 0 && line < 64 {
                mask |= 1_u64 << line;
            }
        }
        mask
    }

    /// Number of positive lines `t`.
    pub fn positive_line_count(&self) -> u32 {
        u32::try_from(self.powers.iter().filter(|&&power| power > 0).count())
            .expect("integral line count fits u32")
    }

    /// Sum `r` of the positive powers, saturating at `u32::MAX`.
    pub fn positive_power_sum(&self) -> u32 {
        u32::try_from(self.power_sum(true)).unwrap_or(u32::MAX)
    }

    /// Sum `s` of the absolute values of the negative powers, saturating at `u32::MAX`.
    pub fn negative_power_sum(&self) -> u32 {
        u32::try_from(self.power_sum(false)).unwrap_or(u32::MAX)
    }

    fn power_sum(&self, positive: bool) -> u64 {
        self.powers
            .iter()
            .copied()
            .filter(|&p| p.is_positive() == positive)
            .map(|p| u64::from(p.unsigned_abs()))
            .sum()
    }
}

impl Ord for IntegralId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sector()
            .count_ones()
            .cmp(&other.sector().count_ones())
            .then_with(|| self.positive_line_count().cmp(&other.positive_line_count()))
            .then_with(|| self.sector().cmp(&other.sector()))
            .then_with(|| self.power_sum(true).cmp(&other.power_sum(true)))
            .then_with(|| self.power_sum(false).cmp(&other.power_sum(false)))
            .then_with(|| self.powers.cmp(&other.powers))
    }
}

impl PartialOrd for IntegralId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for IntegralId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "I[")?;
        for (line, power) in self.powers.iter().enumerate() {
            if line > 0 {
                write!(formatter, ",")?;
            }
            write!(formatter, "{power}")?;
        }
        write!(formatter, "]")
    }
}
