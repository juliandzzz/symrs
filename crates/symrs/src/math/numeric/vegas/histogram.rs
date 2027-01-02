use super::serde_bin::{Decoder, Encoder, VegasError};

const SQUARE_BITS: usize = 4196;
const WORD_BITS: usize = u64::BITS as usize;
const MAX_WORDS: usize = (SQUARE_BITS + WORD_BITS).div_ceil(WORD_BITS);

pub(super) struct Squared {
    first: usize,
    words: [u64; 3],
}

impl Squared {
    pub(super) fn new(value: f64) -> Self {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let significand = u128::from(fraction | (u64::from(exponent > 0) << 52));
        let square = significand * significand;
        let shift = 2 * exponent.saturating_sub(1);
        let lo = square as u64;
        let hi = (square >> WORD_BITS) as u64;
        let offset = shift % WORD_BITS;
        let (mid, top) = if offset == 0 {
            (hi, 0)
        } else {
            let spill = WORD_BITS - offset;
            ((hi << offset) | (lo >> spill), hi >> spill)
        };
        Self {
            first: shift / WORD_BITS,
            words: [lo << offset, mid, top],
        }
    }
}

// Integer units of 2^-2148 keep the positive sum of squared f64 samples
// independent of worker partition and merge order. Only occupied words are stored.
#[derive(Clone, Debug, Default)]
struct ExactSquare {
    first: usize,
    words: Vec<u64>,
}

impl ExactSquare {
    fn add(&mut self, first: usize, words: &[u64]) {
        for (index, word) in words.iter().enumerate().filter(|(_, word)| **word != 0) {
            self.add_word(first + index, *word);
        }
    }

    fn add_word(&mut self, index: usize, mut word: u64) {
        if self.words.is_empty() {
            self.first = index;
        } else if index < self.first {
            let len = self.words.len();
            let pad = self.first - index;
            self.words.resize(len + pad, 0);
            self.words.copy_within(..len, pad);
            self.words[..pad].fill(0);
            self.first = index;
        }
        let mut i = index - self.first;
        if i >= self.words.len() {
            self.words.resize(i + 1, 0);
        }
        loop {
            let (sum, carry) = self.words[i].overflowing_add(word);
            self.words[i] = sum;
            if !carry {
                break;
            }
            i += 1;
            if i == self.words.len() {
                self.words.push(1);
                break;
            }
            word = 1;
        }
    }

    fn word(&self, index: usize) -> u64 {
        index
            .checked_sub(self.first)
            .and_then(|i| self.words.get(i))
            .copied()
            .unwrap_or(0)
    }

    fn highest_word(&self) -> Option<usize> {
        (!self.words.is_empty()).then(|| self.first + self.words.len() - 1)
    }

    fn scaled(&self, scale: usize) -> f64 {
        let Some(top) = self.highest_word() else {
            return 0.0;
        };
        let low = if top == 0 {
            0.0
        } else {
            self.word(top - 1) as f64
        };
        let significant = self.word(top) as f64 + low / (2.0_f64.powi(64));
        let exponent = -((scale - top) as i32 * WORD_BITS as i32);
        significant * 2.0_f64.powi(exponent.max(-1022)) * 2.0_f64.powi((exponent + 1022).min(0))
    }

    fn encode(&self, encoder: &mut Encoder) {
        let skip = self.words.iter().position(|&word| word != 0).unwrap_or(0);
        let words = &self.words[skip..];
        encoder.byte((self.first + skip) as u8);
        encoder.byte(words.len() as u8);
        for &word in words {
            encoder.word(word);
        }
    }

    fn decode(decoder: &mut Decoder<'_>, count: u64) -> Result<Self, VegasError> {
        let first = usize::from(decoder.byte()?);
        let len = usize::from(decoder.byte()?);
        if len == 0 && first == 0 {
            return Ok(Self::default());
        }
        if len == 0 || first + len > MAX_WORDS || count == 0 {
            return Err(VegasError::InvalidSnapshot);
        }
        decoder.bound(len * 8)?;
        let words = (0..len)
            .map(|_| decoder.word())
            .collect::<Result<Vec<_>, _>>()?;
        let sum = Self { first, words };
        let cutoff = SQUARE_BITS % WORD_BITS;
        let lo = sum.word(SQUARE_BITS / WORD_BITS);
        let hi = sum.word(SQUARE_BITS / WORD_BITS + 1);
        let integral = (hi << (WORD_BITS - cutoff)) | (lo >> cutoff);
        if sum.words[0] == 0 || sum.words[len - 1] == 0 || hi >> cutoff != 0 || integral >= count {
            return Err(VegasError::InvalidSnapshot);
        }
        Ok(sum)
    }
}

#[derive(Clone, Debug, Default)]
struct Bin {
    count: u64,
    sum: ExactSquare,
}

#[derive(Clone, Debug)]
pub(super) struct Histogram(Vec<Bin>);

impl Histogram {
    pub(super) fn new(bins: usize) -> Result<Self, VegasError> {
        let mut data = Vec::new();
        data.try_reserve_exact(bins)
            .map_err(|_| VegasError::CountOverflow)?;
        data.resize_with(bins, Bin::default);
        Ok(Self(data))
    }

    pub(super) fn add(&mut self, bin: usize, squared: &Squared) {
        let bin = &mut self.0[bin];
        bin.count += 1;
        bin.sum.add(squared.first, &squared.words);
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for (bin, rhs) in self.0.iter_mut().zip(&other.0) {
            bin.count += rhs.count;
            bin.sum.add(rhs.sum.first, &rhs.sum.words);
        }
    }

    pub(super) fn mean_squares(&self) -> impl Iterator<Item = Option<f64>> + '_ {
        let top = self
            .0
            .iter()
            .filter_map(|bin| bin.sum.highest_word())
            .max()
            .unwrap_or(0);
        self.0
            .iter()
            .map(move |bin| (bin.count != 0).then(|| bin.sum.scaled(top) / bin.count as f64))
    }

    pub(super) fn counts(&self) -> impl Iterator<Item = u64> + '_ {
        self.0.iter().map(|bin| bin.count)
    }

    pub(super) fn clear(&mut self) {
        for bin in &mut self.0 {
            bin.count = 0;
            bin.sum.first = 0;
            bin.sum.words.clear();
        }
    }

    pub(super) fn encode(&self, encoder: &mut Encoder) {
        for bin in &self.0 {
            encoder.word(bin.count);
            bin.sum.encode(encoder);
        }
    }

    pub(super) fn decode(
        decoder: &mut Decoder<'_>,
        bins: usize,
        mut remaining: u64,
    ) -> Result<Self, VegasError> {
        decoder.bound(bins.checked_mul(10).ok_or(VegasError::InvalidSnapshot)?)?;
        let mut histogram = Vec::with_capacity(bins);
        for _ in 0..bins {
            let count = decoder.word()?;
            remaining = remaining
                .checked_sub(count)
                .ok_or(VegasError::InvalidSnapshot)?;
            let sum = ExactSquare::decode(decoder, count)?;
            histogram.push(Bin { count, sum });
        }
        if remaining != 0 {
            return Err(VegasError::InvalidSnapshot);
        }
        Ok(Self(histogram))
    }
}
