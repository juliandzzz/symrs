/// Deterministic SplitMix-seeded xoshiro256** pseudo-random stream.
///
/// Use a distinct worker index with [`Self::fork`] for each distributed stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VegasRng([u64; 4]);

impl VegasRng {
    /// Start a reproducible stream from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        let mut state = seed;
        Self(std::array::from_fn(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            mix(state)
        }))
    }

    /// Derive a reproducible stream from a common seed and a unique worker index.
    pub fn fork(seed: u64, worker: u64) -> Self {
        Self::new(seed ^ mix(worker.wrapping_add(0x9e37_79b9_7f4a_7c15)))
    }

    /// Advance the stream and return 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let [a, b, mut c, mut d] = self.0;
        let result = b.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        c ^= a;
        d ^= b;
        self.0 = [a ^ d, b ^ c, c ^ (b << 17), d.rotate_left(45)];
        result
    }

    /// Draw a uniform variate in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }

    pub(super) fn words(&self) -> [u64; 4] {
        self.0
    }

    pub(super) fn from_words(words: [u64; 4]) -> Option<Self> {
        (words != [0; 4]).then_some(Self(words))
    }
}

fn mix(mut bits: u64) -> u64 {
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    bits ^ (bits >> 31)
}
