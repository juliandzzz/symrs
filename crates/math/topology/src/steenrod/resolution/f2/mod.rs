//! Bit-packed column elimination with exact change-of-basis witnesses.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Bits(Vec<u64>);

impl Bits {
    pub(super) fn unit(index: usize) -> Self {
        let mut vector = Self::default();
        vector.toggle(index);
        vector
    }

    pub(super) fn toggle(&mut self, index: usize) {
        let word = index / 64;
        if word >= self.0.len() {
            self.0.resize(word + 1, 0);
        }
        self.0[word] ^= 1 << (index % 64);
        self.trim();
    }

    pub(super) fn contains(&self, index: usize) -> bool {
        self.0
            .get(index / 64)
            .is_some_and(|word| word & (1 << (index % 64)) != 0)
    }

    pub(super) fn add(&mut self, right: &Self) {
        if self.0.len() < right.0.len() {
            self.0.resize(right.0.len(), 0);
        }
        for (left, right) in self.0.iter_mut().zip(&right.0) {
            *left ^= right;
        }
        self.trim();
    }

    pub(super) fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            let mut word = word;
            std::iter::from_fn(move || {
                if word == 0 {
                    return None;
                }
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                Some(index * 64 + bit)
            })
        })
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn pivot(&self) -> Option<usize> {
        self.0
            .last()
            .map(|&word| (self.0.len() - 1) * 64 + word.ilog2() as usize)
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
}

pub(super) struct Columns(Vec<Option<(Bits, Bits)>>);

impl Columns {
    pub(super) fn new(rows: usize) -> Self {
        Self(vec![None; rows])
    }

    /// Inserts a column, returning a source relation exactly when it is dependent.
    pub(super) fn insert(&mut self, column: Bits, preimage: Bits) -> Option<Bits> {
        let (column, preimage) = self.reduce(column, preimage);
        if let Some(pivot) = column.pivot() {
            self.0[pivot] = Some((column, preimage));
            None
        } else {
            Some(preimage)
        }
    }

    pub(super) fn solve(&self, target: Bits) -> Option<Bits> {
        let (residual, preimage) = self.reduce(target, Bits::default());
        residual.is_zero().then_some(preimage)
    }

    fn reduce(&self, mut column: Bits, mut preimage: Bits) -> (Bits, Bits) {
        while let Some(pivot) = column.pivot() {
            let Some((basis, lift)) = &self.0[pivot] else {
                break;
            };
            column.add(basis);
            preimage.add(lift);
        }
        (column, preimage)
    }
}
