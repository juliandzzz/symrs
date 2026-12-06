use thiserror::Error;

/// Invalid VEGAS input or an arithmetic limit of the estimator.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum VegasError {
    #[error("a continuous grid requires positive dimensions and bin count")]
    InvalidContinuousGrid,
    #[error("a discrete grid requires at least one channel and bounded nesting")]
    InvalidDiscreteGrid,
    #[error("damping must be finite and nonnegative")]
    InvalidDamping,
    #[error("integration requires at least one iteration and two samples per iteration")]
    InvalidRunSize,
    #[error("training samples and values have different lengths")]
    LengthMismatch,
    #[error("training sample does not match the current grid")]
    InvalidSample,
    #[error("sample weight is not a positive finite number")]
    InvalidWeight,
    #[error("weighted integrand value is not finite")]
    NonFiniteValue,
    #[error("the evaluation count exceeds the supported range")]
    CountOverflow,
    #[error("grids do not have identical sampling maps")]
    IncompatibleGrid,
    #[error("invalid or unsupported VEGAS grid snapshot")]
    InvalidSnapshot,
}

pub(super) const HEADER: &[u8] = b"CASVEGAS";
pub(super) const MAX_DEPTH: usize = 64;

pub(super) struct Encoder(pub(super) Vec<u8>);

impl Encoder {
    pub(super) fn byte(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(super) fn word(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn float(&mut self, value: f64) {
        self.word(value.to_bits());
    }
}

pub(super) struct Decoder<'a>(pub(super) &'a [u8]);

impl Decoder<'_> {
    pub(super) fn byte(&mut self) -> Result<u8, VegasError> {
        let [value] = self.take()?;
        Ok(value)
    }

    pub(super) fn word(&mut self) -> Result<u64, VegasError> {
        Ok(u64::from_le_bytes(self.take()?))
    }

    pub(super) fn float(&mut self) -> Result<f64, VegasError> {
        Ok(f64::from_bits(self.word()?))
    }

    pub(super) fn size(&mut self) -> Result<usize, VegasError> {
        usize::try_from(self.word()?).map_err(|_| VegasError::InvalidSnapshot)
    }

    pub(super) fn bound(&self, minimum_bytes: usize) -> Result<(), VegasError> {
        if minimum_bytes <= self.0.len() {
            Ok(())
        } else {
            Err(VegasError::InvalidSnapshot)
        }
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], VegasError> {
        let (bytes, tail) = self
            .0
            .split_first_chunk()
            .ok_or(VegasError::InvalidSnapshot)?;
        self.0 = tail;
        Ok(*bytes)
    }
}

pub(super) fn decode_partition(
    decoder: &mut Decoder<'_>,
    interior: usize,
) -> Result<Vec<f64>, VegasError> {
    let mut edges = Vec::with_capacity(interior + 2);
    edges.push(0.0);
    let mut previous = 0.0;
    for _ in 0..interior {
        let edge = decoder.float()?;
        if !(edge > previous && edge < 1.0) {
            return Err(VegasError::InvalidSnapshot);
        }
        edges.push(edge);
        previous = edge;
    }
    edges.push(1.0);
    Ok(edges)
}
