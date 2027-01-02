use super::continuous::ContinuousGrid;
use super::histogram::{Histogram, Squared};
use super::rng::VegasRng;
use super::serde_bin::{Decoder, Encoder, MAX_DEPTH, VegasError, decode_partition};
use super::stratification::Stratum;

/// An adaptive selector over child channels, each with its own sampling map.
#[derive(Clone, Debug)]
pub struct DiscreteGrid {
    children: Vec<Grid>,
    cumulative: Vec<f64>,
    training: Histogram,
}

impl DiscreteGrid {
    pub(super) fn build(children: Vec<Grid>) -> Result<Self, VegasError> {
        let n = children.len();
        if n == 0 || children.iter().any(|child| child.depth() >= MAX_DEPTH) {
            return Err(VegasError::InvalidDiscreteGrid);
        }
        Ok(Self {
            children,
            cumulative: (0..=n).map(|i| i as f64 / n as f64).collect(),
            training: Histogram::new(n)?,
        })
    }

    /// Current probabilities of the child channels, in channel order.
    pub fn channel_probabilities(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.cumulative.windows(2).map(|edges| edges[1] - edges[0])
    }

    /// Count all channels, including nested selectors and leaves but not this root.
    pub fn descendant_count(&self) -> usize {
        self.children.len()
            + self
                .children
                .iter()
                .filter_map(Grid::as_discrete)
                .map(Self::descendant_count)
                .sum::<usize>()
    }

    fn probability(&self, channel: usize) -> f64 {
        self.cumulative[channel + 1] - self.cumulative[channel]
    }

    fn rebalance(&mut self, damping: f64) {
        if self.children.len() == 1 {
            return;
        }
        let scores: Vec<_> = self
            .training
            .mean_squares()
            .enumerate()
            .map(|(i, score)| score.map(|moment| moment.sqrt() * self.probability(i)))
            .collect();
        let (sum, visited) = scores
            .iter()
            .flatten()
            .fold((0.0, 0_usize), |(sum, n), score| (sum + score, n + 1));
        if sum == 0.0 {
            return;
        }
        let n = self.children.len();
        let prior = sum / visited as f64;
        let exploration = 0.02;
        let blend = damping.min(1.0);
        let mut previous = 0.0;
        let mut cumulative = 0.0;
        for (i, score) in scores.into_iter().enumerate() {
            let target = (1.0 - exploration) * score.unwrap_or(prior) / (prior * n as f64)
                + exploration / n as f64;
            let old = self.cumulative[i + 1] - previous;
            previous = self.cumulative[i + 1];
            cumulative += blend.mul_add(target - old, old);
            let min = self.cumulative[i].next_up();
            let max = 1.0 - (n - i - 1) as f64 * f64::EPSILON;
            self.cumulative[i + 1] = cumulative.clamp(min, max);
        }
        self.cumulative[n] = 1.0;
    }

    fn encode(&self, encoder: &mut Encoder) {
        let n = self.children.len();
        encoder.word(n as u64);
        for &edge in &self.cumulative[1..n] {
            encoder.float(edge);
        }
        self.training.encode(encoder);
        for child in &self.children {
            child.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>, count: u64, depth: usize) -> Result<Self, VegasError> {
        let n = decoder.size()?;
        if n == 0 {
            return Err(VegasError::InvalidSnapshot);
        }
        decoder.bound(n.checked_mul(10).ok_or(VegasError::InvalidSnapshot)?)?;
        let cumulative = decode_partition(decoder, n - 1)?;
        let training = Histogram::decode(decoder, n, count)?;
        let children = training
            .counts()
            .map(|n| Grid::decode(decoder, n, depth + 1))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            children,
            cumulative,
            training,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) enum Grid {
    Unit,
    Continuous(ContinuousGrid),
    Discrete(DiscreteGrid),
}

impl Grid {
    pub(super) fn continuous_dimensions(&self) -> usize {
        match self {
            Self::Continuous(grid) => grid.dimensions(),
            _ => 0,
        }
    }

    pub(super) fn as_discrete(&self) -> Option<&DiscreteGrid> {
        match self {
            Self::Discrete(grid) => Some(grid),
            _ => None,
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::Discrete(grid) => 1 + grid.children.iter().map(Self::depth).max().unwrap_or(0),
            _ => 1,
        }
    }

    pub(super) fn generate(
        &self,
        rng: &mut VegasRng,
        stratum: &mut Stratum,
        coordinates: &mut Vec<f64>,
        channels: &mut Vec<usize>,
        path: &mut Vec<usize>,
    ) -> f64 {
        match self {
            Self::Unit => 1.0,
            Self::Continuous(grid) => grid.generate(rng, stratum, coordinates, path),
            Self::Discrete(grid) => {
                let r = rng.next_f64();
                let index = grid.cumulative.partition_point(|edge| *edge <= r) - 1;
                channels.push(index);
                path.push(index);
                grid.children[index].generate(rng, stratum, coordinates, channels, path)
                    / grid.probability(index)
            }
        }
    }

    pub(super) fn locate(
        &self,
        coordinates: &[f64],
        channels: &[usize],
        path: &mut Vec<usize>,
    ) -> Option<f64> {
        match self {
            Self::Unit => (coordinates.is_empty() && channels.is_empty()).then_some(1.0),
            Self::Continuous(grid) if channels.is_empty() => grid.locate(coordinates, path),
            Self::Continuous(_) => None,
            Self::Discrete(grid) => {
                let (&index, rest) = channels.split_first()?;
                let child = grid.children.get(index)?;
                path.push(index);
                Some(child.locate(coordinates, rest, path)? / grid.probability(index))
            }
        }
    }

    pub(super) fn train(&mut self, path: &mut impl Iterator<Item = usize>, squared: &Squared) {
        match self {
            Self::Unit => {}
            Self::Continuous(grid) => grid.train(path, squared),
            Self::Discrete(grid) => {
                let index = path.next().expect("validated channel index");
                grid.training.add(index, squared);
                grid.children[index].train(path, squared);
            }
        }
    }

    pub(super) fn update(&mut self, damping: f64) {
        match self {
            Self::Unit => {}
            Self::Continuous(grid) => grid.update(damping),
            Self::Discrete(grid) => {
                if damping > 0.0 {
                    grid.rebalance(damping);
                }
                grid.training.clear();
                for child in &mut grid.children {
                    child.update(damping);
                }
            }
        }
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unit, Self::Unit) => true,
            (Self::Continuous(a), Self::Continuous(b)) => a.matches(b),
            (Self::Discrete(a), Self::Discrete(b)) => {
                a.cumulative == b.cumulative
                    && a.children
                        .iter()
                        .zip(&b.children)
                        .all(|(a, b)| a.matches(b))
            }
            _ => false,
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Unit, Self::Unit) => {}
            (Self::Continuous(a), Self::Continuous(b)) => a.merge(b),
            (Self::Discrete(a), Self::Discrete(b)) => {
                a.training.merge(&b.training);
                for (a, b) in a.children.iter_mut().zip(&b.children) {
                    a.merge(b);
                }
            }
            _ => unreachable!("grid compatibility already checked"),
        }
    }

    pub(super) fn encode(&self, encoder: &mut Encoder) {
        match self {
            Self::Unit => encoder.byte(0),
            Self::Continuous(grid) => {
                encoder.byte(1);
                grid.encode(encoder);
            }
            Self::Discrete(grid) => {
                encoder.byte(2);
                grid.encode(encoder);
            }
        }
    }

    pub(super) fn decode(
        decoder: &mut Decoder<'_>,
        count: u64,
        depth: usize,
    ) -> Result<Self, VegasError> {
        if depth > MAX_DEPTH {
            return Err(VegasError::InvalidSnapshot);
        }
        match decoder.byte()? {
            0 => Ok(Self::Unit),
            1 => Ok(Self::Continuous(ContinuousGrid::decode(decoder, count)?)),
            2 => Ok(Self::Discrete(DiscreteGrid::decode(decoder, count, depth)?)),
            _ => Err(VegasError::InvalidSnapshot),
        }
    }
}
