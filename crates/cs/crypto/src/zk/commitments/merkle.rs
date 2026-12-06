//! Authenticated evaluation-word commitments for the FRI oracle.

pub type FriDigest = [u8; 32];

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Opening {
    value: u64,
    path: Vec<FriDigest>,
}

impl Opening {
    pub(super) fn authenticate(
        &self,
        hash: &impl Fn(&[u8]) -> FriDigest,
        root: FriDigest,
        mut index: usize,
        depth: usize,
    ) -> Option<u64> {
        if self.path.len() != depth {
            return None;
        }
        let mut digest = leaf(hash, self.value);
        for &peer in &self.path {
            digest = if index.is_multiple_of(2) {
                node(hash, digest, peer)
            } else {
                node(hash, peer, digest)
            };
            index /= 2;
        }
        (digest == root).then_some(self.value)
    }
}

pub(super) struct MerkleTree(Vec<Vec<FriDigest>>);

impl MerkleTree {
    pub(super) fn new(values: &[u64], hash: &impl Fn(&[u8]) -> FriDigest) -> Self {
        let mut layers = vec![values.iter().map(|&v| leaf(hash, v)).collect::<Vec<_>>()];
        while layers.last().unwrap().len() > 1 {
            layers.push(
                layers
                    .last()
                    .unwrap()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| node(hash, pair[0], pair[1]))
                    .collect(),
            );
        }
        Self(layers)
    }

    pub(super) fn root(&self) -> FriDigest {
        self.0.last().unwrap()[0]
    }

    pub(super) fn open(&self, values: &[u64], mut index: usize) -> Opening {
        let value = values[index];
        let path = self
            .0
            .iter()
            .take(self.0.len() - 1)
            .map(|layer| {
                let peer = layer[index ^ 1];
                index /= 2;
                peer
            })
            .collect();
        Opening { value, path }
    }
}

fn leaf(hash: &impl Fn(&[u8]) -> FriDigest, value: u64) -> FriDigest {
    let mut bytes = [0; 9];
    bytes[1..].copy_from_slice(&value.to_le_bytes());
    hash(&bytes)
}

fn node(hash: &impl Fn(&[u8]) -> FriDigest, left: FriDigest, right: FriDigest) -> FriDigest {
    let mut bytes = [1; 65];
    bytes[1..33].copy_from_slice(&left);
    bytes[33..].copy_from_slice(&right);
    hash(&bytes)
}
