//! Cache discovery and working-set budgets for binary64 evaluation.

use std::num::NonZeroUsize;
use std::sync::OnceLock;

const KIB: usize = 1_024;
const MAX_STREAM_POINTS: usize = 64 * KIB;

#[derive(Clone, Copy)]
pub(super) enum PointBlock {
    Scalar = 1,
    Four = 4,
    Eight = 8,
    Sixteen = 16,
}

impl PointBlock {
    pub(super) fn limited_to(self, points: usize) -> Self {
        let limit = points.min(self as usize);
        match limit {
            16.. => Self::Sixteen,
            8.. => Self::Eight,
            4.. => Self::Four,
            _ => Self::Scalar,
        }
    }
}

/// L1 data and L2 cache capacities used to tune batch evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheGeometry {
    /// L1 data cache capacity in bytes.
    pub l1d_bytes: usize,
    /// L2 cache capacity in bytes.
    pub l2_bytes: usize,
}

impl CacheGeometry {
    /// Conservative capacities used when the platform does not report both caches.
    pub const DEFAULT: Self = Self {
        l1d_bytes: 32 * KIB,
        l2_bytes: 256 * KIB,
    };

    /// Returns the process-wide cache geometry, detected once from Linux sysfs
    /// if available or set to [`Self::DEFAULT`] otherwise.
    #[must_use]
    pub fn detect() -> Self {
        static GEOMETRY: OnceLock<CacheGeometry> = OnceLock::new();
        *GEOMETRY.get_or_init(|| {
            #[cfg(target_os = "linux")]
            if let Some(geometry) =
                linux_geometry(std::path::Path::new("/sys/devices/system/cpu/cpu0/cache"))
            {
                return geometry;
            }
            Self::DEFAULT
        })
    }

    pub(super) fn stream_points(
        self,
        variables: usize,
        slots: usize,
        threads: usize,
        parallel_threshold: usize,
    ) -> NonZeroUsize {
        let width = self.point_block(slots) as usize;
        let scratch = slots.saturating_mul(width * size_of::<f64>());
        let io_per_point = (variables + 1) * size_of::<f64>();
        // Leave half of L2 for the instruction stream and other live data.
        let worker_points = (self.l2_bytes / 2).saturating_sub(scratch) / io_per_point;
        if worker_points < width {
            return NonZeroUsize::new(worker_points.max(1)).unwrap();
        }
        let worker_points = (worker_points / width * width).min(MAX_STREAM_POINTS);
        let total = worker_points
            .saturating_mul(threads.max(1))
            .min(MAX_STREAM_POINTS);
        NonZeroUsize::new(if total < parallel_threshold {
            worker_points
        } else {
            total
        })
        .unwrap()
    }

    pub(super) fn point_block(self, slots: usize) -> PointBlock {
        [PointBlock::Sixteen, PointBlock::Eight, PointBlock::Four]
            .into_iter()
            .find(|&block| slots <= self.l1d_bytes / 2 / (block as usize * size_of::<f64>()))
            .unwrap_or(PointBlock::Scalar)
    }
}

#[cfg(target_os = "linux")]
fn linux_geometry(cache: &std::path::Path) -> Option<CacheGeometry> {
    use std::fs;

    let mut l1 = None;
    let mut l2 = None;
    for entry in fs::read_dir(cache).ok()?.flatten() {
        let name = entry.file_name();
        if !name
            .to_str()
            .and_then(|name| name.strip_prefix("index"))
            .is_some_and(|index| {
                !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit())
            })
        {
            continue;
        }
        let path = entry.path();
        let (Ok(level), Ok(kind), Ok(size)) = (
            fs::read_to_string(path.join("level")),
            fs::read_to_string(path.join("type")),
            fs::read_to_string(path.join("size")),
        ) else {
            continue;
        };
        let Some(size) = cache_bytes(&size) else {
            continue;
        };
        let detected = match (level.trim(), kind.trim()) {
            ("1", "Data") if (4 * KIB..=KIB * KIB).contains(&size) => &mut l1,
            ("2", "Unified" | "Data") if (16 * KIB..=64 * KIB * KIB).contains(&size) => &mut l2,
            _ => continue,
        };
        *detected = Some(detected.map_or(size, |previous: usize| previous.min(size)));
    }
    let (l1d_bytes, l2_bytes) = (l1?, l2?);
    (l1d_bytes <= l2_bytes).then_some(CacheGeometry {
        l1d_bytes,
        l2_bytes,
    })
}

#[cfg(target_os = "linux")]
fn cache_bytes(size: &str) -> Option<usize> {
    let size = size.trim();
    let (digits, scale) = if let Some(digits) = size.strip_suffix(['K', 'k']) {
        (digits, KIB)
    } else if let Some(digits) = size.strip_suffix(['M', 'm']) {
        (digits, KIB * KIB)
    } else {
        (size, 1)
    };
    digits.parse::<usize>().ok()?.checked_mul(scale)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    #[test]
    fn parses_binary_cache_sizes() {
        assert_eq!(
            cache_bytes(
                " 48K
"
            ),
            Some(48 * KIB)
        );
        assert_eq!(cache_bytes("2M"), Some(2 * KIB * KIB));
        assert_eq!(cache_bytes("524288"), Some(512 * KIB));
        for invalid in ["1G", "32 KB", "", "-32K", "99999999999999999999999M"] {
            assert_eq!(cache_bytes(invalid), None);
        }
    }

    #[test]
    fn picks_data_l1_and_valid_conservative_l2() {
        let root =
            std::env::temp_dir().join(format!("symrs-cache-geometry-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (index, level, kind, size) in [
            (
                "index0",
                "1
",
                "Instruction
",
                "8K
",
            ),
            (
                "index1", "1
", "Data
", "48K
",
            ),
            (
                "index2", "2
", "Unified
", "2M
",
            ),
            (
                "index3", "2
", "Data
", "512K
",
            ),
            (
                "index4", "2
", "Unified
", "64
",
            ),
            (
                "index5", "3
", "Unified
", "10M
",
            ),
            (
                "indexed", "1
", "Data
", "16K
",
            ),
        ] {
            let path = root.join(index);
            fs::create_dir(&path).unwrap();
            for (file, value) in [("level", level), ("type", kind), ("size", size)] {
                fs::write(path.join(file), value).unwrap();
            }
        }
        let geometry = linux_geometry(&root);
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(
            geometry,
            Some(CacheGeometry {
                l1d_bytes: 48 * KIB,
                l2_bytes: 512 * KIB
            })
        );
        assert_eq!(linux_geometry(Path::new("/dev/null")), None);
    }
}
