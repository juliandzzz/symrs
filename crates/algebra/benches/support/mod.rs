pub(super) fn requested() -> bool {
    // Cargo supplies --bench; test --all-targets also executes harness-free targets without it.
    std::env::args_os().skip(1).any(|arg| arg == "--bench")
}
