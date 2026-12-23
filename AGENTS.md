Goal: simple, readable `tt-lab` implementation for running gpt-oss-20b/120b (OpenAI's checkpoints),
with a narrow TT Blackhole backend for bring-up and tensor experiments.

Style: stable Rust, plain and explicit (functions, structs and loops; few traits, generics or macros), no threads.
Intrinsics only for isolated measured hot kernels, each with a portable fallback.

Platforms: Linux. x86_64 is the main host; aarch64 and riscv64 hosts must work too, slower is fine, catastrophically
slow is not.

Allocate dynamic memory at startup only; no inner-loop or decode-path allocation in normal inference.

Rust: rustfmt with the repo's rustfmt.toml (120 columns). Python: 4 spaces, lines up to 120 columns.

Keep dependencies minimal. No Python runtime dependency for the installed program, no frameworks, no compute libraries, and no hidden service layer.

TT backend scope: BH only, gpt-oss-20b on one chip or either model on four chips over PCIe peer-to-peer,
96 / 88 Tensix tiles a chip on one / four chips (eight workers with 11 / 10 helpers), one BRISC per tile, host tokenizer,
`--hf` weights. Maintain the CPU path, host-side device proxy, `ttsim` path and silicon path as related
pieces of the same backend. Simulator/device must bit-match the device proxy (a model of the device's
arithmetic); the CPU model is the one reference, and `--device-proxy --check` measures the proxy's
divergence from it.
