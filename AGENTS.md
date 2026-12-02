Goal: simple, readable `tt-lab` implementation for running gpt-oss-20b/120b (OpenAI's checkpoints),
with a narrow TT Blackhole backend for bring-up and tensor experiments.

Style: gnu++20, mostly C-like, Linux/x86_64 first, no threads. Intrinsics only for isolated measured hot kernels.

Allocate dynamic memory at startup only; no inner-loop or decode-path allocation in normal inference.

K&R braces, 4 spaces. Always brace control flow, one statement per line. Prefer `float(x)` casts; use C-style casts for pointers.

Run `clang-format` on touched C/C++ sources before finishing code changes.

Keep dependencies minimal. No Python runtime dependency for the installed program, no frameworks, no compute libraries, and no hidden service layer.

TT backend scope: BH only, gpt-oss-20b on one chip with eight Tensix tiles, either model on four
chips with 64 tiles a chip (eight workers, each with seven helpers) over PCIe peer-to-peer, one
BRISC per tile, host tokenizer, `--hf` weights. Maintain the CPU path, host-side device proxy,
`ttsim` path and silicon path as related pieces of the same backend. Simulator/device must bit-match
the device proxy (a model of the device's arithmetic); the CPU model is the one reference, and
`--device-proxy --check` measures the proxy's divergence from it.