// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

class Tokenizer;

// What serve runs the model on: one context of positions 0 to context() - 1, whose K/V the engine keeps between
// calls. prefill computes positions [position, position + count) from tokens and decode one position; each returns
// the FP32 logits of its last position (prefill only if asked), valid until the next call.
class ServeEngine {
  public:
    virtual ~ServeEngine() = default;
    virtual size_t context() const = 0;
    virtual size_t vocabulary() const = 0;
    // The most tokens one prefill call should take, so the server can do other work between calls.
    virtual size_t prefill_tokens_per_call() const = 0;
    // Where a new prompt can continue the held context, given that `common` of its first tokens equal those of the
    // `held` positions computed so far: positions from the returned one on are computed again (at most common).
    virtual size_t resume_point(size_t common, size_t held) const = 0;
    virtual const float *prefill(const int32_t *tokens, size_t count, size_t position, bool logits) = 0;
    virtual const float *decode(int32_t token, size_t position) = 0;
};

// For tests with no model: every request is answered with the same short Harmony reply (reasoning, then text), its
// tokens given logits of 0 against -1000 for all others, so any sampling draws them; a prompt that offers a tool
// get_weather and holds fewer than two tool calls is answered with reasoning and a call to it instead. It takes 64
// prompt tokens a prefill call, so long prompts take several.
std::unique_ptr<ServeEngine> make_fake_engine(const Tokenizer &tokenizer, size_t context);

struct ServeOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 8000; // 0: any free port (the one chosen is printed)
    // HTTP on stdin and stdout instead of a socket, one connection, for tests and transcript replays where there is
    // no network at all (a pool task has no loopback).
    bool stdio = false;
    std::string api_key; // Empty: no Authorization needed.
};

// Serves HTTP/1.1 on options.host until SIGINT or SIGTERM: GET /health, GET /v1/models, POST
// /v1/chat/completions (OpenAI), POST /v1/messages and /v1/messages/count_tokens (Anthropic).
// One thread; prints "serve: listening on HOST:PORT" once the socket is ready. Returns the process exit status.
int run_serve(const ServeOptions &options, const Tokenizer &tokenizer, ServeEngine &engine);
