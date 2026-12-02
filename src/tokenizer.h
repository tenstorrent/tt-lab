// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class Tokenizer {
  public:
    // The tokenizer.json of a Hugging Face gpt-oss checkpoint, with IDs past its last token up to vocab_size filled
    // as "[PAD<id>]" (unused).
    Tokenizer(const std::string &hf_directory, size_t vocab_size);

    // Special tokens' text (as "<|end|>") becomes the special token.
    std::vector<int32_t> encode(std::string_view text) const;
    // Special tokens' text is ordinary text: for text from outside, as a chat message's content, which mustn't be able
    // to end its message or start another.
    std::vector<int32_t> encode_text(std::string_view text) const;
    size_t decode_to(int32_t token, char *output, size_t capacity) const;
    // Whether a token is a special (control) token, which decode_to gives as its name.
    bool is_special(int32_t token) const {
        return token >= 0 && size_t(token) < token_types_.size() && token_types_[size_t(token)] != 1;
    }
    // The ID of a special token named by its text, as "<|end|>".
    int32_t special_token(std::string_view name) const;

  private:
    void init(std::vector<std::string> tokens, std::vector<int32_t> types, const std::vector<std::string> &merges);

    std::vector<std::string> token_storage_;
    std::vector<std::string_view> tokens_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string_view, int32_t> token_ids_;
    struct Merge {
        int32_t rank;
        int32_t token;
    };
    static uint64_t merge_key(int32_t left, int32_t right) {
        return uint64_t(uint32_t(left)) << 32 | uint32_t(right);
    }
    std::unordered_map<uint64_t, Merge> merges_;
    std::array<int32_t, 256> byte_tokens_;
    std::vector<std::string_view> special_tokens_;
    std::array<int16_t, 512> byte_decoder_;

    void encode_ordinary(std::string_view text, std::vector<int32_t> &output) const;
    void encode_word(std::string_view word, std::vector<int32_t> &output) const;
};

std::string harmony_prompt(std::string_view user_prompt);
