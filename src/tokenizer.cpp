// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>

namespace {

uint32_t next_utf8(std::string_view text, size_t &offset) {
    const uint8_t first = uint8_t(text[offset++]);
    if (first < 0x80) {
        return first;
    }
    int extra = 0;
    uint32_t result = 0;
    if ((first & 0xe0) == 0xc0) {
        extra = 1;
        result = first & 0x1f;
    } else if ((first & 0xf0) == 0xe0) {
        extra = 2;
        result = first & 0x0f;
    } else if ((first & 0xf8) == 0xf0) {
        extra = 3;
        result = first & 0x07;
    } else {
        return 0xfffd;
    }
    if (offset + size_t(extra) > text.size()) {
        offset = text.size();
        return 0xfffd;
    }
    for (int i = 0; i < extra; ++i) {
        const uint8_t byte = uint8_t(text[offset]);
        if ((byte & 0xc0) != 0x80) {
            return 0xfffd;
        }
        ++offset;
        result = (result << 6) | (byte & 0x3f);
    }
    return result;
}

enum class UnicodeClass : uint8_t {
    other,
    upper,        // Lu, Lt
    lower,        // Ll
    other_letter, // Lm, Lo
    mark,         // Mn, Mc, Me
    number,       // Nd, Nl, No
};

struct UnicodeRange {
    uint32_t first;
    uint32_t last;
    UnicodeClass kind;
};

constexpr UnicodeRange unicode_ranges[] = {
#include "unicode_classes.inc"
};

UnicodeClass unicode_class(uint32_t c) {
    const UnicodeRange *range = std::upper_bound(std::begin(unicode_ranges), std::end(unicode_ranges), c,
                                                 [](uint32_t value, const UnicodeRange &r) { return value < r.first; });
    if (range == std::begin(unicode_ranges) || c > (range - 1)->last) {
        return UnicodeClass::other;
    }
    return (range - 1)->kind;
}

// The pattern's \s: Unicode White_Space.
bool is_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0d) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

bool is_newline(uint32_t c) {
    return c == '\r' || c == '\n';
}

struct Character {
    uint32_t codepoint;
    size_t begin;
    size_t end;
    UnicodeClass kind;
};

std::vector<Character> characters(std::string_view text) {
    std::vector<Character> result;
    for (size_t offset = 0; offset < text.size();) {
        const size_t begin = offset;
        const uint32_t codepoint = next_utf8(text, offset);
        result.push_back({codepoint, begin, offset, unicode_class(codepoint)});
    }
    return result;
}

bool is_letter(const Character &c) {
    return c.kind == UnicodeClass::upper || c.kind == UnicodeClass::lower || c.kind == UnicodeClass::other_letter;
}
bool is_number(const Character &c) {
    return c.kind == UnicodeClass::number;
}
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}].
bool is_cased_upper(const Character &c) {
    return c.kind == UnicodeClass::upper || c.kind == UnicodeClass::other_letter || c.kind == UnicodeClass::mark;
}
bool is_cased_lower(const Character &c) {
    return c.kind == UnicodeClass::lower || c.kind == UnicodeClass::other_letter || c.kind == UnicodeClass::mark;
}
// [^\r\n\p{L}\p{N}]
bool is_word_prefix(const Character &c) {
    return !is_newline(c.codepoint) && !is_letter(c) && !is_number(c);
}
// [^\s\p{L}\p{N}]
bool is_punctuation(const Character &c) {
    return !is_space(c.codepoint) && !is_letter(c) && !is_number(c);
}

// The end of (?i:'s|'t|'re|'ve|'m|'ll|'d) at i, or i if none matches; the first alternative that matches wins.
size_t contraction_end(const std::vector<Character> &chars, size_t i) {
    if (i >= chars.size() || chars[i].codepoint != '\'') {
        return i;
    }
    auto lower = [&](size_t k) {
        const uint32_t c = k < chars.size() ? chars[k].codepoint : 0;
        return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
    };
    for (const char *suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
        size_t k = 0;
        while (suffix[k] && lower(i + 1 + k) == uint32_t(uint8_t(suffix[k]))) {
            ++k;
        }
        if (!suffix[k]) {
            return i + 1 + k;
        }
    }
    return i;
}

// The end of the pattern's first two alternatives at i, or i if neither matches:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
// Each optional prefix is tried present, then absent, as a backtracking regex engine does.
size_t word_end(const std::vector<Character> &chars, size_t i) {
    const size_t n = chars.size();
    auto run = [&](size_t from, bool (*in_class)(const Character &)) {
        while (from < n && in_class(chars[from])) {
            ++from;
        }
        return from;
    };
    const bool has_prefix = is_word_prefix(chars[i]);
    for (int alternative = 0; alternative < 2; ++alternative) {
        for (size_t start : {i + 1, i}) {
            if (start == i + 1 && !has_prefix) {
                continue;
            }
            const size_t upper_end = run(start, is_cased_upper);
            if (alternative == 0) {
                // The upper run gives back characters until one can begin the lower run.
                for (size_t split = upper_end + 1; split-- > start;) {
                    if (split < n && is_cased_lower(chars[split])) {
                        return contraction_end(chars, run(split, is_cased_lower));
                    }
                }
            } else if (upper_end > start) {
                return contraction_end(chars, run(upper_end, is_cased_lower));
            }
        }
    }
    return i;
}

// The gpt-4o pre-tokenizer pattern, matched alternative by alternative at each position as a backtracking regex
// engine matches it:
//   word alternatives (word_end) | \p{N}{1,3} | ' ?[^\s\p{L}\p{N}]+[\r\n/]*' | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> split_gpt4o(std::string_view text) {
    const std::vector<Character> chars = characters(text);
    const size_t n = chars.size();
    std::vector<std::string_view> words;
    size_t i = 0;
    while (i < n) {
        size_t end = word_end(chars, i);
        if (end == i && is_number(chars[i])) {
            while (end < n && end - i < 3 && is_number(chars[end])) {
                ++end;
            }
        }
        if (end == i) {
            size_t from = chars[i].codepoint == ' ' && i + 1 < n && is_punctuation(chars[i + 1]) ? i + 1 : i;
            while (from < n && is_punctuation(chars[from])) {
                ++from;
            }
            if (from > i && is_punctuation(chars[from - 1])) {
                while (from < n && (is_newline(chars[from].codepoint) || chars[from].codepoint == '/')) {
                    ++from;
                }
                end = from;
            }
        }
        if (end == i) {
            size_t space_end = i;
            size_t last_newline = n;
            while (space_end < n && is_space(chars[space_end].codepoint)) {
                if (is_newline(chars[space_end].codepoint)) {
                    last_newline = space_end;
                }
                ++space_end;
            }
            if (last_newline != n) {
                end = last_newline + 1; // \s*[\r\n]+ ends at the run's last newline.
            } else if (space_end == n || space_end - i < 2) {
                end = space_end; // \s+(?!\S) at the end of the text, or else \s+.
            } else {
                end = space_end - 1; // \s+(?!\S) leaves the last space to the next match.
            }
        }
        if (end == i) {
            throw std::logic_error("pre-tokenizer matched nothing");
        }
        words.emplace_back(text.data() + chars[i].begin, chars[end - 1].end - chars[i].begin);
        i = end;
    }
    return words;
}

uint32_t byte_codepoint(uint8_t byte) {
    if ((byte >= '!' && byte <= '~') || (byte >= 0xa1 && byte <= 0xac) || (byte >= 0xae)) {
        return byte;
    }
    uint32_t extra = 0;
    for (uint32_t b = 0; b < byte; ++b) {
        if (!((b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae)) {
            ++extra;
        }
    }
    return 256 + extra;
}

} // namespace

Tokenizer::Tokenizer(const std::string &hf_directory, size_t vocab_size) {
    // GPT-4o's split, which split_gpt4o implements.
    constexpr std::string_view gpt4o_pattern =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
        R"(\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    const std::string path = hf_directory + "/tokenizer.json";
    const JsonValue json = read_json_file(path);
    const JsonValue &model = json.at("model");
    const std::vector<JsonValue> &steps = json.at("pre_tokenizer").at("pretokenizers").items;
    if (model.at("type").string() != "BPE" || steps.size() != 2 || steps[0].at("type").string() != "Split" ||
        steps[0].at("pattern").at("Regex").string() != gpt4o_pattern ||
        steps[0].at("behavior").string() != "Isolated" || steps[1].at("type").string() != "ByteLevel") {
        throw std::runtime_error(path + ": only the gpt-oss gpt-4o BPE tokenizer is supported");
    }
    std::vector<std::string> tokens(vocab_size);
    std::vector<int32_t> types(vocab_size, 0);
    auto assign = [&](uint64_t id, const std::string &token, int32_t type) {
        if (id >= vocab_size || types[id] != 0) {
            throw std::runtime_error(path + ": token ID out of range or repeated: " + std::to_string(id));
        }
        tokens[id] = token;
        types[id] = type;
    };
    for (const auto &[token, id] : model.at("vocab").members) {
        assign(id.integer(), token, 1); // Normal.
    }
    for (const JsonValue &added : json.at("added_tokens").items) {
        if (added.at("special").kind != JsonValue::Kind::boolean || !added.at("special").boolean) {
            throw std::runtime_error(path + ": only special added tokens are supported");
        }
        assign(added.at("id").integer(), added.at("content").string(), 3); // Control.
    }
    for (size_t id = 0; id < vocab_size; ++id) {
        if (types[id] == 0) {
            tokens[id] = "[PAD" + std::to_string(id) + "]";
            types[id] = 5; // Unused.
        }
    }
    std::vector<std::string> merges;
    for (const JsonValue &merge : model.at("merges").items) {
        if (merge.kind == JsonValue::Kind::array && merge.items.size() == 2) {
            merges.push_back(merge.items[0].string() + " " + merge.items[1].string());
        } else {
            merges.push_back(merge.string());
        }
    }
    init(std::move(tokens), std::move(types), merges);
}

void Tokenizer::init(std::vector<std::string> tokens, std::vector<int32_t> types,
                     const std::vector<std::string> &merges) {
    token_storage_ = std::move(tokens);
    tokens_.assign(token_storage_.begin(), token_storage_.end());
    token_types_ = std::move(types);
    token_ids_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) {
        token_ids_.emplace(tokens_[i], int32_t(i));
        if (token_types_[i] != 1) {
            special_tokens_.push_back(tokens_[i]); // 1 is a normal token.
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(), [](auto a, auto b) { return a.size() > b.size(); });

    byte_decoder_.fill(-1);
    for (uint32_t byte = 0; byte < 256; ++byte) {
        const uint32_t codepoint = byte_codepoint(uint8_t(byte));
        if (codepoint >= byte_decoder_.size()) {
            throw std::runtime_error("byte decoder table is too small");
        }
        byte_decoder_[codepoint] = int16_t(byte);
        std::string piece;
        append_utf8(piece, codepoint);
        const auto it = token_ids_.find(piece);
        if (it == token_ids_.end()) {
            throw std::runtime_error("the vocabulary lacks a byte's token");
        }
        byte_tokens_[byte] = it->second;
    }

    merges_.reserve(merges.size());
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string &merge = merges[rank];
        const size_t space = merge.find(' ');
        const auto left = token_ids_.find(std::string_view(merge).substr(0, space));
        const auto right = token_ids_.find(std::string_view(merge).substr(space + 1));
        const auto merged = token_ids_.find(merge.substr(0, space) + merge.substr(space + 1));
        if (space == std::string::npos || merge.find(' ', space + 1) != std::string::npos || left == token_ids_.end() ||
            right == token_ids_.end() || merged == token_ids_.end()) {
            throw std::runtime_error("BPE merge is not a pair of vocabulary tokens: " + merge);
        }
        merges_.emplace(merge_key(left->second, right->second), Merge{int32_t(rank), merged->second});
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> output;
    size_t offset = 0;
    while (offset < text.size()) {
        size_t special_at = text.size();
        std::string_view special;
        for (std::string_view candidate : special_tokens_) {
            const size_t found = text.find(candidate, offset);
            if (found < special_at) {
                special_at = found;
                special = candidate;
            }
        }
        if (special_at > offset) {
            encode_ordinary(text.substr(offset, special_at - offset), output);
        }
        if (special.empty()) {
            break;
        }
        output.push_back(token_ids_.at(special));
        offset = special_at + special.size();
    }
    return output;
}

std::vector<int32_t> Tokenizer::encode_text(std::string_view text) const {
    std::vector<int32_t> output;
    encode_ordinary(text, output);
    return output;
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t> &output) const {
    for (const std::string_view word : split_gpt4o(text)) {
        encode_word(word, output);
    }
}

// Lowest rank first, the leftmost pair among equal ranks (one merge can apply at several places in a word), as
// Hugging Face tokenizers merges: O(n log n) in the word's length.
void Tokenizer::encode_word(std::string_view word, std::vector<int32_t> &output) const {
    struct Symbol {
        int32_t token;
        uint32_t next; // The next live symbol, or the word's size.
        uint32_t previous;
    };
    struct Candidate {
        int32_t rank;
        uint32_t left;
        bool operator>(const Candidate &other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };
    if (word.size() >= std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("word is too long to tokenize");
    }
    const uint32_t size = uint32_t(word.size());
    std::vector<Symbol> symbols(size);
    for (uint32_t i = 0; i < size; ++i) {
        symbols[i] = {byte_tokens_[uint8_t(word[i])], i + 1, i - 1};
    }
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> candidates;
    auto consider = [&](uint32_t left) {
        if (left < size && symbols[left].next < size) {
            const auto it = merges_.find(merge_key(symbols[left].token, symbols[symbols[left].next].token));
            if (it != merges_.end()) {
                candidates.push({it->second.rank, left});
            }
        }
    };
    for (uint32_t i = 0; i + 1 < size; ++i) {
        consider(i);
    }
    while (!candidates.empty()) {
        const Candidate candidate = candidates.top();
        candidates.pop();
        Symbol &left = symbols[candidate.left];
        // A candidate is stale once either symbol has merged with another; a live left symbol whose pair still has
        // this rank is the same pair, since ranks are unique.
        if (left.token < 0 || left.next >= size) {
            continue;
        }
        const auto it = merges_.find(merge_key(left.token, symbols[left.next].token));
        if (it == merges_.end() || it->second.rank != candidate.rank) {
            continue;
        }
        Symbol &right = symbols[left.next];
        left.token = it->second.token;
        right.token = -1;
        left.next = right.next;
        if (left.next < size) {
            symbols[left.next].previous = candidate.left;
        }
        if (candidate.left > 0) {
            consider(left.previous);
        }
        consider(candidate.left);
    }
    for (uint32_t i = 0; i < size; i = symbols[i].next) {
        output.push_back(symbols[i].token);
    }
}

int32_t Tokenizer::special_token(std::string_view name) const {
    const auto it = token_ids_.find(name);
    if (it == token_ids_.end() || token_types_[size_t(it->second)] == 1) {
        throw std::runtime_error("not a special token: " + std::string(name));
    }
    return it->second;
}

size_t Tokenizer::decode_to(int32_t token, char *output, size_t capacity) const {
    if (token < 0 || size_t(token) >= tokens_.size()) {
        throw std::runtime_error("token id is out of range");
    }
    if (token_types_[size_t(token)] != 1) {
        const std::string_view special = tokens_[size_t(token)];
        if (special.size() > capacity) {
            throw std::runtime_error("decoded token buffer is too small");
        }
        std::memcpy(output, special.data(), special.size());
        return special.size();
    }

    size_t size = 0;
    const std::string_view encoded = tokens_[size_t(token)];
    for (size_t offset = 0; offset < encoded.size();) {
        const uint32_t codepoint = next_utf8(encoded, offset);
        if (codepoint >= byte_decoder_.size() || byte_decoder_[codepoint] < 0) {
            throw std::runtime_error("token contains an invalid byte encoding");
        }
        if (size == capacity) {
            throw std::runtime_error("decoded token buffer is too small");
        }
        output[size++] = char(byte_decoder_[codepoint]);
    }
    return size;
}

std::string harmony_prompt(std::string_view user_prompt) {
    return "<|start|>user<|message|>" + std::string(user_prompt) + "<|end|><|start|>assistant";
}
