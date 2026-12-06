// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "constants.h"
#include "harmony.h"
#include "json.h"
#include "requant.h"
#include "sampling.h"
#include "simd.h"
#include "tensor.h"
#include "tt_backend.h"
#include "tt_matvec.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static_assert(TtMeshConfig{8}.valid() && TtMeshConfig{8}.chip_count() == 1 && TtMeshConfig{8}.local_shard_count() == 8);
static_assert(TtMeshConfig{32}.valid() && TtMeshConfig{32}.chip_count() == 4 &&
              TtMeshConfig{32}.local_shard_count() == 8);
static_assert(!TtMeshConfig{0}.valid() && !TtMeshConfig{1}.valid() && !TtMeshConfig{2}.valid() &&
              !TtMeshConfig{4}.valid() && !TtMeshConfig{16}.valid() && !TtMeshConfig{64}.valid());

// Hugging Face's JSON: escapes (tokenizer.json has \uXXXX and surrogate pairs), numbers, nesting, and refusals.
void test_json() {
    const JsonValue value = parse_json(
        R"({"a": [1, 2.5, -3e2, true, null], "s": "x\"\\\/\n\u00e9\ud83d\ude00", "o": {"k": 9007199254740991}})",
        "test");
    if (value.at("a").items.size() != 5 || value.at("a").items[1].number != 2.5 ||
        value.at("a").items[2].number != -300 || !value.at("a").items[3].boolean ||
        value.at("s").string() != "x\"\\/\n\xc3\xa9\xf0\x9f\x98\x80" ||
        value.at("o").at("k").integer() != 9007199254740991ull || value.find("missing")) {
        throw std::runtime_error("JSON parse mismatch");
    }
    for (const char *bad : {"{", "[1,]", "\"\\ud83d\"", "{\"a\" 1}", "1 2", "\"\\q\"", "inf", "nan", "01", "-", "+1",
                            "\"a\tb\"", "[1, Infinity]"}) {
        bool refused = false;
        try {
            parse_json(bad, "test");
        } catch (const std::runtime_error &) {
            refused = true;
        }
        if (!refused) {
            throw std::runtime_error(std::string("JSON accepted ") + bad);
        }
    }
}

// Strings written as JSON: escapes, and malformed UTF-8 as U+FFFD, always parsing back.
void test_json_string() {
    const std::pair<std::string, std::string> cases[] = {
        {"plain", "\"plain\""},
        {"q\"b\\n\n\t\x01\x7f", "\"q\\\"b\\\\n\\n\\t\\u0001\x7f\""},
        {"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x91\x8b", "\"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x91\x8b\""},
        {"a\xc3", "\"a\xef\xbf\xbd\""},
        {"\xe4\xb8x", "\"\xef\xbf\xbd\xef\xbf\xbdx\""},
        {"\xc0\xaf", "\"\xef\xbf\xbd\xef\xbf\xbd\""},
        {"\xed\xa0\x80", "\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\""},
        {"\xf4\x90\x80\x80", "\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\""},
    };
    for (const auto &[input, expected] : cases) {
        std::string written;
        append_json_string(written, input);
        if (written != expected) {
            throw std::runtime_error("JSON string written wrong for " + expected);
        }
        parse_json(written, "test");
    }
    uint64_t state = 3;
    for (size_t trial = 0; trial < 20000; ++trial) {
        std::string input;
        for (size_t i = 0; i < trial % 40; ++i) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            input.push_back(char(state >> 56));
        }
        std::string written;
        append_json_string(written, input);
        // Writing what parsed back changes nothing: the U+FFFD replacements are the only change.
        std::string again;
        append_json_string(again, parse_json(written, "test").string());
        if (again != written) {
            throw std::runtime_error("JSON string did not round-trip");
        }
    }
}

// Numbers and values written as serde_json writes them (openai-harmony prints schema defaults that way).
void test_json_writer() {
    const std::pair<std::string, std::string> cases[] = {
        {"[0, -0, -5, 3.0, 2.5, 1.50, 1E5, -0.0, 0.0001, 0.000001, 1.5e-7, 1e15, 1e16, 1e20]",
         "[0,-0.0,-5,3.0,2.5,1.5,100000.0,-0.0,0.0001,1e-6,1.5e-7,1000000000000000.0,1e16,1e20]"},
        {"[18446744073709551615, 18446744073709551616, -9223372036854775808, -9223372036854775809]",
         "[18446744073709551615,1.8446744073709552e19,-9223372036854775808,-9.223372036854776e18]"},
        {"{\"b\": [true, null], \"a\": {\"\\n\": \"\\u0001\\b\"}}",
         "{\"b\":[true,null],\"a\":{\"\\n\":\"\\u0001\\b\"}}"},
    };
    for (const auto &[input, expected] : cases) {
        std::string written;
        append_json(written, parse_json(input, "test"));
        if (written != expected) {
            throw std::runtime_error("JSON written as " + written + ", expected " + expected);
        }
    }
}

// Requests rendered as openai-harmony 0.0.8 renders the same conversations (tests/harmony_cases.jsonl, from its
// renderer): tools as TypeScript, calls, results, preambles and the analysis drop, for both APIs.
void test_harmony_render() {
    std::FILE *file = std::fopen("tests/harmony_cases.jsonl", "rb");
    if (!file) {
        throw std::runtime_error("cannot open tests/harmony_cases.jsonl");
    }
    char line[65536];
    size_t count = 0;
    while (std::fgets(line, sizeof(line), file)) {
        const JsonValue test = parse_json(line, "tests/harmony_cases.jsonl");
        const JsonValue &request = test.at("request");
        HarmonyConversation conversation =
            test.at("anthropic").boolean ? harmony_from_messages_request(request) : harmony_from_chat_request(request);
        conversation.date = request.at("date").string();
        if (harmony_render_text(conversation) != test.at("text").string()) {
            std::fclose(file);
            throw std::runtime_error("Harmony rendering differs from openai-harmony's for case " +
                                     std::to_string(count));
        }
        ++count;
    }
    std::fclose(file);
    if (count == 0) {
        throw std::runtime_error("no Harmony render cases");
    }
}

void check_close(float actual, float expected, float tolerance, const char *message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + ": got " + std::to_string(actual) + ", expected " +
                                 std::to_string(expected));
    }
}

CpuTensor tensor(std::string_view name, std::vector<uint64_t> shape, uint32_t type, const void *data) {
    return {name, std::move(shape), type, (const std::byte *)data};
}

void test_float_formats() {
    check_close(fp16_to_fp32(0x3c00), 1.0f, 0.0f, "fp16 one");
    check_close(fp16_to_fp32(0xbc00), -1.0f, 0.0f, "fp16 minus one");
    check_close(fp16_to_fp32(0x0001), std::ldexp(1.0f, -24), 0.0f, "fp16 subnormal");
    check_close(mxfp4_scale(127), 0.5f, 0.0f, "E8M0 scale");
    if (fp32_to_bf16(1.0f) != 0x3f80) {
        throw std::runtime_error("BF16 one conversion failed");
    }
    if (fp32_to_bf16(1.00390625f) != 0x3f80) {
        throw std::runtime_error("BF16 ties-to-even conversion failed");
    }
    if (fp32_to_bf16(1.005f) != 0x3f81) {
        throw std::runtime_error("BF16 round-up conversion failed");
    }
}

void test_shard_bounds() {
    for (uint32_t shards : {1u, 8u, 32u}) {
        for (uint32_t shard = 0; shard <= shards; ++shard) {
            if (tt_logits_block_bound(shard, shards) != TT_LOGITS_ROW_BLOCKS * shard / shards) {
                throw std::runtime_error("incorrect logits shard boundary");
            }
            for (uint32_t blocks : {TT_QUERY_ROW_BLOCKS, TT_KV_ROW_BLOCKS}) {
                if (tt_attention_block_bound(blocks, shard, shards) != blocks / shards * shard) {
                    throw std::runtime_error("incorrect QKV shard boundary");
                }
            }
            const uint32_t hidden = TT_DIM_ROW_BLOCKS * shard / shards;
            const uint32_t alignment = shards <= TT_MAX_SHARDS ? 4 : 1;
            const uint32_t residual = TT_DIM_ROW_BLOCKS / alignment * shard / shards * alignment;
            if (tt_hidden_block_bound(shard, shards) != hidden || tt_residual_block_bound(shard, shards) != residual) {
                throw std::runtime_error("incorrect expert shard boundary");
            }
        }
    }
    // Every expert's gate/up slices cover each chip's rows once, each shard's sit back to back in expert order, and
    // every shard holds the same number of blocks.
    for (uint32_t shards : {1u, 8u, 32u}) {
        const uint32_t peers = shards < TT_MAX_SHARDS ? shards : TT_MAX_SHARDS;
        for (uint32_t experts : {TT_GPT_OSS_20B_EXPERTS, TT_GPT_OSS_120B_EXPERTS}) {
            for (uint32_t expert = 0; expert <= experts; ++expert) {
                uint32_t owners[TT_DIM_ROW_BLOCKS] = {};
                for (uint32_t shard = 0; shard < shards; ++shard) {
                    const TtExpertSlice slice = tt_expert_hidden_slice(expert, shard, shards, peers);
                    const uint32_t chip_first = shard - shard % peers;
                    uint32_t offset = 0;
                    for (uint32_t lower = 0; lower < expert; ++lower) {
                        offset += tt_expert_hidden_slice(lower, shard, shards, peers).count;
                    }
                    if (slice.offset != offset ||
                        (expert == experts && offset != TT_DIM_ROW_BLOCKS * experts / shards) ||
                        slice.first < tt_hidden_block_bound(chip_first, shards) ||
                        slice.first + slice.count > tt_hidden_block_bound(chip_first + peers, shards)) {
                        throw std::runtime_error("incorrect expert slice");
                    }
                    for (uint32_t block = slice.first; block < slice.first + slice.count; ++block) {
                        ++owners[block];
                    }
                }
                for (uint32_t count : owners) {
                    if (count != 1u) {
                        throw std::runtime_error("expert slices overlap");
                    }
                }
            }
        }
    }
    static_assert(tt_router_shards(TT_GPT_OSS_20B_EXPERTS, 1) == 1);
    static_assert(tt_router_shards(TT_GPT_OSS_20B_EXPERTS, TT_MAX_SHARDS) == 1);
    static_assert(tt_router_shards(TT_GPT_OSS_120B_EXPERTS, 1) == 1);
    static_assert(tt_router_shards(TT_GPT_OSS_120B_EXPERTS, TT_MAX_SHARDS) == TT_MAX_SHARDS);
    const uint32_t hidden[] = {0, 22, 45, 67, 90, 112, 135, 157, 180};
    const uint32_t residual[] = {0, 20, 44, 64, 88, 112, 132, 156, 180};

    static_assert(TT_MAX_SHARDS == 8 && TT_MAX_GLOBAL_SHARDS == 32 && TT_DIM_ROW_BLOCKS == 180);
    for (uint32_t i = 0; i <= TT_MAX_SHARDS; ++i) {
        if (tt_hidden_block_bound(i, TT_MAX_SHARDS) != hidden[i] ||
            tt_residual_block_bound(i, TT_MAX_SHARDS) != residual[i]) {
            throw std::runtime_error("incorrect expert shard boundary");
        }
    }
}

float unpack_bfp8_value(uint8_t bits, uint8_t exponent) {
    const uint8_t magnitude = bits & 0x7f;
    if (!magnitude) {
        return 0.0f;
    }
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - 6);
    const float value = scale * float(magnitude);
    return (bits & 0x80) ? -value : value;
}

// MXFP4 strips pack exactly: every BFP8 value is its MXFP4 value, zeros are +0, and each section's exponent is the
// largest that holds it (its largest magnitude is 64 or more; 0 for an all-zero section). Random rows, rows of one code
// byte and the end scales, at every source offset mod 64. Scales outside 1..252 are refused.
void test_bfp8_strip() {
    constexpr int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    constexpr size_t blocks = 2880 / 32;
    if (requant_bfp8_strip_bytes != 48960) {
        throw std::runtime_error("unexpected BFP8 strip size");
    }
    std::vector<uint8_t> scales(16 * (blocks + 1) + 64), codes(16 * (blocks * 16 + 1) + 64);
    std::vector<uint8_t> strip(requant_bfp8_strip_bytes);
    uint32_t random = 7;
    for (size_t sample = 0; sample < 64; ++sample) {
        for (std::vector<uint8_t> *bytes : {&scales, &codes}) {
            for (uint8_t &value : *bytes) {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                value = uint8_t(random);
            }
        }
        const uint8_t end_scales[] = {1, 2, 3, 251, 252};
        const uint8_t fills[] = {0x00, 0x88, 0x77, 0xff, 0x11, 0x99, 0x07, 0x70};
        uint8_t *row_scales[16];
        Mxfp4StripRows rows;
        for (size_t row = 0; row < 16; ++row) {
            row_scales[row] = scales.data() + sample + row * (blocks + sample % 2);
            uint8_t *row_codes = codes.data() + sample + row * (blocks * 16 + sample % 2);
            for (size_t block = 0; block < blocks; ++block) {
                uint8_t &scale = row_scales[row][block];
                scale =
                    sample < 16 ? end_scales[(sample + row + block) % sizeof(end_scales)] : uint8_t(1 + scale % 252);
                if (sample < 8) {
                    std::memset(row_codes + block * 16, fills[sample], 16);
                }
            }
            rows.scales[row] = row_scales[row];
            rows.codes[row] = row_codes;
        }
        rows.scale_stride = 1;
        rows.code_stride = 16;
        pack_mxfp4_bfp8_strip(rows, strip.data());
        for (size_t row = 0; row < 16; ++row) {
            for (size_t section = 0; section < 2880; section += 16) {
                const uint8_t exponent = strip[section + row];
                const uint8_t *packed = strip.data() + 2880 + section * 16 + row * 16;
                uint32_t largest = 0;
                for (size_t i = 0; i < 16; ++i) {
                    const size_t block = (section + i) / 32;
                    const size_t element = (section + i) % 32;
                    const uint8_t byte = rows.codes[row][block * 16 + element / 2];
                    const float expected =
                        mxfp4_scale(rows.scales[row][block]) * float(doubled[element & 1 ? byte >> 4 : byte & 15]);
                    if (unpack_bfp8_value(packed[i], exponent) != expected || (packed[i] == 0x80)) {
                        throw std::runtime_error("BFP8 strip value differs from its MXFP4 value");
                    }
                    largest = std::max(largest, packed[i] & 0x7fu);
                }
                if (largest ? largest < 64 : exponent != 0) {
                    throw std::runtime_error("BFP8 strip section exponent is not its largest value's");
                }
            }
        }
        for (const int refused : {0, 253, 255}) {
            row_scales[sample % 16][sample % blocks] = uint8_t(refused);
            bool threw = false;
            try {
                pack_mxfp4_bfp8_strip(rows, strip.data());
            } catch (const std::runtime_error &) {
                threw = true;
            }
            if (!threw) {
                throw std::runtime_error("BFP8 strip accepted MXFP4 scale " + std::to_string(refused));
            }
        }
    }
}

void test_simd() {
    constexpr size_t lanes = sizeof(vec_u32) / sizeof(uint32_t);
    uint32_t random = 11;
    for (size_t trial = 0; trial < 20000; ++trial) {
        uint32_t a[lanes];
        uint32_t b[lanes];
        bool any_equal = false;
        for (size_t lane = 0; lane < lanes; ++lane) {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            // Every leading-zero count from 0 to 32 across the lanes and trials.
            const uint32_t zeros = uint32_t((trial + lane) % 33);
            a[lane] = zeros == 32 ? 0 : (random | 0x80000000u) >> zeros;
            b[lane] = random % 61 == 0 ? a[lane] : random * 2654435761u;
            any_equal |= a[lane] == b[lane];
        }
        const vec_u32 x = vec_load<vec_u32>(a);
        const vec_u32 y = vec_load<vec_u32>(b);
        const vec_u32 clz = vclz<32>(x);
        const vec_i32 larger = vmax(vec_i32(x), vec_i32(y));
        const vec_u32 smaller = vmin(x, y);
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (clz[lane] != uint32_t(std::countl_zero(a[lane])) || vclz<32>(a[lane]) != clz[lane] ||
                larger[lane] != std::max(int32_t(a[lane]), int32_t(b[lane])) ||
                smaller[lane] != std::min(a[lane], b[lane])) {
                throw std::runtime_error("simd lane operation differs from its scalar meaning");
            }
        }
        if (vec_any(x == y) != any_equal) {
            throw std::runtime_error("vec_any differs from a scan of the lanes");
        }
    }
    vec_u8x16 rows[16];
    for (uint32_t i = 0; i < 256; ++i) {
        rows[i / 16][i % 16] = uint8_t(i);
    }
    vec_transpose_16x16_u8(rows);
    for (uint32_t i = 0; i < 256; ++i) {
        if (rows[i % 16][i / 16] != i) {
            throw std::runtime_error("vec_transpose_16x16_u8 is not a transpose");
        }
    }
}

void test_f32_matvec_and_norm() {
    const float weights[] = {1, 2, 3, 4};
    const CpuTensor matrix = tensor("f32", {2, 2}, 0, weights);
    const float bias_values[] = {10, 20};
    const CpuTensor bias = tensor("f32-bias", {2}, 0, bias_values);
    const float input[] = {5, 6};
    float output[2];
    matvec_add_f32(matrix, bias, input, output);
    check_close(output[0], 27, 0, "F32 matvec row zero");
    check_close(output[1], 59, 0, "F32 matvec row one");

    const float norm_weights[] = {2, 3};
    const CpuTensor norm = tensor("norm", {2}, 0, norm_weights);
    const float norm_input[] = {3, 4};
    rms_norm(norm_input, norm, 0.0f, output);
    const float scale = 1.0f / std::sqrt(12.5f);
    check_close(output[0], 6 * scale, 1e-6f, "RMSNorm zero");
    check_close(output[1], 12 * scale, 1e-6f, "RMSNorm one");
}

size_t reference_argmax(const float *values, size_t count) {
    size_t best = 0;
    for (size_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

void test_first_argmax() {
    // NaNs (quiet, signaling, either sign), both zeros, infinities, denormals and ties, at lengths that end inside
    // and past the vector loops, each against the strictly-greater scan.
    const float values[] = {std::bit_cast<float>(0x7FC00000u),
                            std::bit_cast<float>(0xFFC00001u),
                            std::bit_cast<float>(0x7F800001u),
                            0.0f,
                            -0.0f,
                            INFINITY,
                            -INFINITY,
                            1.0f,
                            -1.0f,
                            std::bit_cast<float>(1u),
                            std::bit_cast<float>(0x80000001u),
                            3.0e38f};
    constexpr size_t value_count = sizeof(values) / sizeof(values[0]);
    uint64_t state = 1;
    std::vector<float> input;
    for (size_t count = 1; count <= 80; ++count) {
        input.resize(count);
        for (size_t trial = 0; trial < 2000; ++trial) {
            const size_t alphabet = 1 + trial % value_count;
            for (float &value : input) {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                value = values[(state >> 33) % alphabet];
            }
            if (first_argmax(input.data(), count) != reference_argmax(input.data(), count)) {
                throw std::runtime_error("first_argmax differs from the scan at length " + std::to_string(count));
            }
        }
    }
}

// Logits for sampling tests: a spread of values from an integer hash, so they are the same on every host.
std::vector<float> hashed_logits(size_t count, uint32_t salt) {
    std::vector<float> logits(count);
    for (size_t i = 0; i < count; ++i) {
        uint32_t h = uint32_t(i) * 2654435761u ^ salt;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        logits[i] = float(int32_t(h % 30000u) - 25000) / 1000.0f;
    }
    return logits;
}

void test_sampling() {
    // The exp: within a few float ulps of the double one, 1 at 0, and 0 below -87 and for NaN.
    uint64_t state = 7;
    for (size_t trial = 0; trial < 1000000; ++trial) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const float x = -87.0f * float(state >> 40) * 0x1p-24f;
        const double expected = std::exp(double(x));
        if (std::abs(double(Sampler::exp_nonpositive(x)) - expected) > 0x1p-21 * expected) {
            throw std::runtime_error("sampling exp is off at " + std::to_string(x));
        }
    }
    if (Sampler::exp_nonpositive(0.0f) != 1.0f || Sampler::exp_nonpositive(-87.5f) != 0.0f ||
        Sampler::exp_nonpositive(-INFINITY) != 0.0f || Sampler::exp_nonpositive(NAN) != 0.0f) {
        throw std::runtime_error("sampling exp edge cases");
    }

    // Greedy, and top_k 1, are first_argmax.
    const size_t vocabulary = 201088;
    Sampler sampler(vocabulary);
    std::vector<float> logits = hashed_logits(vocabulary, 1);
    logits[777] = 10.0f;
    logits[90000] = 10.0f;
    for (const SamplingParams params : {SamplingParams{.temperature = 0.0}, SamplingParams{.top_k = 1}}) {
        if (sampler.sample(logits.data(), params, 5) != 777) {
            throw std::runtime_error("greedy sampling is not the first largest logit");
        }
    }

    // The same tokens on every host for the same logits, parameters, seed and step.
    logits[123456] = 9.5f;
    logits[4] = 9.0f;
    const SamplingParams cases[] = {
        {.temperature = 1.0, .seed = 1},
        {.temperature = 0.7, .top_p = 0.9, .seed = 2},
        {.temperature = 1.3, .top_k = 40, .seed = 3},
        {.temperature = 1.0, .top_p = 0.5, .top_k = 3, .seed = 4},
        {.temperature = 4.0, .seed = 5},
    };
    const int32_t expected[5][6] = {
        {165774, 777, 980, 129268, 28569, 15711},    {96731, 13328, 777, 90436, 21932, 179933},
        {777, 22431, 123456, 131343, 777, 123456},   {90000, 90000, 90000, 90000, 777, 777},
        {92253, 133832, 3690, 16215, 83207, 178526},
    };
    for (size_t c = 0; c < 5; ++c) {
        for (uint64_t step = 0; step < 6; ++step) {
            const int32_t token = sampler.sample(logits.data(), cases[c], step);
            if (token != expected[c][step]) {
                throw std::runtime_error("sampling case " + std::to_string(c) + " step " + std::to_string(step) +
                                         " drew " + std::to_string(token));
            }
        }
    }

    // Frequencies against softmax(logits / T) over a small vocabulary, then restricted to the 3 likeliest (top_k), then
    // to the nucleus of top_p 0.7: {0: 2.0, 5: 1.5} under T = 1 hold 0.64 of the mass, so token 1 (1.0) joins them.
    const float small[8] = {2.0f, 1.0f, 0.0f, -1.0f, 0.5f, 1.5f, -3.0f, 0.0f};
    Sampler small_sampler(8);
    struct Case {
        SamplingParams params;
        std::array<bool, 8> allowed;
    };
    const Case small_cases[] = {
        {{.temperature = 0.7, .seed = 11}, {1, 1, 1, 1, 1, 1, 1, 1}},
        {{.temperature = 1.0, .top_k = 3, .seed = 12}, {1, 1, 0, 0, 0, 1, 0, 0}},
        {{.temperature = 1.0, .top_p = 0.7, .seed = 13}, {1, 1, 0, 0, 0, 1, 0, 0}},
    };
    constexpr size_t draws = 400000;
    for (const Case &test : small_cases) {
        std::array<double, 8> probability{};
        double sum = 0.0;
        for (size_t i = 0; i < 8; ++i) {
            probability[i] = test.allowed[i] ? std::exp(double(small[i]) / test.params.temperature) : 0.0;
            sum += probability[i];
        }
        std::array<size_t, 8> counts{};
        for (uint64_t step = 0; step < draws; ++step) {
            ++counts[size_t(small_sampler.sample(small, test.params, step))];
        }
        for (size_t i = 0; i < 8; ++i) {
            const double p = probability[i] / sum;
            const double sigma = std::sqrt(p * (1.0 - p) / double(draws));
            if (std::abs(double(counts[i]) / double(draws) - p) > 5.0 * sigma + 1e-9) {
                throw std::runtime_error("sampling frequency of token " + std::to_string(i) + " is off");
            }
        }
    }

    for (const SamplingParams bad :
         {SamplingParams{.temperature = -1.0}, SamplingParams{.temperature = NAN}, SamplingParams{.temperature = 1e-9},
          SamplingParams{.top_p = 0.0}, SamplingParams{.top_p = 1.5}}) {
        bool refused = false;
        try {
            sampler.sample(logits.data(), bad, 0);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        if (!refused) {
            throw std::runtime_error("sampling accepted invalid parameters");
        }
    }
}

// Generated Harmony pieces ("<|...|>" special, anything else text) into deltas, one push at a time.
std::string harmony_stream(const std::vector<std::string> &pieces, HarmonyStream::State *final_state) {
    HarmonyStream stream;
    std::string result;
    std::vector<HarmonyStream::Delta> deltas;
    auto flush = [&] {
        for (const HarmonyStream::Delta &delta : deltas) {
            const char *names[] = {"R", "T", "C", "A"};
            result += std::string(names[size_t(delta.kind)]) + "[" + delta.text + "]";
        }
        deltas.clear();
    };
    for (const std::string &piece : pieces) {
        if (piece.size() > 4 && piece.substr(0, 2) == "<|" && piece.substr(piece.size() - 2) == "|>") {
            stream.push_special(piece, deltas);
        } else {
            stream.push_text(piece, deltas);
        }
        flush();
    }
    stream.finish(deltas);
    flush();
    *final_state = stream.state();
    return result;
}

void test_harmony_stream() {
    using State = HarmonyStream::State;
    struct Case {
        std::vector<std::string> pieces;
        std::string expected;
        State state;
    };
    const Case cases[] = {
        {{"<|channel|>", "analysis", "<|message|>", "Think", "ing.", "<|end|>", "<|start|>", "assistant", "<|channel|>",
          "final", "<|message|>", "Hel", "lo", "<|return|>"},
         "R[Think]R[ing.]T[Hel]T[lo]",
         State::done},
        // A character split across tokens waits for its last byte.
        {{"<|channel|>", "final", "<|message|>", "caf\xc3", "\xa9!", "\xe4\xb8", "\xad", "<|return|>"},
         "T[caf]T[\xc3\xa9!]T[\xe4\xb8\xad]",
         State::done},
        // Tool calls, the recipient after the channel or after the role.
        {{"<|channel|>", "commentary to=functions.Bash ", "<|constrain|>", "json", "<|message|>",
          "{\"command\":", " \"ls\"}", "<|call|>"},
         "C[functions.Bash]A[{\"command\":]A[ \"ls\"}]",
         State::call},
        {{"<|channel|>", "analysis", "<|message|>", "x", "<|end|>", "<|start|>", "assistant to=functions.Read",
          "<|channel|>", "commentary json", "<|message|>", "{}", "<|call|>"},
         "R[x]C[functions.Read]A[{}]",
         State::call},
        // Commentary to no one is text; the end of generation lets held bytes go.
        {{"<|channel|>", "commentary", "<|message|>", "Let me look.", "\xe2\x82"},
         "T[Let me look.]T[\xe2\x82]",
         State::open},
        // What Harmony doesn't allow.
        {{"<|channel|>", "final", "<|return|>"}, "", State::invalid},
        {{"<|channel|>", "final", "<|message|>", "a", "<|end|>", "b"}, "T[a]", State::invalid},
        {{"<|channel|>", "final", "<|message|>", "a", "<|call|>"}, "T[a]", State::invalid},
        {{"<|channel|>", "analysis", "<|message|>", "a", "<|end|>", "<|start|>", "user", "<|message|>"},
         "R[a]",
         State::invalid},
        {{"<|channel|>", "final", "<|message|>", "a", "<|return|>", "b"}, "T[a]", State::invalid},
    };
    for (const Case &test : cases) {
        State state;
        const std::string actual = harmony_stream(test.pieces, &state);
        if (actual != test.expected || state != test.state) {
            throw std::runtime_error("Harmony stream gave " + actual + " for " + test.expected);
        }
    }
}

void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// The results' digest is the same on every host.
void test_proxy_matvec() {
    std::vector<uint8_t> bf16(TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES);
    std::vector<uint8_t> bfp8(TT_BFP8_STRIP_BYTES);
    std::vector<uint32_t> b(TT_MVMUL_K_TILES * 16);
    uint32_t random = 1;
    const auto next = [&]() {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        return random;
    };
    uint32_t digest = 0;
    for (size_t sample = 0; sample < 16; ++sample) {
        for (uint8_t &value : bf16) {
            value = uint8_t(next());
        }
        for (uint8_t &value : bfp8) {
            value = uint8_t(next());
        }
        for (uint32_t &value : b) {
            value = (next() & 0xffffu) << 3;
        }
        // Include zeros, normal values, and signed/exceptional encodings in addition to random data.
        if (sample < 4) {
            const uint8_t fill[] = {0, 0x80, 0x3f, 0xff};
            std::memset(bf16.data(), fill[sample], bf16.size());
            std::memset(bfp8.data(), fill[sample], bfp8.size());
        }
        uint32_t reference[2][16] = {};
        const size_t k_tiles = sample % 2 ? TT_MVMUL_K_TILES : 4;
        tt_matvec_bf16(bf16.data(), b.data(), k_tiles, reference);
        for (const auto &chain : reference) {
            for (uint32_t value : chain) {
                digest = digest * 31 + value;
            }
        }
        std::memset(reference, 0, sizeof(reference));
        tt_matvec_bfp8(bfp8.data(), b.data(), reference);
        for (const auto &chain : reference) {
            for (uint32_t value : chain) {
                digest = digest * 31 + value;
            }
        }
    }
    if (digest != 0xac18c694u) {
        char message[64];
        std::snprintf(message, sizeof(message), "proxy matvec digest %08x, expected ac18c694", digest);
        throw std::runtime_error(message);
    }
}

void test_mxfp4() {
    constexpr size_t n = 2880;
    constexpr size_t blocks = n / 32;
    std::vector<uint8_t> scales(2 * n * blocks, 0), codes(2 * n * blocks * 16, 0);
    std::vector<float> biases(2 * n, 0.25f);
    std::vector<float> input(n, 0.5f), output(n);
    std::fill(scales.begin() + n * blocks, scales.end(), 127);
    std::fill(codes.begin() + n * blocks * 16, codes.end(), 0x21);
    Mxfp4Matrix matrix;
    matrix.scales = scales.data();
    matrix.codes = codes.data();
    matrix.scale_row_bytes = blocks;
    matrix.code_row_bytes = blocks * 16;
    matrix.scale_stride = 1;
    matrix.code_stride = 16;
    const CpuTensor bias{"bias", {n, 2}, tensor_f32, (const std::byte *)biases.data()};
    matvec_add_mxfp4_2880(matrix, bias, input.data(), output.data(), 1);
    for (float value : output) {
        check(value == 1080.25f, "MXFP4 matvec mismatch");
    }
    for (size_t count : {size_t(3), size_t(16), size_t(17)}) {
        std::vector<size_t> tokens(count);
        std::vector<float> transposed(n * count), workspace(4 * count);
        output.assign((count + 1) * n, -1.0f);
        for (size_t s = 0; s < count; ++s) {
            tokens[s] = count - s;
            for (size_t k = 0; k < n; ++k) {
                transposed[k * count + s] = float(s + 1) * 0.5f;
            }
        }
        matmul_add_mxfp4_selected_transposed(matrix, bias, transposed.data(), tokens.data(), count, output.data(),
                                             workspace.data(), 1);
        for (size_t row = 0; row < n; ++row) {
            check(output[row] == -1.0f, "MXFP4 scatter overwrote unselected token");
            for (size_t s = 0; s < count; ++s) {
                check(output[tokens[s] * n + row] == 1080.0f * float(s + 1) + 0.25f, "MXFP4 matmul mismatch");
            }
        }
    }
}

// Random expert matrices as the checkpoint stores gate and up (each on alternate rows of a doubled stack): both kernels
// agree with the values decoded one by one, summed in double.
void test_mxfp4_random() {
    constexpr int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    constexpr size_t n = 2880;
    constexpr size_t blocks = n / 32;
    constexpr size_t tokens = 17;
    std::vector<uint8_t> scales(2 * 2 * n * blocks), codes(2 * 2 * n * blocks * 16);
    uint32_t random = 3;
    for (std::vector<uint8_t> *bytes : {&scales, &codes}) {
        for (uint8_t &value : *bytes) {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            value = uint8_t(random);
        }
    }
    for (uint8_t &scale : scales) {
        scale = uint8_t(100 + scale % 40);
    }
    std::vector<float> biases(2 * n, 0.5f), input(tokens * n), transposed(tokens * n), workspace(4 * tokens);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i % 23) - 11) * 0.125f;
    }
    const CpuTensor bias{"bias", {n, 2}, tensor_f32, (const std::byte *)biases.data()};
    std::vector<float> a(tokens * n), b(tokens * n);
    std::vector<size_t> selected(tokens);
    for (size_t s = 0; s < tokens; ++s) {
        selected[s] = s;
    }
    transpose_selected(input.data(), selected.data(), tokens, transposed.data());
    for (size_t offset = 0; offset < 2; ++offset) {
        Mxfp4Matrix matrix;
        matrix.scales = scales.data();
        matrix.codes = codes.data();
        matrix.scale_row_bytes = blocks;
        matrix.code_row_bytes = blocks * 16;
        matrix.scale_stride = 1;
        matrix.code_stride = 16;
        matrix.expert_rows = 2 * n;
        matrix.row_step = 2;
        matrix.row_offset = offset;
        matvec_add_mxfp4_2880(matrix, bias, input.data(), a.data(), 1);
        matmul_add_mxfp4_selected_transposed(matrix, bias, transposed.data(), selected.data(), tokens, b.data(),
                                             workspace.data(), 1);
        for (size_t row = 0; row < n; ++row) {
            const uint8_t *row_scales = matrix.row_scales(1, row);
            const uint8_t *row_codes = matrix.row_codes(1, row);
            double sum = 0.5;
            double magnitude = 0.5;
            for (size_t k = 0; k < n; ++k) {
                const uint8_t byte = row_codes[k / 32 * 16 + k % 32 / 2];
                const double product = double(mxfp4_scale(row_scales[k / 32])) *
                                       double(doubled[k & 1 ? byte >> 4 : byte & 15]) * double(input[k]);
                sum += product;
                magnitude += std::fabs(product);
            }
            check_close(a[row], float(sum), float(magnitude * 1.0e-6), "MXFP4 matvec");
            check_close(b[row], float(sum), float(magnitude * 1.0e-6), "MXFP4 matmul");
        }
    }
}

} // namespace

int main() {
    try {
        test_json();
        test_json_string();
        test_json_writer();
        test_float_formats();
        test_simd();
        test_shard_bounds();
        test_bfp8_strip();
        test_f32_matvec_and_norm();
        test_first_argmax();
        test_sampling();
        test_harmony_stream();
        test_harmony_render();
        test_proxy_matvec();
        test_mxfp4();
        test_mxfp4_random();
    } catch (const std::exception &error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return 1;
    }
}
