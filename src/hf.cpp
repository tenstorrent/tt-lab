// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "hf.h"

#include "json.h"

#include <bit>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

HfConfig read_hf_config(const std::string &directory) {
    const std::string path = directory + "/config.json";
    const JsonValue config = read_json_file(path);
    auto number = [&](const JsonValue &value, std::string_view key) {
        const JsonValue &member = value.at(key);
        if (member.kind != JsonValue::Kind::number) {
            throw std::runtime_error(path + ": " + std::string(key) + " is not a number");
        }
        return member.number;
    };
    const JsonValue &rope = config.at("rope_scaling");
    const bool fixed = config.at("model_type").string() == "gpt_oss" && number(config, "hidden_size") == 2880 &&
                       number(config, "intermediate_size") == 2880 && number(config, "head_dim") == 64 &&
                       number(config, "num_attention_heads") == 64 && number(config, "num_key_value_heads") == 8 &&
                       number(config, "num_experts_per_tok") == 4 && number(config, "sliding_window") == 128 &&
                       number(config, "rope_theta") == 150000 && number(config, "rms_norm_eps") == 1e-5 &&
                       number(config, "swiglu_limit") == 7 && rope.at("rope_type").string() == "yarn" &&
                       number(rope, "factor") == 32 && number(rope, "beta_fast") == 32 &&
                       number(rope, "beta_slow") == 1 && number(rope, "original_max_position_embeddings") == 4096 &&
                       rope.at("truncate").kind == JsonValue::Kind::boolean && !rope.at("truncate").boolean &&
                       config.at("quantization_config").at("quant_method").string() == "mxfp4";
    const std::vector<JsonValue> &layer_types = config.at("layer_types").items;
    for (size_t i = 0; i < layer_types.size(); ++i) {
        if (layer_types[i].string() != (i % 2 ? "full_attention" : "sliding_attention")) {
            throw std::runtime_error(path + ": layers must alternate sliding and full attention");
        }
    }
    HfConfig result;
    result.layers = config.at("num_hidden_layers").integer();
    result.experts = config.at("num_local_experts").integer();
    result.eos_token_id = int32_t(config.at("eos_token_id").integer());
    result.vocab_size = config.at("vocab_size").integer();
    const bool model = (result.layers == 24 && result.experts == 32) || (result.layers == 36 && result.experts == 128);
    if (!fixed || !model || result.vocab_size != 201088 || layer_types.size() != result.layers) {
        throw std::runtime_error(path + ": only gpt-oss-20b and gpt-oss-120b are supported");
    }
    return result;
}

struct HfWeights::Source {
    enum class Kind {
        linear,
        tensix,
        experts
    };

    Kind kind = Kind::linear;
    const SafetensorsTensor *values = nullptr; // BF16 or F32 values, or an expert matrix's code blocks.
    const SafetensorsTensor *scales = nullptr; // Experts only.
    // The record's rows x columns matrix: row r, column c is the source's row r * row_step + row_offset (per expert
    // for experts), element c * column_step + column_offset.
    size_t rows = 0;
    size_t columns = 0;
    size_t row_step = 1;
    size_t row_offset = 0;
    size_t column_step = 1;
    size_t column_offset = 0;

    void bf16_row(size_t row, uint16_t *output) const {
        const size_t source_columns = size_t(values->shape.back());
        const size_t first = (row * row_step + row_offset) * source_columns + column_offset;
        const bool bf16 = values->dtype == "BF16";
        if (bf16 && column_step == 1) {
            std::memcpy(output, values->data + first * 2, columns * 2);
            return;
        }
        for (size_t c = 0; c < columns; ++c) {
            const size_t index = first + c * column_step;
            if (bf16) {
                std::memcpy(&output[c], values->data + index * 2, 2);
            } else {
                float value;
                std::memcpy(&value, values->data + index * 4, 4);
                output[c] = fp32_to_bf16(value);
            }
        }
    }
};

namespace {

const SafetensorsTensor &require_tensor(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                        std::initializer_list<uint64_t> shape, bool codes = false) {
    const SafetensorsTensor *tensor = checkpoint.tensor(name);
    const bool dtype = codes ? tensor && tensor->dtype == "U8" : tensor && tensor->dtype != "U8";
    if (!dtype || tensor->shape != std::vector<uint64_t>(shape)) {
        throw std::runtime_error("checkpoint tensor missing or of unexpected type or shape: " + name);
    }
    return *tensor;
}

} // namespace

HfWeights::HfWeights(const std::string &directory)
    : config_(read_hf_config(directory)), checkpoint_(directory.c_str()) {
    constexpr uint64_t dim = 2880;
    constexpr uint64_t vocab = 201088;
    const uint64_t experts = config_.experts;
    auto add = [&](std::string name, uint32_t format, std::vector<uint64_t> shape, Source source) {
        Record record{std::move(name), format, std::move(shape), 0};
        record.size = source.kind == Source::Kind::experts
                          ? experts * (dim / requant_bfp8_strip_rows) * requant_bfp8_strip_bytes
                          : uint64_t(source.rows) * source.columns * sizeof(uint16_t);
        records_.push_back(std::move(record));
        sources_.push_back(source);
    };
    // A BF16 or F32 matrix of rows x columns, row-major.
    auto matrix = [&](Source::Kind kind, const std::string &name, uint64_t rows, uint64_t columns) {
        Source source;
        source.kind = kind;
        source.values = columns == 1 ? &require_tensor(checkpoint_, name, {rows})
                                     : &require_tensor(checkpoint_, name, {rows, columns});
        source.rows = columns == 1 ? 1 : rows;
        source.columns = columns == 1 ? rows : columns;
        return source;
    };
    constexpr Source::Kind linear = Source::Kind::linear;
    constexpr Source::Kind tensix = Source::Kind::tensix;
    add("output.weight", weight_format_bf16_tensix, {dim, vocab}, matrix(tensix, "lm_head.weight", vocab, dim));
    add("output_norm.weight", weight_format_bf16_linear, {dim}, matrix(linear, "model.norm.weight", dim, 1));
    add("token_embd.weight", weight_format_bf16_linear, {dim, vocab},
        matrix(linear, "model.embed_tokens.weight", vocab, dim));
    for (size_t layer = 0; layer < config_.layers; ++layer) {
        const std::string g = "blk." + std::to_string(layer) + ".";
        const std::string h = "model.layers." + std::to_string(layer) + ".";
        const std::string attention = h + "self_attn.";
        const std::string mlp = h + "mlp.experts.";
        // gate_up_proj interleaves the two: gate on even rows (and bias elements), up on odd ones.
        auto gate_up_bias = [&](size_t parity) {
            Source source;
            source.values = &require_tensor(checkpoint_, mlp + "gate_up_proj_bias", {experts, 2 * dim});
            source.rows = experts;
            source.columns = dim;
            source.column_step = 2;
            source.column_offset = parity;
            return source;
        };
        auto expert_matrix = [&](const std::string &name, size_t step, size_t offset) {
            Source source;
            source.kind = Source::Kind::experts;
            source.values =
                &require_tensor(checkpoint_, mlp + name + "_blocks", {experts, step * dim, dim / 32, 16}, true);
            source.scales = &require_tensor(checkpoint_, mlp + name + "_scales", {experts, step * dim, dim / 32}, true);
            source.rows = dim;
            source.columns = dim;
            source.row_step = step;
            source.row_offset = offset;
            return source;
        };
        const std::vector<uint64_t> per_expert = {dim, experts};
        const std::vector<uint64_t> expert_weight = {dim, dim, experts};
        add(g + "attn_k.bias", weight_format_bf16_linear, {512}, matrix(linear, attention + "k_proj.bias", 512, 1));
        add(g + "attn_k.weight", weight_format_bf16_tensix, {dim, 512},
            matrix(tensix, attention + "k_proj.weight", 512, dim));
        add(g + "attn_norm.weight", weight_format_bf16_linear, {dim},
            matrix(linear, h + "input_layernorm.weight", dim, 1));
        add(g + "attn_output.bias", weight_format_bf16_linear, {dim},
            matrix(linear, attention + "o_proj.bias", dim, 1));
        add(g + "attn_output.weight", weight_format_bf16_tensix, {4096, dim},
            matrix(tensix, attention + "o_proj.weight", dim, 4096));
        add(g + "attn_q.bias", weight_format_bf16_linear, {4096}, matrix(linear, attention + "q_proj.bias", 4096, 1));
        add(g + "attn_q.weight", weight_format_bf16_tensix, {dim, 4096},
            matrix(tensix, attention + "q_proj.weight", 4096, dim));
        add(g + "attn_sinks.weight", weight_format_bf16_linear, {64}, matrix(linear, attention + "sinks", 64, 1));
        add(g + "attn_v.bias", weight_format_bf16_linear, {512}, matrix(linear, attention + "v_proj.bias", 512, 1));
        add(g + "attn_v.weight", weight_format_bf16_tensix, {dim, 512},
            matrix(tensix, attention + "v_proj.weight", 512, dim));
        add(g + "ffn_down_exps.bias", weight_format_bf16_linear, per_expert,
            matrix(linear, mlp + "down_proj_bias", experts, dim));
        add(g + "ffn_down_exps.weight.bfp8", weight_format_bfp8_strip, expert_weight, expert_matrix("down_proj", 1, 0));
        add(g + "ffn_gate_exps.bias", weight_format_bf16_linear, per_expert, gate_up_bias(0));
        add(g + "ffn_gate_exps.weight.bfp8", weight_format_bfp8_strip, expert_weight,
            expert_matrix("gate_up_proj", 2, 0));
        add(g + "ffn_gate_inp.bias", weight_format_bf16_linear, {experts},
            matrix(linear, h + "mlp.router.bias", experts, 1));
        add(g + "ffn_gate_inp.weight", weight_format_bf16_tensix, {dim, experts},
            matrix(tensix, h + "mlp.router.weight", experts, dim));
        add(g + "ffn_up_exps.bias", weight_format_bf16_linear, per_expert, gate_up_bias(1));
        add(g + "ffn_up_exps.weight.bfp8", weight_format_bfp8_strip, expert_weight,
            expert_matrix("gate_up_proj", 2, 1));
        add(g + "post_attention_norm.weight", weight_format_bf16_linear, {dim},
            matrix(linear, h + "post_attention_layernorm.weight", dim, 1));
    }

    // A load converts each record once, in this order, so a converted tensor's pages are dropped after its last
    // record and the load's footprint stays about one tensor. Tensors used in place stay mapped. The device proxy's
    // per-expert conversions read the expert tensors again later, from the page cache.
    std::unordered_map<const SafetensorsTensor *, size_t> last_reader;
    std::unordered_set<const SafetensorsTensor *> in_place;
    for (size_t i = 0; i < records_.size(); ++i) {
        if (view(i)) {
            in_place.insert(sources_[i].values);
            continue;
        }
        for (const SafetensorsTensor *tensor : {sources_[i].values, sources_[i].scales}) {
            if (tensor) {
                last_reader[tensor] = i;
            }
        }
    }
    released_after_.resize(records_.size());
    for (size_t i = 0; i < records_.size(); ++i) {
        for (const SafetensorsTensor *tensor : {sources_[i].values, sources_[i].scales}) {
            if (tensor && !in_place.contains(tensor) && last_reader[tensor] == i) {
                released_after_[i].push_back(tensor);
            }
        }
    }
}

HfWeights::~HfWeights() = default;

const std::byte *HfWeights::view(size_t i) const {
    const Source &source = sources_[i];
    const bool rows_as_stored =
        source.row_step == 1 && source.column_step == 1 && source.columns == size_t(source.values->shape.back());
    return source.kind == Source::Kind::linear && source.values->dtype == "BF16" && rows_as_stored ? source.values->data
                                                                                                   : nullptr;
}

void HfWeights::convert(size_t i, const ByteSink &sink) const {
    const Source &source = sources_[i];
    if (source.kind == Source::Kind::experts) {
        for (size_t expert = 0; expert < config_.experts; ++expert) {
            convert_expert(i, expert, sink);
        }
    } else {
        const Bf16RowSource rows = [&source](size_t row, uint16_t *values) { source.bf16_row(row, values); };
        if (source.kind == Source::Kind::tensix) {
            convert_bf16_tensix(source.rows, source.columns, rows, sink);
        } else {
            convert_bf16_linear(source.rows, source.columns, rows, sink);
        }
    }
    for (const SafetensorsTensor *tensor : released_after_[i]) {
        checkpoint_.release(*tensor);
    }
}

Mxfp4Matrix HfWeights::expert_matrix(size_t i) const {
    const Source &source = sources_[i];
    if (source.kind != Source::Kind::experts) {
        throw std::runtime_error("not an expert record: " + records_[i].name);
    }
    Mxfp4Matrix matrix;
    matrix.scales = (const uint8_t *)source.scales->data;
    matrix.codes = (const uint8_t *)source.values->data;
    matrix.scale_row_bytes = source.columns / 32;
    matrix.code_row_bytes = source.columns / 32 * 16;
    matrix.scale_stride = 1;
    matrix.code_stride = 16;
    matrix.expert_rows = size_t(source.values->shape[1]);
    matrix.row_step = source.row_step;
    matrix.row_offset = source.row_offset;
    return matrix;
}

void HfWeights::convert_expert(size_t i, size_t expert, const ByteSink &sink) const {
    if (expert >= config_.experts) {
        throw std::runtime_error("expert out of range: " + records_[i].name);
    }
    const Mxfp4Matrix matrix = expert_matrix(i);
    convert_bfp8_strips(
        sources_[i].rows, [&](size_t row_base) { return mxfp4_strip_rows(matrix, expert, row_base); }, sink);
}

size_t HfWeights::find(std::string_view name) const {
    for (size_t i = 0; i < records_.size(); ++i) {
        if (records_[i].name == name) {
            return i;
        }
    }
    return records_.size();
}

const CpuTensor *HfWeights::f32_tensor(std::string_view name) const {
    for (const CpuTensor &tensor : cpu_tensors_) {
        if (tensor.name == name && tensor.type == tensor_f32) {
            return &tensor;
        }
    }
    const size_t i = find(name);
    if (i == records_.size() || sources_[i].kind == Source::Kind::experts) {
        return nullptr;
    }
    const Source &source = sources_[i];
    std::vector<float> &values = f32_values_.emplace_back(source.rows * source.columns);
    std::vector<uint16_t> bf16(source.columns);
    for (size_t row = 0; row < source.rows; ++row) {
        source.bf16_row(row, bf16.data());
        for (size_t column = 0; column < source.columns; ++column) {
            values[row * source.columns + column] = std::bit_cast<float>(uint32_t(bf16[column]) << 16);
        }
    }
    return &cpu_tensors_.emplace_back(records_[i].name, records_[i].shape, tensor_f32,
                                      (const std::byte *)values.data());
}

const CpuTensor *HfWeights::bf16_tensor(std::string_view name) const {
    for (const CpuTensor &tensor : cpu_tensors_) {
        if (tensor.name == name && tensor.type == tensor_bf16) {
            return &tensor;
        }
    }
    const size_t i = find(name);
    if (i == records_.size()) {
        return nullptr;
    }
    const Source &source = sources_[i];
    if (source.kind == Source::Kind::experts || source.values->dtype != "BF16" || source.row_step != 1 ||
        source.column_step != 1 || source.columns != size_t(source.values->shape.back())) {
        throw std::runtime_error("not a BF16 matrix in the checkpoint: " + records_[i].name);
    }
    return &cpu_tensors_.emplace_back(records_[i].name, records_[i].shape, tensor_bf16, source.values->data);
}

Mxfp4Matrix HfWeights::expert_matrix(std::string_view name) const {
    const size_t i = find(std::string(name) + ".bfp8");
    if (i == records_.size()) {
        throw std::runtime_error("missing expert weights " + std::string(name));
    }
    return expert_matrix(i);
}
