// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "harmony.h"
#include "hf.h"
#include "json.h"
#include "model.h"
#include "serve.h"
#include "tokenizer.h"
#include "tt_backend.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

void usage(const char *program) {
    std::cerr << "usage: " << program << " run --hf CHECKPOINT_DIR -p PROMPT [-n N] [--dump-tensors DIR]\n"
              << "       " << program << " run --hf CHECKPOINT_DIR -p PROMPT (--sim LIBTTSIM | --device) [--chips N] "
              << "[-n N] [--prefill-chunk N] [--profile] [--check [--debug-layers N]]\n"
              << "       " << program << " run --hf CHECKPOINT_DIR -p PROMPT --device-proxy [-n N] "
              << "[--check [--debug-layers N]]\n"
              << "       " << program << " tokenize --hf CHECKPOINT_DIR -p PROMPT [--text]\n"
              << "       " << program << " harmony --hf CHECKPOINT_DIR -f REQUEST.json [--anthropic] [--text]\n"
              << "       " << program << " serve --hf CHECKPOINT_DIR (--sim LIBTTSIM | --device | --fake) [--chips N] "
              << "[--context N] [--prefill-chunk N] [--host ADDR] [--port N] [--stdio] [--api-key-file FILE]\n"
              << "tokenize --text: special tokens' text in PROMPT is ordinary text, as a chat message's content is.\n"
              << "serve: an HTTP server on one thread (default 127.0.0.1:8000; --port 0 picks a free port and prints "
              << "it; --stdio: one connection on stdin and stdout instead, for tests with no network), OpenAI Chat "
                 "Completions and Anthropic Messages on the model with one context of --context positions (default "
                 "131072) held on the device. --fake answers every request with a fixed reply, for tests without a "
                 "model.\n"
              << "harmony: the Harmony prompt serve renders for a Chat Completions request (with --anthropic, a "
              << "Messages request) as tokens, or with --text as text; REQUEST.json may also set \"date\" and "
              << "\"model_identity\".\n"
              << "--hf CHECKPOINT_DIR: a Hugging Face gpt-oss checkpoint (safetensors, config.json, tokenizer.json); "
              << "converted at load for the device, read in place by the CPU model.\n"
              << "--chips 1|4: one chip (the default; 20b only) or four (required for 120b); the tiles each phase uses "
              << "follow from the chip count, and the host prints the layout it chose.\n"
              << "--profile: report device stage cycles and host timings with --sim or --device.\n"
              << "--prefill-chunk N: prompt tokens per prefill command with --sim or --device (default: "
              << "2048, the most a command takes; 1: one token at a time). With --check, the whole prompt is "
              << "prefilled this way, as inference does, and each command's KV cache rows and the last command's "
              << "logits checked.\n"
              << "-p PROMPT more than once, with --sim: load the weights once, then run each prompt in its own process "
              << "forked from the loaded simulator, -j N at a time (default 1). Each prompt's output follows in "
              << "prompt order, as a run of that prompt alone prints it after the load; the exit status is 1 if "
              << "any prompt failed.\n";
}

double elapsed_seconds(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

bool parse_size(const std::string &text, size_t *output) {
    try {
        size_t used = 0;
        const unsigned long long parsed = std::stoull(text, &used);
        if (used != text.size() || parsed > std::numeric_limits<size_t>::max()) {
            return false;
        }
        *output = size_t(parsed);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

void print_tokens(const std::string &prompt, const std::vector<int32_t> &tokens) {
    std::cout << "prompt: " << prompt << "\ntokens (" << tokens.size() << "): [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) {
            std::cout << ", ";
        }
        std::cout << tokens[i];
    }
    std::cout << "]\n";
}

} // namespace

int main(int argc, char **argv) {
    const char *hf_path = nullptr;
    bool text_only = false;
    bool anthropic = false;
    bool fake = false;
    ServeOptions serve_options;
    size_t context = 131072;
    const char *api_key_file = nullptr;
    const char *conversation_path = nullptr;
    std::vector<const char *> prompt_texts;
    size_t jobs = 0; // -j; 0: not given
    bool predict_set = false;
    size_t predict = 0;
    const char *sim_path = nullptr;
    bool device_proxy = false;
    bool check = false;
    bool profile = false;
    size_t debug_layers = 0;
    size_t shard_count = 0; // from --chips (8 shards a chip); 0: not given
    size_t prefill_chunk = 0;
    std::string dump_directory;
    bool device = false;

    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        usage(argv[0]);
        return 0;
    }
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    const std::string command = argv[1];
    if (command != "run" && command != "tokenize" && command != "harmony" && command != "serve") {
        std::cerr << "unknown command: " << command << '\n';
        usage(argv[0]);
        return 2;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        const auto run_only = [&] {
            const bool for_serve = command == "serve" && (argument == "--sim" || argument == "--device" ||
                                                          argument == "--chips" || argument == "--prefill-chunk");
            if (command == "run" || for_serve) {
                return true;
            }
            std::cerr << argument << " is only valid for 'run'\n";
            usage(argv[0]);
            return false;
        };
        if (argument == "--hf" && i + 1 < argc) {
            hf_path = argv[++i];
        } else if (command == "serve" && argument == "--fake") {
            fake = true;
        } else if (command == "serve" && argument == "--stdio") {
            serve_options.stdio = true;
        } else if (command == "serve" && argument == "--host" && i + 1 < argc) {
            serve_options.host = argv[++i];
        } else if (command == "serve" && argument == "--port" && i + 1 < argc) {
            size_t port = 0;
            if (!parse_size(argv[++i], &port) || port > 65535) {
                std::cerr << "invalid port: " << argv[i] << '\n';
                return 2;
            }
            serve_options.port = uint16_t(port);
        } else if (command == "serve" && argument == "--context" && i + 1 < argc) {
            if (!parse_size(argv[++i], &context) || context == 0) {
                std::cerr << "invalid context: " << argv[i] << '\n';
                return 2;
            }
        } else if (command == "serve" && argument == "--api-key-file" && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (argument == "-f" && i + 1 < argc) {
            if (command != "harmony") {
                std::cerr << "-f is only valid for 'harmony'\n";
                usage(argv[0]);
                return 2;
            }
            conversation_path = argv[++i];
        } else if (argument == "--text") {
            if (command != "tokenize" && command != "harmony") {
                std::cerr << "--text is only valid for 'tokenize' and 'harmony'\n";
                usage(argv[0]);
                return 2;
            }
            text_only = true;
        } else if (command == "harmony" && argument == "--anthropic") {
            anthropic = true;
        } else if (argument == "-p" && i + 1 < argc) {
            prompt_texts.push_back(argv[++i]);
        } else if (argument == "-n" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &predict)) {
                std::cerr << "invalid token count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
            predict_set = true;
        } else if (argument == "-j" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &jobs) || jobs == 0) {
                std::cerr << "invalid job count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
        } else if (argument == "--dump-tensors" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            dump_directory = argv[++i];
        } else if (argument == "--sim" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            sim_path = argv[++i];
        } else if (argument == "--device-proxy") {
            if (!run_only()) {
                return 2;
            }
            device_proxy = true;
        } else if (argument == "--check") {
            if (!run_only()) {
                return 2;
            }
            check = true;
        } else if (argument == "--device") {
            if (!run_only()) {
                return 2;
            }
            device = true;
        } else if (argument == "--debug-layers" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &debug_layers)) {
                std::cerr << "invalid debug layer count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
        } else if (argument == "--profile") {
            if (!run_only()) {
                return 2;
            }
            profile = true;
        } else if (argument == "--chips" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            const std::string value = argv[++i];
            size_t chips = 0;
            if (!parse_size(value, &chips) || !chips) {
                std::cerr << "invalid chip count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
            shard_count = chips * TtMeshConfig::tiles_per_chip;
        } else if (argument == "--prefill-chunk" && i + 1 < argc) {
            if (!run_only()) {
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &prefill_chunk) || prefill_chunk == 0) {
                std::cerr << "invalid prefill chunk: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
        } else if (argument == "-h" || argument == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::cerr << "unknown or incomplete option: " << argument << '\n';
            usage(argv[0]);
            return 2;
        }
    }
    if (!hf_path) {
        usage(argv[0]);
        return 2;
    }
    const bool takes_prompt = command != "harmony" && command != "serve";
    if (takes_prompt && prompt_texts.empty()) {
        usage(argv[0]);
        return 2;
    }
    if (!takes_prompt && !prompt_texts.empty()) {
        std::cerr << "-p is not valid for '" << command << "'\n";
        usage(argv[0]);
        return 2;
    }
    if (prompt_texts.size() > 1 && !sim_path) {
        std::cerr << "-p more than once is only valid with 'run --sim'\n";
        usage(argv[0]);
        return 2;
    }
    if (jobs && !sim_path) {
        std::cerr << "-j is only valid with --sim\n";
        usage(argv[0]);
        return 2;
    }

    try {
        const Tokenizer tokenizer(hf_path, read_hf_config(hf_path).vocab_size);
        if (command == "serve") {
            if (fake + bool(sim_path) + device != 1) {
                throw std::runtime_error("serve needs one of --sim, --device and --fake");
            }
            if (api_key_file) {
                std::FILE *file = std::fopen(api_key_file, "rb");
                char key[256];
                const size_t length = file ? std::fread(key, 1, sizeof(key), file) : 0;
                if (file) {
                    std::fclose(file);
                }
                serve_options.api_key.assign(key, length);
                while (!serve_options.api_key.empty() &&
                       (serve_options.api_key.back() == '\n' || serve_options.api_key.back() == '\r')) {
                    serve_options.api_key.pop_back();
                }
                if (serve_options.api_key.empty() || length == sizeof(key)) {
                    throw std::runtime_error(std::string("--api-key-file: no key, or longer than 255 bytes: ") +
                                             api_key_file);
                }
            }
            const TtMeshConfig mesh = {.shard_count = shard_count ? shard_count : TtMeshConfig::tiles_per_chip};
            const TtModelFiles files = {.hf_path = hf_path};
            const std::unique_ptr<ServeEngine> engine =
                fake ? make_fake_engine(tokenizer, context)
                     : make_tt_serve_engine(device ? TtFirmwareBackend::silicon : TtFirmwareBackend::sim, sim_path,
                                            files, mesh, context, prefill_chunk);
            return run_serve(serve_options, tokenizer, *engine);
        }
        if (command == "harmony") {
            if (!conversation_path) {
                throw std::runtime_error("harmony needs -f REQUEST.json");
            }
            const JsonValue request = read_json_file(conversation_path);
            HarmonyConversation conversation =
                anthropic ? harmony_from_messages_request(request) : harmony_from_chat_request(request);
            for (const auto &[key, value] : request.members) {
                if (key == "date") {
                    conversation.date = value.string();
                } else if (key == "model_identity") {
                    conversation.model_identity = value.string();
                }
            }
            if (text_only) {
                std::cout << harmony_render_text(conversation);
            } else {
                print_tokens("", harmony_render_tokens(tokenizer, conversation));
            }
            return 0;
        }
        if (command == "tokenize") {
            print_tokens(prompt_texts[0],
                         text_only ? tokenizer.encode_text(prompt_texts[0]) : tokenizer.encode(prompt_texts[0]));
            return 0;
        }
        if (command == "run") {
            std::vector<TtPrompt> prompts;
            for (const char *text : prompt_texts) {
                TtPrompt &prompt = prompts.emplace_back();
                prompt.formatted = harmony_prompt(text);
                prompt.tokens = tokenizer.encode(prompt.formatted);
                if (prompt.tokens.size() > GptOssModel::context_length) {
                    throw std::runtime_error("prompt exceeds the model context");
                }
                prompt.generation_limit = predict_set ? predict : GptOssModel::context_length - prompt.tokens.size();
                if (prompt.generation_limit > GptOssModel::context_length - prompt.tokens.size()) {
                    throw std::runtime_error("prompt and generation exceed the model context");
                }
            }
            const std::string &formatted_prompt = prompts[0].formatted;
            const std::vector<int32_t> &prompt_tokens = prompts[0].tokens;
            const size_t generation_limit = prompts[0].generation_limit;
            if (debug_layers && !check) {
                throw std::runtime_error("--debug-layers is only valid with --check");
            }
            if (sim_path && device) {
                throw std::runtime_error("--sim and --device are mutually exclusive");
            }

            std::optional<TtFirmwareBackend> firmware_backend;
            if (sim_path) {
                firmware_backend = TtFirmwareBackend::sim;
            } else if (device) {
                firmware_backend = TtFirmwareBackend::silicon;
            }
            if (device_proxy && firmware_backend) {
                throw std::runtime_error("--device-proxy cannot be combined with --sim or --device");
            }
            if (shard_count && !firmware_backend) {
                throw std::runtime_error("--chips is only valid with --sim or --device");
            }
            if (prefill_chunk && !firmware_backend) {
                throw std::runtime_error("--prefill-chunk is only valid with --sim or --device");
            }
            if (!dump_directory.empty() && (check || device_proxy || firmware_backend)) {
                throw std::runtime_error("--dump-tensors is only valid for CPU inference");
            }
            const TtMeshConfig mesh = {.shard_count = shard_count ? shard_count : TtMeshConfig::tiles_per_chip};
            const TtModelFiles files = {.hf_path = hf_path};
            if (profile) {
                if (!firmware_backend) {
                    throw std::runtime_error("--profile requires --sim or --device");
                }
                if (!TT_PROFILE) {
                    throw std::runtime_error("--profile needs a PROFILE=1 build (make.py --env PROFILE=1)");
                }
                tt_enable_profiling();
            }
            if (check) {
                if (!device_proxy && !firmware_backend) {
                    throw std::runtime_error("--check requires --device-proxy, --sim, or --device");
                }
                if (firmware_backend) {
                    if (prompt_tokens.empty()) {
                        throw std::runtime_error("TT firmware check needs at least one prompt token");
                    }
                    run_tt_firmware_proxy_check(*firmware_backend, sim_path, files, prompts, debug_layers, mesh,
                                                prefill_chunk, jobs ? jobs : 1);
                    return 0;
                }
                if (device_proxy) {
                    run_device_proxy_check(files, prompt_tokens.data(), prompt_tokens.size(), debug_layers);
                    return 0;
                }
            }
            if (firmware_backend) {
                if (prompt_tokens.empty()) {
                    throw std::runtime_error("TT firmware inference needs at least one prompt token");
                }
                run_tt_firmware_inference(*firmware_backend, sim_path, files, tokenizer, prompts, mesh, prefill_chunk,
                                          jobs ? jobs : 1);
                return 0;
            }
            if (device_proxy) {
                run_device_proxy_generation(files, tokenizer, formatted_prompt, prompt_tokens.data(),
                                            prompt_tokens.size(), generation_limit);
                return 0;
            }
            const HfWeights hf(hf_path);
            const size_t token_capacity = prompt_tokens.size() + generation_limit;
            GptOssModel model(hf, token_capacity, dump_directory, prompt_tokens.size());
            const std::chrono::steady_clock::time_point prefill_begin = std::chrono::steady_clock::now();
            const float *logits = model.prefill(prompt_tokens.data(), prompt_tokens.size());
            const std::chrono::steady_clock::time_point prefill_end = std::chrono::steady_clock::now();
            std::cout << formatted_prompt << std::flush;
            const int32_t eos = hf.config().eos_token_id;
            std::array<char, 8192> decoded;
            size_t decoded_tokens = 0;
            size_t decode_evaluations = 0;
            double decode_seconds = 0.0;
            for (size_t i = 0; i < generation_limit; ++i) {
                const int32_t next = model.greedy(logits);
                if (next == eos) {
                    break;
                }
                ++decoded_tokens;
                const size_t decoded_size = tokenizer.decode_to(next, decoded.data(), decoded.size());
                std::cout.write(decoded.data(), std::streamsize(decoded_size));
                std::cout << std::flush;
                if (i + 1 < generation_limit) {
                    const std::chrono::steady_clock::time_point decode_begin = std::chrono::steady_clock::now();
                    logits = model.forward(next, prompt_tokens.size() + i);
                    const std::chrono::steady_clock::time_point decode_end = std::chrono::steady_clock::now();
                    decode_seconds += elapsed_seconds(decode_begin, decode_end);
                    ++decode_evaluations;
                }
            }
            std::cout << '\n' << std::flush;
            const double prefill_seconds = elapsed_seconds(prefill_begin, prefill_end);
            std::fprintf(stderr, "prefill: %zu tokens, %.3f s, %.3f t/s\n", prompt_tokens.size(), prefill_seconds,
                         double(prompt_tokens.size()) / prefill_seconds);
            std::fprintf(stderr, "generated: %zu tokens\n", decoded_tokens);
            if (decode_evaluations > 0) {
                std::fprintf(stderr, "decode: %zu evals, %.3f s, %.3f t/s\n", decode_evaluations, decode_seconds,
                             double(decode_evaluations) / decode_seconds);
            } else {
                std::fprintf(stderr, "decode: 0 evals, 0.000 s, n/a t/s\n");
            }
            return 0;
        }
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
