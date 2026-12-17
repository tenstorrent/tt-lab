// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! tt-lab: its command line, the runs on the device, the proxy and the CPU model, and serve's engine on the device.
//! The rest of the host is its modules: tt_backend.rs, the host's side of the device protocol, the weights' placement
//! and the device proxy; platform.rs, the chips' BARs and libttsim; serve.rs, the HTTP server; json.rs, tokenizer.rs,
//! harmony.rs and sampling.rs, the JSON parser and writer, the tokenizer, Harmony and the sampler; hf.rs and
//! safetensors.rs, the checkpoint (its files mapped); model.rs and tensor.rs, the CPU model; tt_matvec.rs, the proxy's
//! MVMUL; requant.rs, the experts' conversion for the device. constants.rs is the firmware's, shared.
#![deny(unsafe_code)]

use crate::harmony::Conversation;
use crate::json::Error;
use crate::tokenizer::Tokenizer;
use crate::tt_backend::{Layer, Mesh, Region, TokenConfig, Weight};
use hf::DeviceWeights;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[path = "../fw/constants.rs"]
mod constants;
mod harmony;
mod hf;
mod json;
mod model;
mod platform;
mod requant;
mod safetensors;
mod sampling;
mod serve;
mod tensor;
mod tokenizer;
mod tt_backend;
mod tt_matvec;

const USAGE: &str = concat!(
    " run --hf CHECKPOINT_DIR -p PROMPT [-n N] [--dump-tensors DIR]\n",
    "       {} run --hf CHECKPOINT_DIR -p PROMPT (--sim LIBTTSIM | --device) [--chips N] ",
    "[-n N] [--prefill-chunk N] [--profile] [--check [--debug-layers N]]\n",
    "       {} run --hf CHECKPOINT_DIR -p PROMPT --device-proxy [-n N] ",
    "[--check [--debug-layers N]]\n",
    "       {} tokenize --hf CHECKPOINT_DIR -p PROMPT [--text]\n",
    "       {} harmony --hf CHECKPOINT_DIR -f REQUEST.json [--anthropic] [--text]\n",
    "       {} serve --hf CHECKPOINT_DIR (--sim LIBTTSIM | --device | --fake) [--chips N] ",
    "[--context N] [--prefill-chunk N] [--host ADDR] [--port N] [--stdio] [--api-key-file FILE]\n",
    "tokenize --text: special tokens' text in PROMPT is ordinary text, as a chat message's content is.\n",
    "serve: an HTTP server on one thread (default 127.0.0.1:8000; --port 0 picks a free port and prints ",
    "it; --stdio: one connection on stdin and stdout instead, for tests with no network), OpenAI Chat ",
    "Completions and Anthropic Messages on the model with one context of --context positions (default ",
    "131072) held on the device. --fake answers every request with a fixed reply, for tests without a ",
    "model. After 2 s with no request waiting, the chips rest until the next one.\n",
    "harmony: the Harmony prompt serve renders for a Chat Completions request (with --anthropic, a ",
    "Messages request) as tokens, or with --text as text; REQUEST.json may also set \"date\" and ",
    "\"model_identity\".\n",
    "--hf CHECKPOINT_DIR: a Hugging Face gpt-oss checkpoint (safetensors, config.json, tokenizer.json); ",
    "converted at load for the device, read in place by the CPU model.\n",
    "--chips 1|4: one chip (the default; 20b only) or four (required for 120b); the tiles each phase uses ",
    "follow from the chip count, and the host prints the layout it chose.\n",
    "--profile: report device stage cycles and host timings with --sim or --device.\n",
    "--prefill-chunk N: prompt tokens per prefill command with --sim or --device (default: ",
    "2048, the most a command takes; 1: one token at a time). With --check, the whole prompt is ",
    "prefilled this way, as inference does, and each command's KV cache rows and the last command's ",
    "logits checked.\n",
    "-n 0 with --check on --sim or --device: no output norm, LM head or logits; each command's KV cache rows and ",
    "residual (its last token's after the last layer) are checked instead, for runs of a few layers ",
    "(--debug-layers) on slow simulators; -n 1 checks the logits too.\n",
    "-p PROMPT more than once, with --sim: load the weights once, then run each prompt in its own process ",
    "forked from the loaded simulator, -j N at a time (default 1). Each prompt's output follows in ",
    "prompt order, as a run of that prompt alone prints it after the load; the exit status is 1 if ",
    "any prompt failed.\n"
);

/// The model's context, in positions.
const CONTEXT_LENGTH: usize = 131072;
/// A chip's tiles (shards).
const TILES_PER_CHIP: usize = 8;

fn usage(program: &str) {
    eprint!("usage: {program}{}", USAGE.replace("{}", program));
}

fn print_tokens(prompt: &str, tokens: &[u32]) {
    let list: Vec<String> = tokens.iter().map(u32::to_string).collect();
    print!("prompt: {prompt}\ntokens ({}): [{}]\n", tokens.len(), list.join(", "));
}

/// A file's bytes, or the OS's error for it.
pub fn read_file(path: &str) -> Result<Vec<u8>, Error> {
    let opened = std::fs::File::open(path);
    let mut file = opened.map_err(|e| platform::os_error(&format!("cannot open {path}"), e))?;
    let mut text = Vec::new();
    file.read_to_end(&mut text).map_err(|e| platform::os_error(&format!("cannot read {path}"), e))?;
    Ok(text)
}

fn tokens(tokenizer: &Tokenizer, text: &[u8], specials: bool) -> Vec<u32> {
    let mut output = Vec::new();
    tokenizer.encode(text, specials, &mut output);
    output
}

/// The command line's options.
#[derive(Default)]
struct Options {
    command: String,
    hf_path: Option<String>,
    text_only: bool,
    anthropic: bool,
    fake: bool,
    host: Option<String>,
    port: Option<u16>,
    stdio: bool,
    context: Option<usize>,
    api_key_file: Option<String>,
    conversation_path: Option<String>,
    prompts: Vec<String>,
    jobs: usize, // -j; 0: not given
    predict: Option<usize>,
    sim_path: Option<String>,
    device_proxy: bool,
    check: bool,
    profile: bool,
    debug_layers: usize,
    shards: usize, // from --chips; 0: not given
    prefill_chunk: usize,
    dump_directory: String,
    device: bool,
}

/// The options, or the exit status after printing why not (0 for --help).
fn parse_options(args: &[String]) -> Result<Options, i32> {
    let program = &args[0];
    let fail = |message: String| {
        eprint!("{message}");
        usage(program);
        2
    };
    if args.len() >= 2 && (args[1] == "-h" || args[1] == "--help") {
        usage(program);
        return Err(0);
    }
    if args.len() < 2 {
        usage(program);
        return Err(2);
    }
    let mut o = Options { command: args[1].clone(), ..Default::default() };
    let command = o.command.clone();
    if !["run", "tokenize", "harmony", "serve"].contains(&command.as_str()) {
        return Err(fail(format!("unknown command: {command}\n")));
    }
    let serve = command == "serve";
    let mut i = 2;
    while i < args.len() {
        let argument = args[i].as_str();
        let value = args.get(i + 1);
        let run_only = || {
            let for_serve = serve && ["--sim", "--device", "--chips", "--prefill-chunk"].contains(&argument);
            if command == "run" || for_serve {
                return Ok(());
            }
            Err(fail(format!("{argument} is only valid for 'run'\n")))
        };
        let size = |what: &str, zero_ok: bool| match value.unwrap().parse::<usize>() {
            Ok(n) if zero_ok || n != 0 => Ok(n),
            _ => Err(fail(format!("invalid {what}: {}\n", value.unwrap()))),
        };
        let consumed = match (argument, value.is_some()) {
            ("--hf", true) => {
                o.hf_path = value.cloned();
                true
            }
            ("--fake", _) if serve => {
                o.fake = true;
                false
            }
            ("--stdio", _) if serve => {
                o.stdio = true;
                false
            }
            ("--host", true) if serve => {
                o.host = value.cloned();
                true
            }
            ("--port", true) if serve => {
                match value.unwrap().parse() {
                    Ok(port) => o.port = Some(port),
                    Err(_) => {
                        eprintln!("invalid port: {}", value.unwrap());
                        return Err(2);
                    }
                }
                true
            }
            ("--context", true) if serve => {
                match value.unwrap().parse() {
                    Ok(n) if n != 0 => o.context = Some(n),
                    _ => {
                        eprintln!("invalid context: {}", value.unwrap());
                        return Err(2);
                    }
                }
                true
            }
            ("--api-key-file", true) if serve => {
                o.api_key_file = value.cloned();
                true
            }
            ("-f", true) => {
                if command != "harmony" {
                    return Err(fail("-f is only valid for 'harmony'\n".into()));
                }
                o.conversation_path = value.cloned();
                true
            }
            ("--text", _) => {
                if command != "tokenize" && command != "harmony" {
                    return Err(fail("--text is only valid for 'tokenize' and 'harmony'\n".into()));
                }
                o.text_only = true;
                false
            }
            ("--anthropic", _) if command == "harmony" => {
                o.anthropic = true;
                false
            }
            ("-p", true) => {
                o.prompts.push(value.unwrap().clone());
                true
            }
            ("-n", true) => {
                run_only()?;
                o.predict = Some(size("token count", true)?);
                true
            }
            ("-j", true) => {
                run_only()?;
                o.jobs = size("job count", false)?;
                true
            }
            ("--dump-tensors", true) => {
                run_only()?;
                o.dump_directory = value.unwrap().clone();
                true
            }
            ("--sim", true) => {
                run_only()?;
                o.sim_path = value.cloned();
                true
            }
            ("--device-proxy" | "--check" | "--device" | "--profile", _) => {
                run_only()?;
                match argument {
                    "--device-proxy" => o.device_proxy = true,
                    "--check" => o.check = true,
                    "--device" => o.device = true,
                    _ => o.profile = true,
                }
                false
            }
            ("--debug-layers", true) => {
                run_only()?;
                o.debug_layers = size("debug layer count", true)?;
                true
            }
            ("--chips", true) => {
                run_only()?;
                o.shards = size("chip count", false)?.wrapping_mul(TILES_PER_CHIP);
                true
            }
            ("--prefill-chunk", true) => {
                run_only()?;
                o.prefill_chunk = size("prefill chunk", false)?;
                true
            }
            ("-h" | "--help", _) => {
                usage(program);
                return Err(0);
            }
            _ => return Err(fail(format!("unknown or incomplete option: {argument}\n"))),
        };
        i += if consumed { 2 } else { 1 };
    }
    if o.hf_path.is_none() {
        usage(program);
        return Err(2);
    }
    let takes_prompt = command != "harmony" && !serve;
    if takes_prompt && o.prompts.is_empty() {
        usage(program);
        return Err(2);
    }
    if !takes_prompt && !o.prompts.is_empty() {
        return Err(fail(format!("-p is not valid for '{command}'\n")));
    }
    if o.prompts.len() > 1 && o.sim_path.is_none() {
        return Err(fail("-p more than once is only valid with 'run --sim'\n".into()));
    }
    if o.jobs != 0 && o.sim_path.is_none() {
        return Err(fail("-j is only valid with --sim\n".into()));
    }
    Ok(o)
}

pub fn main() {
    // Rust's runtime ignores SIGPIPE; tt-lab has always died of it (a closed pipe on stdout ends a run quietly).
    #[allow(unsafe_code)]
    // SAFETY: restoring the default action.
    unsafe {
        signal(13, 0)
    };
    let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    let status = match parse_options(&args) {
        Ok(options) => match run(&options) {
            Ok(status) => status,
            Err(message) => {
                let _ = std::io::stdout().flush();
                eprintln!("error: {}", message);
                1
            }
        },
        Err(status) => status,
    };
    let _ = std::io::stdout().flush();
    std::process::exit(status);
}

fn run(o: &Options) -> Result<i32, Error> {
    let hf_path = o.hf_path.as_deref().unwrap();
    let config_path = format!("{hf_path}/config.json");
    let config = hf::config(config_path.as_bytes(), &read_file(&config_path)?)?;
    let tokenizer_path = format!("{hf_path}/tokenizer.json");
    let tokenizer = Tokenizer::new(tokenizer_path.as_bytes(), &read_file(&tokenizer_path)?, config.vocab_size)?;
    match o.command.as_str() {
        "serve" => serve(o, &tokenizer),
        "harmony" => {
            let Some(path) = o.conversation_path.as_deref() else {
                return Err("harmony needs -f REQUEST.json".to_string());
            };
            let request = crate::json::parse_value(&read_file(path)?, path.as_bytes())?;
            let mut conversation = if o.anthropic {
                Conversation::from_messages_request(&request)?
            } else {
                Conversation::from_chat_request(&request)?
            };
            for (key, value) in request.members() {
                match &key[..] {
                    b"date" => conversation.date = value.string()?.to_vec(),
                    b"model_identity" => conversation.model_identity = value.string()?.to_vec(),
                    _ => {}
                }
            }
            if o.text_only {
                conversation.render(None)?;
                std::io::stdout().write_all(&conversation.text).map_err(|_| "cannot write".to_string())?;
            } else {
                conversation.render(Some(&tokenizer))?;
                print_tokens("", &conversation.tokens);
            }
            Ok(0)
        }
        "tokenize" => {
            let prompt = &o.prompts[0];
            print_tokens(prompt, &tokens(&tokenizer, prompt.as_bytes(), !o.text_only));
            Ok(0)
        }
        _ => run_model(o, hf_path, &tokenizer),
    }
}

/// `run`: each prompt in Harmony and its tokens, the options checked, then the run.
fn run_model(o: &Options, hf_path: &str, tokenizer: &Tokenizer) -> Result<i32, Error> {
    let mut prompts = Vec::new();
    for text in &o.prompts {
        let formatted = [b"<|start|>user<|message|>", text.as_bytes(), b"<|end|><|start|>assistant"].concat();
        let tokens = tokens(tokenizer, &formatted, true);
        if tokens.len() > CONTEXT_LENGTH {
            return Err("prompt exceeds the model context".to_string());
        }
        let limit = o.predict.unwrap_or(CONTEXT_LENGTH - tokens.len());
        if limit > CONTEXT_LENGTH - tokens.len() {
            return Err("prompt and generation exceed the model context".to_string());
        }
        prompts.push(Prompt { formatted, tokens, limit });
    }
    let firmware = o.sim_path.is_some() || o.device;
    let refuse = |message: &str| Err(message.to_string());
    if o.debug_layers != 0 && !o.check {
        return refuse("--debug-layers is only valid with --check");
    }
    if o.sim_path.is_some() && o.device {
        return refuse("--sim and --device are mutually exclusive");
    }
    if o.device_proxy && firmware {
        return refuse("--device-proxy cannot be combined with --sim or --device");
    }
    if o.shards != 0 && !firmware {
        return refuse("--chips is only valid with --sim or --device");
    }
    if o.prefill_chunk != 0 && !firmware {
        return refuse("--prefill-chunk is only valid with --sim or --device");
    }
    if !o.dump_directory.is_empty() && (o.check || o.device_proxy || firmware) {
        return refuse("--dump-tensors is only valid for CPU inference");
    }
    if o.profile && !firmware {
        return refuse("--profile requires --sim or --device");
    }
    if o.check && !o.device_proxy && !firmware {
        return refuse("--check requires --device-proxy, --sim, or --device");
    }
    let run = RunOptions {
        hf_path,
        sim_path: o.sim_path.as_deref(),
        shards: if o.shards != 0 { o.shards } else { TILES_PER_CHIP },
        prefill_chunk: o.prefill_chunk,
        jobs: o.jobs.max(1),
    };
    run_prompts(o, &run, tokenizer, &prompts)?;
    Ok(0)
}

/// `serve`: on the device's engine (the simulator or silicon) or serve.rs's fake one.
fn serve(o: &Options, tokenizer: &Tokenizer) -> Result<i32, Error> {
    if usize::from(o.fake) + usize::from(o.sim_path.is_some()) + usize::from(o.device) != 1 {
        return Err("serve needs one of --sim, --device and --fake".to_string());
    }
    let mut key = Vec::new();
    if let Some(path) = &o.api_key_file {
        let opened = std::fs::File::open(path);
        let file = opened.map_err(|e| platform::os_error(&format!("--api-key-file: cannot open {path}"), e))?;
        let read = file.take(256).read_to_end(&mut key);
        read.map_err(|e| platform::os_error(&format!("--api-key-file: cannot read {path}"), e))?;
        let length = key.len();
        while matches!(key.last(), Some(b'\n' | b'\r')) {
            key.pop();
        }
        if key.is_empty() || length == 256 {
            return Err(format!("--api-key-file: no key, or longer than 255 bytes: {path}"));
        }
    }
    let context = o.context.unwrap_or(CONTEXT_LENGTH);
    let options = serve::Options {
        host: o.host.clone().unwrap_or_else(|| "127.0.0.1".into()),
        port: o.port.unwrap_or(8000),
        stdio: o.stdio,
        api_key: key,
    };
    let mut device = None;
    if !o.fake {
        let run = RunOptions {
            hf_path: o.hf_path.as_deref().unwrap(),
            sim_path: o.sim_path.as_deref(),
            shards: if o.shards != 0 { o.shards } else { TILES_PER_CHIP },
            prefill_chunk: o.prefill_chunk,
            jobs: 1,
        };
        device = Some(DeviceEngine::open(&run, context)?);
    }
    let mut fake;
    let engine: &mut dyn serve::Engine = match &mut device {
        Some(device) => device,
        None => {
            fake = serve::FakeEngine::new(tokenizer, context);
            &mut fake
        }
    };
    serve::Server::new(options, tokenizer, engine).map(|mut server| server.run())
}

// -------------------------------------------------------------------------------------------------------------------
// The runs (`run`'s): the firmware's check and inference on the simulator or silicon, the device proxy's check and
// generation, the CPU model's generation; and serve's engine on the device.

const VOCAB: usize = constants::TT_GPT_OSS_VOCAB as usize;
const HALF_HEAD: usize = constants::TT_GPT_OSS_HEAD_SIZE as usize / 2;
const REFS: usize = constants::TT_LAYER_REF_ATTENTION_CACHE as usize;

/// The BRISC image rules.py builds for each mapping, by shard and expert count; each ends with its run-once code, over
/// the matvec input (brisc.ld), below the L1 control block.
const BRISC_IMAGES: [(usize, u32, &[u8]); 3] = [
    (8, constants::TT_GPT_OSS_20B_EXPERTS, include_bytes!("../../_out/brisc_20b_1chip.bin")),
    (32, constants::TT_GPT_OSS_20B_EXPERTS, include_bytes!("../../_out/brisc_20b_4chips.bin")),
    (32, constants::TT_GPT_OSS_120B_EXPERTS, include_bytes!("../../_out/brisc_120b_4chips.bin")),
];
const _: () = {
    let mut i = 0;
    while i < BRISC_IMAGES.len() {
        assert!(BRISC_IMAGES[i].2.len() <= constants::TT_L1_SENTINEL_ADDR as usize, "BRISC image over L1 control");
        i += 1;
    }
};

/// --profile: the device's stage cycles and the host's timings.
static PROFILING: AtomicBool = AtomicBool::new(false);

fn profiling() -> bool {
    PROFILING.load(Ordering::Relaxed)
}

/// A prompt of a run: its Harmony text, its tokens and the most tokens to generate after it.
struct Prompt {
    formatted: Vec<u8>,
    tokens: Vec<u32>,
    limit: usize,
}

/// The runs' common options: the checkpoint, the simulator (or silicon if none), the tiles, the prefill chunk and
/// the forked prompts' jobs.
struct RunOptions<'a> {
    hf_path: &'a str,
    sim_path: Option<&'a str>,
    shards: usize,
    prefill_chunk: usize,
    jobs: usize,
}

/// `run`, its options checked: the firmware's check or inference on the simulator or silicon, the device proxy's, or
/// the CPU model's generation.
fn run_prompts(o: &Options, run: &RunOptions, tokenizer: &Tokenizer, prompts: &[Prompt]) -> Result<(), Error> {
    if o.profile {
        if !cfg!(feature = "profile") {
            return Err("--profile needs a PROFILE=1 build (make.py --env PROFILE=1)".into());
        }
        PROFILING.store(true, Ordering::Relaxed);
    }
    let firmware = o.sim_path.is_some() || o.device;
    let first = &prompts[0];
    if o.check && firmware {
        firmware_check(run, prompts, o.debug_layers)
    } else if o.check {
        proxy_check(run.hf_path, &first.tokens, o.debug_layers)
    } else if firmware {
        firmware_inference(run, tokenizer, prompts)
    } else if o.device_proxy {
        proxy_generation(run.hf_path, tokenizer, first)
    } else {
        let hf = hf::Weights::open(run.hf_path)?;
        let capacity = first.tokens.len() + first.limit;
        let weights = model::Weights::from_hf(&hf)?;
        let mut model = model::Model::new(weights, capacity, &o.dump_directory, first.tokens.len())?;
        let begin = Instant::now();
        let next = tensor::first_argmax(model.prefill(&first.tokens)?) as u32;
        let prefill_seconds = begin.elapsed().as_secs_f64();
        let step = |token, position| Ok(tensor::first_argmax(model.forward(token, position)?) as u32);
        print_generation(tokenizer, first, hf.config.eos_token_id, prefill_seconds, next, step)
    }
}

/// Prints the prompt, then the greedy tokens from `next` on until eos or the prompt's limit, each one after from
/// step(token, position), and the prefill and decode rates.
fn print_generation(
    tokenizer: &Tokenizer,
    prompt: &Prompt,
    eos: u32,
    prefill_seconds: f64,
    mut next: u32,
    mut step: impl FnMut(u32, usize) -> Result<u32, Error>,
) -> Result<(), Error> {
    let mut stdout = std::io::stdout();
    let mut decoded = Vec::new();
    let (mut decoded_tokens, mut evaluations, mut decode_seconds) = (0, 0, 0.0);
    let _ = stdout.write_all(&prompt.formatted);
    let _ = stdout.flush();
    let count = prompt.tokens.len();
    let mut i = 0;
    while i < prompt.limit && next != eos {
        decoded_tokens += 1;
        decoded.clear();
        tokenizer.decode(next, &mut decoded)?;
        let _ = stdout.write_all(&decoded);
        let _ = stdout.flush();
        if i + 1 < prompt.limit {
            let begin = Instant::now();
            next = step(next, count + i)?;
            decode_seconds += begin.elapsed().as_secs_f64();
            evaluations += 1;
        }
        i += 1;
    }
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
    let rate = count as f64 / prefill_seconds;
    eprintln!("prefill: {count} tokens, {prefill_seconds:.3} s, {rate:.3} t/s");
    eprintln!("generated: {decoded_tokens} tokens");
    if evaluations > 0 {
        let rate = evaluations as f64 / decode_seconds;
        eprintln!("decode: {evaluations} evals, {decode_seconds:.3} s, {rate:.3} t/s");
    } else {
        eprintln!("decode: 0 evals, 0.000 s, n/a t/s");
    }
    Ok(())
}

// The model's tensors as the device and the proxy take them.

/// A layer's weight records in TT_LAYER_REF_* order: name, format and shape (D: the model's width, Q: the queries',
/// K: a key's or value's, H: the query heads, E: the experts), and whether its FP32 values are read first.
const LAYER_TENSORS: [(&str, u32, &str, bool); REFS] = [
    ("attn_norm.weight", hf::FORMAT_BF16_LINEAR, "D", false),
    ("post_attention_norm.weight", hf::FORMAT_BF16_LINEAR, "D", false),
    ("attn_q.weight", hf::FORMAT_BF16_TENSIX, "DQ", false),
    ("attn_q.bias", hf::FORMAT_BF16_LINEAR, "Q", true),
    ("attn_k.weight", hf::FORMAT_BF16_TENSIX, "DK", false),
    ("attn_k.bias", hf::FORMAT_BF16_LINEAR, "K", true),
    ("attn_v.weight", hf::FORMAT_BF16_TENSIX, "DK", false),
    ("attn_v.bias", hf::FORMAT_BF16_LINEAR, "K", false),
    ("attn_output.weight", hf::FORMAT_BF16_TENSIX, "QD", false),
    ("attn_output.bias", hf::FORMAT_BF16_LINEAR, "D", true),
    ("attn_sinks.weight", hf::FORMAT_BF16_LINEAR, "H", false),
    ("ffn_gate_inp.weight", hf::FORMAT_BF16_TENSIX, "DE", false),
    ("ffn_gate_inp.bias", hf::FORMAT_BF16_LINEAR, "E", true),
    ("ffn_gate_exps.weight.bfp8", hf::FORMAT_BFP8_STRIP, "DDE", false),
    ("ffn_gate_exps.bias", hf::FORMAT_BF16_LINEAR, "DE", false),
    ("ffn_up_exps.weight.bfp8", hf::FORMAT_BFP8_STRIP, "DDE", false),
    ("ffn_up_exps.bias", hf::FORMAT_BF16_LINEAR, "DE", false),
    ("ffn_down_exps.weight.bfp8", hf::FORMAT_BFP8_STRIP, "DDE", false),
    ("ffn_down_exps.bias", hf::FORMAT_BF16_LINEAR, "DE", false),
];

/// The tensors a run reads (each a record's index) and the RoPE tables for its positions (a row of HALF_HEAD a
/// position).
struct Tensors {
    embeddings: usize,
    output_norm: usize,
    output: usize,
    layers: Vec<[usize; REFS]>,
    rope_cosines: Vec<f32>,
    rope_sines: Vec<f32>,
}

/// The RoPE tables (cosines, sines) for `positions` positions: the CPU model's rotation, a row of HALF_HEAD a position.
fn rope_tables(positions: usize) -> (Vec<f32>, Vec<f32>) {
    let rope = model::Rope::new();
    (0..positions).flat_map(|position| rope.at(position)).unzip()
}

/// Record `name`, checked: its format and shape.
fn require_tensor(w: &DeviceWeights, name: &str, format: u32, shape: &[u64]) -> Result<usize, Error> {
    let Some(i) = w.hf.find(name) else { return Err(format!("missing weight tensor {name}")) };
    let record = &w.hf.records[i];
    if record.format != format {
        return Err(format!("wrong weight tensor format {name}"));
    }
    if record.shape.len() != shape.len() {
        return Err(format!("wrong weight tensor rank {name}"));
    }
    if record.shape != shape {
        return Err(format!("wrong weight tensor shape {name}"));
    }
    Ok(i)
}

/// A checkpoint record's values widened to FP32 (the records' shapes are the model's).
fn require_f32<'a>(w: &'a DeviceWeights, name: &str) -> Result<&'a [f32], Error> {
    w.hf.f32(name).ok_or_else(|| format!("missing sim tensor {name}"))
}

impl Tensors {
    fn new(w: &DeviceWeights, positions: usize) -> Result<Tensors, Error> {
        use constants::*;
        let (dim, vocab, linear) = (u64::from(TT_GPT_OSS_DIM), u64::from(TT_GPT_OSS_VOCAB), hf::FORMAT_BF16_LINEAR);
        let embeddings = require_tensor(w, "token_embd.weight", linear, &[dim, vocab])?;
        let output_norm = require_tensor(w, "output_norm.weight", linear, &[dim])?;
        let output = require_tensor(w, "output.weight", hf::FORMAT_BF16_TENSIX, &[dim, vocab])?;
        let (rope_cosines, rope_sines) = rope_tables(positions);
        let size = |letter| match letter {
            'D' => dim,
            'Q' => u64::from(TT_GPT_OSS_QUERY_WIDTH),
            'K' => u64::from(TT_GPT_OSS_KV_WIDTH),
            'H' => u64::from(TT_GPT_OSS_QUERY_HEADS),
            _ => w.hf.config.experts as u64,
        };
        let mut layers = Vec::new();
        for layer in 0..w.hf.config.layers {
            let mut refs = [0; REFS];
            for (r, &(name, format, shape, f32_first)) in LAYER_TENSORS.iter().enumerate() {
                let name = format!("blk.{layer}.{name}");
                if f32_first {
                    require_f32(w, &name)?;
                }
                let shape: Vec<u64> = shape.chars().map(size).collect();
                refs[r] = require_tensor(w, &name, format, &shape)?;
            }
            layers.push(refs);
        }
        Ok(Tensors { embeddings, output_norm, output, layers, rope_cosines, rope_sines })
    }
}

/// The device proxy (tt_backend.rs's Proxy) over the tensors for `positions` positions, its RMS norms split over
/// `norm_shards`; callers set the layout's attention fields as the device's commands run.
struct DeviceProxy<'a> {
    proxy: tt_backend::Proxy<'a>,
    split: Split,
}

/// tt_backend.rs's ProxyLayout, kept between commands.
struct Split {
    norm_bounds: Vec<usize>,
    pieces: usize,
    halves: bool,
    group_tiles: usize,
    split_count: usize,
    helper_runs: usize,
}

impl Split {
    fn layout(&self) -> tt_backend::ProxyLayout<'_> {
        tt_backend::ProxyLayout {
            norm_bounds: &self.norm_bounds,
            pieces: self.pieces,
            halves: self.halves,
            group_tiles: self.group_tiles,
            split_count: self.split_count,
            helper_runs: self.helper_runs,
        }
    }
}

/// What the proxy reads: each record's BF16 values (hf::bf16_values; empty for expert strips).
struct ProxyInputs<'a> {
    values: Vec<std::borrow::Cow<'a, [u16]>>,
}

impl<'a> ProxyInputs<'a> {
    fn new(w: &'a DeviceWeights) -> ProxyInputs<'a> {
        let values = (0..w.hf.records.len()).map(|i| hf::bf16_values(w.payload(i).unwrap_or(&[]))).collect();
        ProxyInputs { values }
    }
}

impl<'a> DeviceProxy<'a> {
    fn new(
        w: &'a DeviceWeights,
        t: &'a Tensors,
        inputs: &'a ProxyInputs<'a>,
        positions: usize,
        norm_shards: usize,
        helper_runs: usize,
    ) -> DeviceProxy<'a> {
        let matrix = |i: usize| {
            let shape = &w.hf.records[i].shape;
            tt_backend::Matrix { data: w.payload(i).unwrap(), columns: shape[0] as usize, rows: shape[1] as usize }
        };
        let values = |i: usize| &inputs.values[i][..];
        let f32s = |i: usize| w.hf.f32(&w.hf.records[i].name).unwrap();
        let layers = t
            .layers
            .iter()
            .map(|refs| tt_backend::ProxyLayer {
                attention_norm: values(refs[0]),
                post_attention_norm: values(refs[1]),
                query: matrix(refs[2]),
                query_bias: f32s(refs[3]),
                key: matrix(refs[4]),
                key_bias: f32s(refs[5]),
                value: matrix(refs[6]),
                value_bias: values(refs[7]),
                attention_output: matrix(refs[8]),
                attention_output_bias: f32s(refs[9]),
                sinks: values(refs[10]),
                router: matrix(refs[11]),
                router_bias: f32s(refs[12]),
                gate: refs[13],
                gate_bias: values(refs[14]),
                up: refs[15],
                up_bias: values(refs[16]),
                down: refs[17],
                down_bias: values(refs[18]),
            })
            .collect();
        let model = tt_backend::ProxyModel {
            embeddings: values(t.embeddings),
            output_norm: values(t.output_norm),
            output: matrix(t.output),
            rope_cosines: &t.rope_cosines,
            rope_sines: &t.rope_sines,
            layers,
            experts: w,
        };
        let tile = constants::TT_MVMUL_TILE_DIM;
        let shards = norm_shards as u32;
        let norm_bounds = (0..=shards).map(|s| (tt_backend::residual_block_bound(s, shards) * tile) as usize).collect();
        let proxy = tt_backend::Proxy::new(model, positions, w.hf.config.experts);
        let split = Split { norm_bounds, pieces: 1, halves: false, group_tiles: 0, split_count: 0, helper_runs };
        DeviceProxy { proxy, split }
    }

    fn forward_token(&mut self, token: u32, position: usize, layer_limit: usize) -> Result<(), Error> {
        if token as usize >= VOCAB {
            return Err("device proxy token is out of range".into());
        }
        self.proxy.forward_token(token as usize, position, layer_limit, &self.split.layout());
        Ok(())
    }

    /// The logits from the last token's residual stream; the seconds it took.
    fn finish_logits(&mut self) -> f64 {
        let begin = Instant::now();
        self.proxy.finish_logits(&self.split.layout());
        begin.elapsed().as_secs_f64()
    }
}

// The device: its placement, the run's DRAM (KV caches, RoPE tables, prefill staging), the host memory its DMA
// reaches, the firmware's start and stop, and the commands.

/// --chips's: 8 tiles (one chip) or 32 (four).
fn chip_count(shards: usize) -> Result<usize, Error> {
    match shards {
        8 => Ok(1),
        32 => Ok(4),
        _ => Err("--chips supports only 1 or 4".into()),
    }
}

/// The model the firmware runs: gpt-oss-20b, or 120b on four chips.
fn validate_firmware_model(w: &DeviceWeights, shards: usize) -> Result<(), Error> {
    use constants::*;
    let chips = chip_count(shards)?;
    let (layers, experts) = (w.hf.config.layers, w.hf.config.experts as u32);
    let small = layers == TT_GPT_OSS_20B_LAYERS as usize && experts == TT_GPT_OSS_20B_EXPERTS;
    let large = layers == TT_GPT_OSS_120B_LAYERS as usize && experts == TT_GPT_OSS_120B_EXPERTS;
    if !small && !large {
        return Err("TT firmware requires gpt-oss-20b or gpt-oss-120b".into());
    }
    if large && chips == 1 {
        return Err("120b requires --chips 4".into());
    }
    Ok(())
}

/// 0 asks for the most tokens a prefill command takes.
fn resolve_prefill_chunk(prefill_chunk: usize) -> Result<usize, Error> {
    let most = constants::TT_PREFILL_MAX_TOKENS as usize;
    if prefill_chunk > most {
        return Err("--prefill-chunk is larger than a prefill command takes".into());
    }
    Ok(if prefill_chunk != 0 { prefill_chunk } else { most })
}

/// The simulator (sim_path) or silicon opened and its tiles placed for `shards` shards.
fn open_runtime(sim_path: Option<&str>, shards: usize) -> Result<Mesh, Error> {
    platform::open(sim_path, chip_count(shards)?)?;
    platform::place(shards).map_err(|message| {
        platform::close();
        message
    })
}

/// After a failure: every RISC back in reset, the platform closed.
fn abort_runtime(mesh: &Mesh) {
    tt_backend::stop_firmware(mesh);
    platform::close();
}

/// A run's command timings: the shard 0 BRISC's stage cycles, and the host's.
#[derive(Default)]
struct HostProfile {
    device: [u64; constants::TT_PROFILE_STAGES as usize],
    stage: f64,
    command: f64,
    argmax: f64,
    tokens: usize,
    logits_tokens: usize,
}

/// The device's side of a run: the placement, the layers its commands run, the embedding's record, each layer's
/// descriptor as written (its KV cache pieces, for --check), each chip's RoPE tables, each shard's prefill staging,
/// the host memory the chips' DMA reads the embedding from (a copy on silicon with several chips) and writes the logits
/// to, the firmware's image, and the timings.
struct Device {
    mesh: Mesh,
    image: &'static [u8],
    layers: usize,
    embeddings: usize,
    descriptors: Vec<Layer>,
    rope: [Region; tt_backend::MAX_CHIPS],
    stage: [Region; constants::TT_MAX_GLOBAL_SHARDS as usize],
    logits_storage: Vec<f32>,
    logits_at: usize,
    embedding_storage: Vec<u8>,
    embedding_dma: [u64; tt_backend::MAX_CHIPS],
    logits_dma: [u64; tt_backend::MAX_CHIPS],
    profile: HostProfile,
    prefill_profile: HostProfile,
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

/// A weight's places, if it is in device DRAM.
fn loaded_weight(w: &DeviceWeights, i: usize) -> Result<Weight, Error> {
    if !w.loaded[i] {
        return Err(format!("weight tensor is not loaded in device DRAM: {}", w.hf.records[i].name));
    }
    Ok(w.places[i])
}

/// A protocol write the device refused: why.
fn backend_ok(status: u32) -> Result<(), Error> {
    match status {
        tt_backend::OK => Ok(()),
        tt_backend::OFFSET_TOO_LARGE => Err("DRAM reference offset does not fit in firmware mailbox".into()),
        tt_backend::CROSSES_CHIPS => Err("firmware DRAM reference crosses chips".into()),
        tt_backend::KV_PIECE_TOO_LARGE => Err("KV cache piece does not fit in firmware mailbox".into()),
        _ => Err(format!("unknown device protocol status {status}")),
    }
}

impl Device {
    /// The device ready to generate over `positions` positions through `layer_count` layers: the KV caches, RoPE tables
    /// and staging in DRAM, the descriptors and token config written, the firmware started.
    fn start(w: &mut DeviceWeights, mesh: &Mesh, t: &Tensors, layer_count: usize) -> Result<Device, Error> {
        use constants::*;
        let positions = t.rope_cosines.len() / HALF_HEAD;
        let experts = w.hf.config.experts as u32;
        let Some(&(_, _, image)) = BRISC_IMAGES.iter().find(|&&(s, e, _)| s == mesh.shards && e == experts) else {
            return Err(format!("no BRISC image for this model on {} tiles", mesh.shards));
        };
        let logits_storage = vec![0.0f32; (align_up(VOCAB * 4, 4096) + 4096) / 4];
        let logits_at = (align_up(logits_storage.as_ptr() as usize, 4096) - logits_storage.as_ptr() as usize) / 4;
        let mut d = Device {
            mesh: *mesh,
            image,
            layers: layer_count,
            embeddings: t.embeddings,
            descriptors: vec![Layer::default(); layer_count],
            rope: Default::default(),
            stage: [Region::default(); TT_MAX_GLOBAL_SHARDS as usize],
            logits_storage,
            logits_at,
            embedding_storage: Vec::new(),
            embedding_dma: [0; tt_backend::MAX_CHIPS],
            logits_dma: [0; tt_backend::MAX_CHIPS],
            profile: HostProfile::default(),
            prefill_profile: HostProfile::default(),
        };
        for (i, layer) in d.descriptors.iter_mut().enumerate() {
            let placed = tt_backend::place_kv_cache(mesh, &mut w.dram, positions, i, layer);
            placed.map_err(|refusal| hf::refusal_message(refusal, "", false))?;
        }
        // Every position's tables on each chip: cosines twice, then the sines negated for the first half.
        let entries = TT_PREFILL_ROPE_BYTES as usize / 4;
        let mut tables = vec![0.0f32; positions * entries];
        for (position, table) in tables.chunks_exact_mut(entries).enumerate() {
            let cosines = &t.rope_cosines[position * HALF_HEAD..][..HALF_HEAD];
            let sines = &t.rope_sines[position * HALF_HEAD..][..HALF_HEAD];
            let sine_table = TT_ROPE_TABLE_ENTRIES as usize;
            for i in 0..HALF_HEAD {
                table[i] = cosines[i];
                table[i + HALF_HEAD] = cosines[i];
                table[sine_table + i] = -sines[i];
                table[sine_table + i + HALF_HEAD] = sines[i];
            }
        }
        let bytes: Vec<u8> = tables.iter().flat_map(|v| v.to_le_bytes()).collect();
        for chip in 0..mesh.chips {
            d.rope[chip] = w.alloc(chip, None, bytes.len() as u64)?;
            platform::write_dram(d.rope[chip].channel, d.rope[chip].offset, &bytes)?;
        }
        let stage_bytes = tt_backend::prefill_stage_bytes(mesh.shards as u32);
        for shard in 0..mesh.shards {
            d.stage[shard] = w.alloc(0, Some(tt_backend::shard_channel(mesh, shard)), stage_bytes)?;
        }
        if layer_count > TT_GPT_OSS_MAX_LAYERS as usize || layer_count > t.layers.len() {
            return Err("firmware layer descriptor count is too large".into());
        }
        for (descriptor, refs) in d.descriptors.iter_mut().zip(&t.layers) {
            for (weight, &i) in descriptor.weights.iter_mut().zip(refs) {
                *weight = loaded_weight(w, i)?;
            }
        }
        backend_ok(tt_backend::write_descriptors(mesh, &d.descriptors))?;
        w.report_dram();
        d.enable_host_dma(w, mesh)?;
        let config = TokenConfig {
            // The embedding's stripes (one chip only reads it from DRAM).
            embeddings: w.places[t.embeddings],
            output_norm: loaded_weight(w, t.output_norm)?,
            output: loaded_weight(w, t.output)?,
            embedding_dma: d.embedding_dma,
            logits_dma: d.logits_dma,
            rope_channels: d.rope.map(|r| r.channel),
            stage_channels: d.stage.map(|r| r.channel),
            layers: layer_count as u32,
            rope_offsets: d.rope.map(|r| r.offset),
            stage_offsets: d.stage.map(|r| r.offset),
        };
        backend_ok(tt_backend::write_token_config(mesh, &config))?;
        // Writes through one window can land out of order (the PCIe tile sends them on dynamic NoC VCs), and a read
        // through the window is answered only after them.
        for channel in 0..(mesh.chips * tt_backend::DRAM_CHANNELS) as u32 {
            platform::read_dram(channel, 0, &mut [0; 4])?;
        }
        tt_backend::start_firmware(mesh, image, false);
        Ok(d)
    }

    /// The host memory the chips' DMA reads (the embedding, with several chips) and writes (the logits), pinned on
    /// silicon; on silicon the driver also puts each chip's shard 0 in reset when the process ends.
    #[allow(unsafe_code)]
    fn enable_host_dma(&mut self, w: &DeviceWeights, mesh: &Mesh) -> Result<(), Error> {
        let embedding_data = w.payload(self.embeddings).unwrap();
        let chips = mesh.chips;
        let logits = &mut self.logits_storage[self.logits_at..];
        if !platform::silicon() {
            // SAFETY: the weights' payload and this run's logits outlive the platform.
            let (embedding, logits) =
                unsafe { platform::sim_dma((chips > 1).then_some(embedding_data), &mut logits[..VOCAB]) };
            self.logits_dma[..chips].fill(logits);
            if chips > 1 {
                self.embedding_dma[..chips].fill(embedding);
            }
            return Ok(());
        }
        for chip in 0..chips {
            platform::reset_on_close(chip, mesh.worker(chip, 0));
        }
        // Pinned whole pages: the logits, and with several chips a page-aligned copy of the embedding.
        let logits = &mut logits[..align_up(VOCAB * 4, 4096) / 4];
        let mut embedding = None;
        if chips > 1 {
            let bytes = align_up(embedding_data.len(), 4096);
            self.embedding_storage = vec![0; bytes + 4096];
            let base = self.embedding_storage.as_ptr() as usize;
            let copy = &mut self.embedding_storage[align_up(base, 4096) - base..][..bytes];
            copy[..embedding_data.len()].copy_from_slice(embedding_data);
            embedding = Some(copy);
        }
        for chip in 0..chips {
            // SAFETY: this run's buffers outlive the platform.
            self.logits_dma[chip] = unsafe { platform::pin(chip, logits) }?;
            if let Some(embedding) = embedding.as_deref_mut() {
                // SAFETY: as above.
                self.embedding_dma[chip] = unsafe { platform::pin(chip, embedding) }?;
            }
        }
        Ok(())
    }

    /// The logits the last command that computed them wrote.
    fn logits(&self) -> &[f32] {
        &self.logits_storage[self.logits_at..][..VOCAB]
    }

    /// One decode step (or with `prefill`, a prompt token counted in the prefill profile).
    fn token(&mut self, token: u32, position: usize, logits: bool, prefill: bool) -> Result<(), Error> {
        let stage_begin = profile_time();
        tt_backend::token(self.mesh.shards, token, position as u32, logits);
        let profile = if prefill { &mut self.prefill_profile } else { &mut self.profile };
        run_command(&self.mesh, profile, stage_begin, 1, position, self.layers)
    }

    /// Prompt tokens from `position` on in one command, layer by layer; logits for the last one if asked.
    fn prefill(&mut self, tokens: &[u32], position: usize, logits: bool) -> Result<(), Error> {
        let stage_begin = profile_time();
        if tokens.is_empty() || tokens.len() > constants::TT_PREFILL_MAX_TOKENS as usize {
            return Err("prefill command token count out of range".into());
        }
        tt_backend::prefill(self.mesh.shards, tokens, position as u32, logits);
        run_command(&self.mesh, &mut self.prefill_profile, stage_begin, tokens.len(), position, self.layers)?;
        tt_backend::end_prefill(self.mesh.shards);
        Ok(())
    }

    /// `tokens` at positions from `position` on, in prefill commands of `chunk` tokens (token commands for 1); the last
    /// one's logits if asked.
    fn prefill_tokens(&mut self, tokens: &[u32], position: usize, chunk: usize, logits: bool) -> Result<(), Error> {
        let mut done = 0;
        while done < tokens.len() {
            let piece = chunk.min(tokens.len() - done);
            let last = logits && done + piece == tokens.len();
            if chunk == 1 {
                self.token(tokens[done], position + done, last, true)?;
            } else {
                self.prefill(&tokens[done..done + piece], position + done, last)?;
            }
            done += piece;
        }
        Ok(())
    }

    /// The next token from the logits, the first largest; timed into the decode (or with `prefill`, prefill) profile.
    fn argmax(&mut self, prefill: bool) -> u32 {
        let begin = profile_time();
        let token = tensor::first_argmax(self.logits()) as u32;
        let profile = if prefill { &mut self.prefill_profile } else { &mut self.profile };
        if let Some(begin) = begin {
            profile.argmax += begin.elapsed().as_secs_f64();
            profile.logits_tokens += 1;
        }
        token
    }

    fn report_profiles(&self) {
        report_profile("prefill", &self.prefill_profile);
        report_profile("decode", &self.profile);
    }
}

fn profile_time() -> Option<Instant> {
    if profiling() { Some(Instant::now()) } else { None }
}

/// A silicon command's host timeout for `count` rows from `position` on, about 4x the slowest measured (20b on one
/// chip: 1.37 ms a row plus 0.145 us a row per position, 41 s for 2,048 rows at the end of a 131,072-position context),
/// so a stuck command ends in seconds.
fn silicon_command_seconds(count: usize, position: usize) -> f64 {
    2.0 + count as f64 * (0.006 + 6e-7 * (position + count) as f64)
}

/// Runs the command the shards' words describe, `count` rows from `position` on through `layers` layers, timed into
/// `profile` from `stage_begin` (when the host started writing them); on failure prints every shard's sentinel, GO
/// and barrier counts.
fn run_command(
    mesh: &Mesh,
    profile: &mut HostProfile,
    stage_begin: Option<Instant>,
    count: usize,
    position: usize,
    layers: usize,
) -> Result<(), Error> {
    use constants::*;
    let command_begin = profile_time();
    let seconds = if platform::silicon() { silicon_command_seconds(count, position) } else { 0.0 };
    if !tt_backend::issue(mesh.shards, 400_000_000 * (layers * count + 1), seconds) {
        let read = |shard, addr| {
            let mut word = [0; 4];
            platform::read_l1(shard, addr, &mut word).map(|()| u32::from_le_bytes(word))
        };
        for shard in 0..mesh.shards {
            let sentinel = read(shard, TT_L1_SENTINEL_ADDR)?;
            let go = read(shard, TT_L1_GO_ADDR)?;
            eprintln!("BRISC shard {shard}: sentinel 0x{sentinel:08x}, GO {go}");
            for peer in 0..mesh.shards / mesh.chips {
                let offset = 4 * peer as u32;
                let arrivals = read(shard, TT_L1_ALLGATHER_ARRIVE_ADDR + offset)?;
                let target = read(shard, TT_L1_ALLGATHER_TARGET_ADDR + offset)?;
                eprintln!("  sender {peer}: arrivals {arrivals}, target {target}");
            }
        }
        return Err("BRISC command did not finish".into());
    }
    if let (Some(stage_begin), Some(command_begin)) = (stage_begin, command_begin) {
        let command_end = Instant::now();
        profile.stage += (command_begin - stage_begin).as_secs_f64();
        profile.command += (command_end - command_begin).as_secs_f64();
        profile.tokens += count;
        let mut cycles = [0u8; 4 * TT_PROFILE_STAGES as usize];
        platform::read_l1(0, TT_L1_PROFILE_STAGE_ADDR, &mut cycles)?;
        for (total, word) in profile.device.iter_mut().zip(cycles.chunks_exact(4)) {
            *total += u64::from(u32::from_le_bytes([word[0], word[1], word[2], word[3]]));
        }
    }
    Ok(())
}

fn report_profile(label: &str, profile: &HostProfile) {
    if profile.tokens == 0 {
        return;
    }
    const NAMES: [&str; constants::TT_PROFILE_STAGES as usize] = [
        "embedding",
        "rms norm",
        "q/k/v",
        "rope",
        "kv cache",
        "attention",
        "o project",
        "router",
        "experts",
        "swiglu",
        "residual",
        "logits",
        "completion",
    ];
    let tokens = profile.tokens as f64;
    let total: u64 = profile.device.iter().sum();
    eprintln!("{label} profile: {} tokens, shard 0 BRISC timeline (includes waits and overlap)", profile.tokens);
    for (name, &cycles) in NAMES.iter().zip(&profile.device) {
        let share = if total != 0 { 100.0 * cycles as f64 / total as f64 } else { 0.0 };
        eprintln!("  {name:<10} {:>12.0} cycles/token  {share:>5.1}%", cycles as f64 / tokens);
    }
    eprintln!("  total      {:>12.0} cycles/token", total as f64 / tokens);
    let setup = profile.stage * 1000.0 / tokens;
    eprint!("host: setup {setup:.3} ms/token, command {:.3} ms/token", profile.command * 1000.0 / tokens);
    if profile.logits_tokens != 0 {
        let argmax = profile.argmax * 1000.0 / profile.logits_tokens as f64;
        eprint!(", argmax {argmax:.3} ms/logits token ({} tokens)", profile.logits_tokens);
    }
    eprintln!();
}

/// Whether --check compares the final residual (exact_residual): the KV cache, and the logits where decode needs them,
/// are what --check holds the device to; the residual is a convenience, checked while it is cheap and the device keeps
/// it. TTLAB_CHECK_RESIDUAL=0 turns it off for a build or design that doesn't (a design that never keeps it changes the
/// default here).
fn check_residual() -> Result<bool, Error> {
    match std::env::var_os("TTLAB_CHECK_RESIDUAL") {
        None => Ok(true),
        Some(v) if v == "1" => Ok(true),
        Some(v) if v == "0" => Ok(false),
        Some(_) => Err("TTLAB_CHECK_RESIDUAL must be 0 or 1".into()),
    }
}

/// The device's run on the open platform's placement (weights uploaded, the prompt this process runs chosen): `body`,
/// then the platform closed; on failure every RISC back in reset first.
fn with_runtime(
    w: &mut DeviceWeights,
    run: &RunOptions,
    count: usize,
    body: impl FnOnce(&mut DeviceWeights, &Mesh, usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let mesh = open_runtime(run.sim_path, run.shards)?;
    let ran = (|| {
        tt_backend::configure_mesh(&mesh);
        w.upload(&mesh)?;
        let prompt = platform::fork_prompts(count, run.jobs)?;
        body(w, &mesh, prompt)
    })();
    match ran {
        Ok(()) => platform::close(),
        Err(_) => abort_runtime(&mesh),
    }
    ran
}

/// --check on the simulator or silicon: each prompt (`layer_limit` layers; 0: all) through prefill commands of the
/// prefill chunk (1: token commands), each command's KV cache rows checked against the device proxy's, bit for bit, and
/// the last one's residual and logits, then each generated token's KV cache rows, residual and logits. With -n 0 (no
/// generated tokens), no command computes logits and each one's residual is checked instead.
fn firmware_check(run: &RunOptions, prompts: &[Prompt], layer_limit: usize) -> Result<(), Error> {
    use constants::*;
    let chunk = resolve_prefill_chunk(run.prefill_chunk)?;
    let residual = check_residual()?;
    if prompts.iter().any(|p| p.limit == 0) && !residual {
        return Err("--check with -n 0 checks the residual, which TTLAB_CHECK_RESIDUAL=0 turns off".into());
    }
    let mut w = DeviceWeights::open(run.hf_path)?;
    let layers = if layer_limit == 0 { w.hf.config.layers } else { layer_limit };
    if layers > w.hf.config.layers {
        return Err("--debug-layers is too large".into());
    }
    validate_firmware_model(&w, run.shards)?;
    let label = if run.sim_path.is_some() { "sim" } else { "silicon" };
    with_runtime(&mut w, run, prompts.len(), |w, mesh, index| {
        let prompt = &prompts[index];
        let (tokens, generation) = (&prompt.tokens[..], prompt.limit);
        let logits = generation != 0;
        let capacity = tokens.len() + generation;
        let tensors = Tensors::new(w, capacity)?;
        let mut device = Device::start(w, mesh, &tensors, layers)?;
        let w = &*w;
        let inputs = ProxyInputs::new(w);
        let norm_shards = if mesh.chips > 1 { 1 } else { mesh.shards / mesh.chips };
        let mut proxy = DeviceProxy::new(w, &tensors, &inputs, capacity, norm_shards, mesh.helper_runs as usize);
        proxy.split.pieces = (mesh.shards / TT_GPT_OSS_KV_HEADS as usize).max(1);
        let partners = mesh.shards > TT_GPT_OSS_KV_HEADS as usize;
        let (mut command_seconds, mut proxy_logits_seconds, mut kv_seconds) = (0.0, 0.0, 0.0);
        let mut checked = 0;
        let mut out = std::io::stdout();
        // The prompt in prefill commands of `chunk` tokens (1: token commands), as inference issues them: each
        // command's KV cache rows are checked, and only the last computes logits, which are checked; then the checked
        // decode below continues from there, checking each token's KV cache rows and logits. With -n 0 none computes
        // logits, and each command's residual is checked instead.
        let mut first = 0;
        while first < tokens.len() {
            let count = chunk.min(tokens.len() - first);
            let last = logits && first + count == tokens.len();
            let begin = Instant::now();
            if chunk == 1 {
                device.token(tokens[first], first, last, true)?;
            } else {
                device.prefill(&tokens[first..first + count], first, last)?;
            }
            let seconds = begin.elapsed().as_secs_f64();
            proxy.split.halves = chunk == 1 && partners;
            // A prefill command's batches of TT_MVMUL_ROWS_MAX tokens split their positions over each shard's group.
            proxy.split.group_tiles = if chunk == 1 { 0 } else { 1 + mesh.helpers };
            let rows = TT_MVMUL_ROWS_MAX as usize;
            for i in 0..count {
                proxy.split.split_count = first + count.min((i / rows + 1) * rows);
                proxy.forward_token(tokens[first + i], first + i, layers)?;
            }
            let kv_begin = Instant::now();
            exact_kv_cache(&device.descriptors, mesh.shards, &proxy.proxy, first, first + count)?;
            kv_seconds += kv_begin.elapsed().as_secs_f64();
            first += count;
            if !logits {
                exact_residual(mesh.shards, proxy.proxy.x(), first - 1, layers)?;
            }
            let at = format!("{label} {layers}-layer prefill to position {first}/{}", tokens.len());
            let what = if logits { "KV cache" } else { "KV cache and residual" };
            let _ = writeln!(out, "{at} command {seconds:.6} s, {what} exact");
            if first == tokens.len() && logits {
                proxy_logits_seconds += proxy.finish_logits();
                if residual {
                    exact_residual(mesh.shards, proxy.proxy.x(), first - 1, layers)?;
                }
                exact("logits", device.logits(), proxy.proxy.logits(), first - 1, layers)?;
                checked += 1;
                let _ = writeln!(out, "{}", if residual { "  residual and logits exact" } else { "  logits exact" });
            }
        }
        if !logits {
            tt_backend::stop_firmware(mesh);
            let _ = writeln!(out, "{label} logits skipped (-n 0): {layers} layers checked");
            let _ = writeln!(out, "{label} KV cache check total {kv_seconds:.3} s");
            device.report_profiles();
            return Ok(());
        }
        let mut current = tensor::first_argmax(device.logits()) as u32;
        for i in 0..generation {
            let position = tokens.len() + i;
            let begin = Instant::now();
            device.token(current, position, true, false)?;
            let seconds = begin.elapsed().as_secs_f64();
            let at = format!("{label} {layers}-layer token {}/{generation}", i + 1);
            let _ = writeln!(out, "{at} command {seconds:.6} s, next token {current}");
            proxy.split.halves = partners;
            proxy.split.group_tiles = 0;
            proxy.forward_token(current, position, layers)?;
            let kv_begin = Instant::now();
            exact_kv_cache(&device.descriptors, mesh.shards, &proxy.proxy, position, position + 1)?;
            kv_seconds += kv_begin.elapsed().as_secs_f64();
            let logits_seconds = proxy.finish_logits();
            if residual {
                exact_residual(mesh.shards, proxy.proxy.x(), position, layers)?;
            }
            exact("logits", device.logits(), proxy.proxy.logits(), position, layers)?;
            current = tensor::first_argmax(device.logits()) as u32;
            command_seconds += seconds;
            proxy_logits_seconds += logits_seconds;
            checked += 1;
            let exact = if residual { "KV cache, residual and logits" } else { "KV cache and logits" };
            let _ = writeln!(out, "  {exact} exact");
        }
        tt_backend::stop_firmware(mesh);
        let _ = writeln!(out, "{label} logits exact match: {checked} tokens, {VOCAB} values each");
        let average = command_seconds / generation as f64;
        let _ = writeln!(out, "{label} token commands total {command_seconds:.3} s, avg {average:.6} s/token");
        let _ = writeln!(out, "proxy logits total {proxy_logits_seconds:.3} s");
        let _ = writeln!(out, "{label} KV cache check total {kv_seconds:.3} s");
        device.report_profiles();
        Ok(())
    })
}

/// Inference on the simulator or silicon: each prompt (forked from one load) through prefill commands of the prefill
/// chunk, then greedy decode.
fn firmware_inference(run: &RunOptions, tokenizer: &Tokenizer, prompts: &[Prompt]) -> Result<(), Error> {
    if prompts.iter().any(|p| p.tokens.is_empty()) {
        return Err("TT firmware inference needs at least one prompt token".into());
    }
    let chunk = resolve_prefill_chunk(run.prefill_chunk)?;
    let mut w = DeviceWeights::open(run.hf_path)?;
    validate_firmware_model(&w, run.shards)?;
    with_runtime(&mut w, run, prompts.len(), |w, mesh, index| {
        let prompt = &prompts[index];
        let layers = w.hf.config.layers;
        let tensors = Tensors::new(w, prompt.tokens.len() + prompt.limit)?;
        let mut device = Device::start(w, mesh, &tensors, layers)?;
        let begin = Instant::now();
        device.prefill_tokens(&prompt.tokens, 0, chunk, true)?;
        let prefill_seconds = begin.elapsed().as_secs_f64();
        let next = device.argmax(true);
        let step = |token, position| {
            device.token(token, position, true, false)?;
            Ok(device.argmax(false))
        };
        print_generation(tokenizer, prompt, w.hf.config.eos_token_id, prefill_seconds, next, step)?;
        tt_backend::stop_firmware(mesh);
        device.report_profiles();
        Ok(())
    })
}

/// The device proxy against the CPU model, the one reference: the proxy has the device's arithmetic (BF16 and BFP8
/// tensors, Tensix and SFPU rounding) and the reference the checkpoint's, so they are compared as next-token
/// distributions at every prompt token, not bit for bit.
fn proxy_check(hf_path: &str, tokens: &[u32], layer_limit: usize) -> Result<(), Error> {
    if tokens.is_empty() {
        return Err("device proxy check needs at least one prompt token".into());
    }
    let w = DeviceWeights::open(hf_path)?;
    let all = w.hf.config.layers;
    let layers = if layer_limit == 0 || layer_limit > all { all } else { layer_limit };
    let count = tokens.len();
    let tensors = Tensors::new(&w, count)?;
    let inputs = ProxyInputs::new(&w);
    let mut proxy = DeviceProxy::new(&w, &tensors, &inputs, count, 1, platform::helper_runs()? as usize);
    let weights = model::Weights::from_hf(&w.hf)?;
    let mut reference = model::Model::new(weights, count, "", 1)?;
    reference.limit_layers(layers)?;
    let (mut kl_sum, mut kl_max, mut kl_max_position, mut rel_rms_sum, mut top_matches) = (0.0, 0.0, 0, 0.0, 0);
    let begin = Instant::now();
    for (position, &token) in tokens.iter().enumerate() {
        let token_begin = Instant::now();
        proxy.forward_token(token, position, layers)?;
        proxy.finish_logits();
        let reference_logits = reference.forward(token, position)?;
        let proxy_logits = proxy.proxy.logits();
        let kl = logits_kl(reference_logits, proxy_logits);
        let same = tensor::first_argmax(reference_logits) == tensor::first_argmax(proxy_logits);
        let rel_rms = compare(proxy_logits, reference_logits).relative_rms_error;
        println!(
            "device proxy check token {}/{count}: {:.3} s, KL {kl:.2e}, top token {}, logit rel RMS {rel_rms:.3e}",
            position + 1,
            token_begin.elapsed().as_secs_f64(),
            if same { "same" } else { "differs" },
        );
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
            kl_max_position = position;
        }
        rel_rms_sum += rel_rms;
        top_matches += usize::from(same);
    }
    let seconds = begin.elapsed().as_secs_f64();
    let per_token = seconds / count as f64;
    println!(
        "device proxy check complete: {count} tokens, layers {layers}/{all}, {seconds:.3} s, {per_token:.3} s/token"
    );
    println!(
        "against the CPU reference: mean KL {:.5e}, max {:.5e} at token {}; top token same at {top_matches}/{count}; \
         mean logit rel RMS {:.5e}",
        kl_sum / count as f64,
        kl_max,
        kl_max_position + 1,
        rel_rms_sum / count as f64
    );
    println!("last token:");
    print!("{}", logit_diagnostics("device proxy", proxy.proxy.logits(), "CPU", reference.logits()));
    Ok(())
}

/// The device proxy's greedy generation.
fn proxy_generation(hf_path: &str, tokenizer: &Tokenizer, prompt: &Prompt) -> Result<(), Error> {
    if prompt.tokens.is_empty() {
        return Err("device proxy needs at least one prompt token".into());
    }
    let w = DeviceWeights::open(hf_path)?;
    let layers = w.hf.config.layers;
    let capacity = prompt.tokens.len() + prompt.limit;
    let tensors = Tensors::new(&w, capacity)?;
    let inputs = ProxyInputs::new(&w);
    let mut proxy = DeviceProxy::new(&w, &tensors, &inputs, capacity, 1, platform::helper_runs()? as usize);
    let begin = Instant::now();
    for (position, &token) in prompt.tokens.iter().enumerate() {
        proxy.forward_token(token, position, layers)?;
    }
    proxy.finish_logits();
    let prefill_seconds = begin.elapsed().as_secs_f64();
    let next = tensor::first_argmax(proxy.proxy.logits()) as u32;
    let step = |token, position| {
        proxy.forward_token(token, position, layers)?;
        proxy.finish_logits();
        Ok(tensor::first_argmax(proxy.proxy.logits()) as u32)
    };
    print_generation(tokenizer, prompt, w.hf.config.eos_token_id, prefill_seconds, next, step)
}

/// serve's engine on the simulator or silicon: the weights loaded once, one context of `context` positions held on
/// the device between requests.
struct DeviceEngine {
    _weights: DeviceWeights, // read by the device (the simulator's embedding) while it runs
    context: usize,
    prefill_chunk: usize,
    device: Device,
    logits: bool,  // the last call's logits are the device's (a prefill without them leaves none)
    resting: bool, // between rest and the next call
}

impl DeviceEngine {
    fn open(run: &RunOptions, context: usize) -> Result<DeviceEngine, Error> {
        let mut weights = DeviceWeights::open(run.hf_path)?;
        let prefill_chunk = resolve_prefill_chunk(run.prefill_chunk)?;
        validate_firmware_model(&weights, run.shards)?;
        let mesh = open_runtime(run.sim_path, run.shards)?;
        let started = (|| {
            tt_backend::configure_mesh(&mesh);
            weights.upload(&mesh)?;
            let (layers, tensors) = (weights.hf.config.layers, Tensors::new(&weights, context)?);
            Device::start(&mut weights, &mesh, &tensors, layers)
        })();
        match started {
            Ok(device) => {
                Ok(DeviceEngine { _weights: weights, context, prefill_chunk, device, logits: false, resting: false })
            }
            Err(message) => {
                abort_runtime(&mesh);
                Err(message)
            }
        }
    }

    fn check(&self, count: usize, position: usize) -> Result<(), Error> {
        if count == 0 || position + count > self.context {
            return Err("positions past the context".into());
        }
        Ok(())
    }

    /// The device resumed if it is resting: the chips at full power and the firmware started again over the image the
    /// rest kept in L1, on the same weights and KV caches.
    fn wake(&mut self) -> Result<(), Error> {
        if self.resting {
            let begin = Instant::now();
            platform::wake(&self.device.mesh)?;
            tt_backend::start_firmware(&self.device.mesh, self.device.image, true);
            self.resting = false;
            eprintln!("serve: resumed in {:.1} ms", begin.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }
}

impl Drop for DeviceEngine {
    fn drop(&mut self) {
        // A resting chip's tiles are already in reset and may be clock gated: not to be touched.
        if !self.resting {
            tt_backend::stop_firmware(&self.device.mesh);
        }
        platform::close();
    }
}

impl serve::Engine for DeviceEngine {
    fn context(&self) -> usize {
        self.context
    }
    fn vocabulary(&self) -> usize {
        VOCAB
    }
    fn prefill_tokens_per_call(&self) -> usize {
        self.prefill_chunk
    }
    fn resume_point(&self, common: usize, held: usize) -> usize {
        // A sliding-window layer keeps the last window of positions in a ring indexed by position modulo the window,
        // and a position attends to the window - 1 before it. Positions held - window to held - 1 are in the ring, so
        // continuing at p needs p - (window - 1) >= held - window (or nothing overwritten yet).
        let window = constants::TT_GPT_OSS_SLIDING_WINDOW as usize;
        if held <= window || common + 1 >= held { common } else { 0 }
    }
    fn prefill(&mut self, tokens: &[u32], position: usize, logits: bool) -> Result<(), Error> {
        self.check(tokens.len(), position)?;
        self.wake()?;
        self.device.prefill_tokens(tokens, position, self.prefill_chunk, logits)?;
        self.logits = logits;
        Ok(())
    }
    fn decode(&mut self, token: u32, position: usize) -> Result<(), Error> {
        self.check(1, position)?;
        self.wake()?;
        self.device.token(token, position, true, false)?;
        self.logits = true;
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        if self.logits { self.device.logits() } else { &[] }
    }
    fn rest(&mut self) -> Result<(), Error> {
        // Resting from here on even if the device refused part of it: the next call's resume starts the firmware again.
        self.resting = true;
        tt_backend::stop_firmware(&self.device.mesh);
        platform::rest(&self.device.mesh)
    }
}

// -------------------------------------------------------------------------------------------------------------------
// --check's comparisons: the device's logits, residual and KV cache rows against the device proxy's, bit for bit, and
// the proxy's logits against the CPU model's as next-token distributions.

/// Two vectors' agreement: b's RMS, the error's RMS and relative to b's, the cosine, and the largest absolute
/// difference (the first) and where.
#[derive(Default)]
struct Metrics {
    rms_b: f64,
    rms_error: f64,
    relative_rms_error: f64,
    cosine: f64,
    max_abs_error: f32,
    max_index: usize,
}

fn compare(a: &[f32], b: &[f32]) -> Metrics {
    let mut m = Metrics::default();
    let (mut sum_a2, mut sum_b2, mut sum_error2, mut dot_ab) = (0.0, 0.0, 0.0, 0.0);
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        let (av, bv) = (f64::from(a), f64::from(b));
        let error = av - bv;
        sum_a2 += av * av;
        sum_b2 += bv * bv;
        sum_error2 += error * error;
        dot_ab += av * bv;
        if (a - b).abs() > m.max_abs_error {
            m.max_abs_error = (a - b).abs();
            m.max_index = i;
        }
    }
    let count = a.len() as f64;
    m.rms_b = (sum_b2 / count).sqrt();
    m.rms_error = (sum_error2 / count).sqrt();
    m.relative_rms_error = m.rms_error / max(1.0e-30, m.rms_b);
    m.cosine = dot_ab / max(1.0e-30, sum_a2 * sum_b2).sqrt();
    m
}

/// `b` if a < b, else `a` (a NaN `b` never wins).
fn max<T: PartialOrd>(a: T, b: T) -> T {
    if a < b { b } else { a }
}

/// The device's `label` vector against the proxy's, bit for bit, at token `position` through `layers` layers.
fn exact(label: &str, sim: &[f32], proxy: &[f32], position: usize, layers: usize) -> Result<(), String> {
    let Some(i) = sim.iter().zip(proxy).position(|(s, p)| s.to_bits() != p.to_bits()) else { return Ok(()) };
    let m = compare(sim, proxy);
    Err(format!(
        "sim/device-proxy mismatch at token {position} layer {layers} {label}: first {i} sim {} proxy {} \
         rel RMS {:.5e} max abs {:.5e} at {}",
        sim[i], proxy[i], m.relative_rms_error, m.max_abs_error, m.max_index
    ))
}

/// The device's FP32 residual after the last layer (each of `shards` shards' own slice, in its L1 when a command ends:
/// the last token's) against the proxy's. The logits see it only through the output norm's BF16 rounding, so a
/// small error in it, on any chip, shows here first, or only here.
fn exact_residual(shards: usize, proxy: &[f32], position: usize, layers: usize) -> Result<(), String> {
    let mut device = vec![0u8; constants::TT_GPT_OSS_DIM as usize * 4];
    for shard in 0..shards as u32 {
        let first = tt_backend::residual_block_bound(shard, shards as u32) * constants::TT_MVMUL_TILE_DIM;
        let end = tt_backend::residual_block_bound(shard + 1, shards as u32) * constants::TT_MVMUL_TILE_DIM;
        let at = constants::TT_MOE_RESIDUAL_L1_ADDR + 4 * first;
        platform::read_l1(shard as usize, at, &mut device[4 * first as usize..4 * end as usize])?;
    }
    let device: Vec<f32> = device.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
    exact("residual", &device, proxy, position, layers)
}

/// Every layer's KV cache rows for positions `first`..`end`, read back from device DRAM, against the proxy's keys and
/// values as attention reads them (BF16). A row is in its KV head's cache: its block (TT_ATTENTION_BLOCK_TOKENS rows)
/// in piece block / TT_KV_SPREAD_BLOCKS % pieces, each block four faces of 16 dimensions by the block's rows, values
/// kv_value_offset bytes after the keys; a sliding layer's row is the position modulo the window, so it holds only the
/// last window's positions. A command's rows are read a face run at a time.
fn exact_kv_cache(
    layers: &[tt_backend::Layer],
    shards: usize,
    proxy: &tt_backend::Proxy,
    first: usize,
    end: usize,
) -> Result<(), String> {
    use constants::*;
    let window = TT_GPT_OSS_SLIDING_WINDOW as usize;
    let block_tokens = TT_ATTENTION_BLOCK_TOKENS as usize;
    let (tile, heads, head_size) = (TT_MVMUL_TILE_DIM as usize, TT_GPT_OSS_KV_HEADS as usize, TT_GPT_OSS_HEAD_SIZE);
    let spread = TT_KV_SPREAD_BLOCKS as usize;
    let shards_per_head = (shards / heads).max(1);
    let mut rows = vec![0u8; block_tokens * tile * 2];
    for (i, layer) in layers.iter().enumerate() {
        let sliding = i % 2 == 0;
        let pieces = layer.kv_pieces as usize;
        let mut position = if sliding && end > window { first.max(end - window) } else { first };
        while position < end {
            let row = if sliding { position % window } else { position };
            let count = (end - position).min(block_tokens - row % block_tokens);
            let block = row / block_tokens;
            let piece = if pieces == 1 { 0 } else { block / spread % pieces };
            let piece_block = if pieces == 1 { block } else { block / (spread * pieces) * spread + block % spread };
            for head in 0..heads {
                let shard = head * shards_per_head + piece;
                for values in [false, true] {
                    let offset = layer.kv_offsets[shard]
                        + if values { layer.kv_value_offset } else { 0 }
                        + (piece_block as u64) * u64::from(TT_ATTENTION_KEY_BLOCK_BYTES)
                        + (row % block_tokens * tile * 2) as u64;
                    let cache = proxy.cache(i, values);
                    for face in 0..head_size as usize / tile {
                        let face_offset = offset + face as u64 * u64::from(TT_ATTENTION_KEY_FACE_BYTES);
                        platform::read_dram(layer.kv_channels[shard], face_offset, &mut rows[..count * tile * 2])?;
                        for r in 0..count {
                            for lane in 0..tile {
                                let dim = face * tile + lane;
                                let value = cache[((position + r) * heads + head) * head_size as usize + dim];
                                let want = tt_backend::fp32_to_bf16(value);
                                let at = 2 * (r * tile + lane);
                                let got = u16::from_le_bytes([rows[at], rows[at + 1]]);
                                if got != want {
                                    let kind = if values { "value" } else { "key" };
                                    return Err(format!(
                                        "sim/device-proxy mismatch at token {} layer {i} KV head {head} {kind} \
                                         dimension {dim}: sim 0x{got:04x} proxy 0x{want:04x}",
                                        position + r
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            position += count;
        }
    }
    Ok(())
}

/// KL(reference || proxy) of the two logit vectors' softmaxes over the whole vocabulary, in nats.
fn logits_kl(reference: &[f32], proxy: &[f32]) -> f64 {
    let largest = |v: &[f32]| v.iter().fold(v[0], |m, &x| if m < x { x } else { m });
    let (r_max, p_max) = (f64::from(largest(reference)), f64::from(largest(proxy)));
    let (mut r_sum, mut p_sum) = (0.0, 0.0);
    for (&r, &p) in reference.iter().zip(proxy) {
        r_sum += tensor::exp_wide(f64::from(r) - r_max);
        p_sum += tensor::exp_wide(f64::from(p) - p_max);
    }
    let (r_log, p_log) = (r_max + tensor::ln_wide(r_sum), p_max + tensor::ln_wide(p_sum));
    let mut kl = 0.0;
    for (&r, &p) in reference.iter().zip(proxy) {
        let r = f64::from(r) - r_log;
        kl += tensor::exp_wide(r) * (r - (f64::from(p) - p_log));
    }
    max(0.0, kl)
}

/// The indices of `values`' `count` largest, largest first, equal values by index.
fn top_indices(values: &[f32], count: usize) -> Vec<usize> {
    let order = |&a: &usize, &b: &usize| values[b].total_cmp(&values[a]).then(a.cmp(&b));
    let mut indices: Vec<usize> = (0..values.len()).collect();
    if count < indices.len() {
        indices.select_nth_unstable_by(count, order);
        indices.truncate(count);
    }
    indices.sort_unstable_by(order);
    indices
}

/// The softmaxes' KL(p || q) over the union of their top `count` tokens.
fn softmax_kl_on_union(p_logits: &[f32], q_logits: &[f32], p_top: &[usize], q_top: &[usize], count: usize) -> f64 {
    let mut tokens = Vec::with_capacity(count * 2);
    for i in 0..count {
        tokens.push(p_top[i]);
        if !tokens.contains(&q_top[i]) {
            tokens.push(q_top[i]);
        }
    }
    let (mut p_max, mut q_max) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &token in &tokens {
        p_max = max(p_max, p_logits[token]);
        q_max = max(q_max, q_logits[token]);
    }
    let (mut p_sum, mut q_sum) = (0.0, 0.0);
    for &token in &tokens {
        p_sum += tensor::exp_wide(f64::from(p_logits[token] - p_max));
        q_sum += tensor::exp_wide(f64::from(q_logits[token] - q_max));
    }
    let mut kl = 0.0;
    for &token in &tokens {
        let p = tensor::exp_wide(f64::from(p_logits[token] - p_max)) / p_sum;
        let q = tensor::exp_wide(f64::from(q_logits[token] - q_max)) / q_sum;
        kl += p * tensor::ln_wide(p / max(q, 1.0e-300));
    }
    kl
}

/// How two logit vectors agree: their distribution metrics, top-20 overlaps, each one's top token's rank in the
/// other, the KL both ways on the top-20 union and the top 10 side by side.
fn logit_diagnostics(a_label: &str, a: &[f32], b_label: &str, b: &[f32]) -> String {
    let (a_top, b_top) = (top_indices(a, 20), top_indices(b, 20));
    let m = compare(a, b);
    let count = a.len() as f64;
    let a_mean = a.iter().fold(0.0, |s, &x| s + f64::from(x)) / count;
    let b_mean = b.iter().fold(0.0, |s, &x| s + f64::from(x)) / count;
    let (mut dot, mut a2, mut b2) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x) - a_mean, f64::from(y) - b_mean);
        dot += x * y;
        a2 += x * x;
        b2 += y * y;
    }
    let pearson = dot / max(1.0e-30, a2 * b2).sqrt();
    let rank = |v: &[f32], token: usize| 1 + v.iter().filter(|&&x| x > v[token]).count();
    let overlap = |n: usize| a_top[..n].iter().map(|x| b_top[..n].iter().filter(|&y| y == x).count()).sum::<usize>();
    let mut text = format!(
        "logit distribution: cosine {:.6}, pearson {pearson:.6}, rel RMS {:.5e}, RMS error {:.5e}, max abs {:.5e} \
         at {}\n",
        m.cosine, m.relative_rms_error, m.rms_error, m.max_abs_error, m.max_index
    );
    text += &format!("top overlap: @5 {}/5, @10 {}/10, @20 {}/20\n", overlap(5), overlap(10), overlap(20));
    text += &format!(
        "reciprocal ranks: {b_label} top token {} is {a_label} rank {}; {a_label} top token {} is {b_label} rank {}\n",
        b_top[0],
        rank(a, b_top[0]),
        a_top[0],
        rank(b, a_top[0])
    );
    text += &format!(
        "KL on top-20 union: {b_label}||{a_label} {:.5e}, {a_label}||{b_label} {:.5e}\n",
        softmax_kl_on_union(b, a, &b_top, &a_top, 20),
        softmax_kl_on_union(a, b, &a_top, &b_top, 20)
    );
    text += "top 10 logits:\n";
    for i in 0..10 {
        text += &format!(
            "  rank {i:2}: {b_label} token {:6} logit {:>9.3} | {a_label} token {:6} logit {:>9.3}\n",
            b_top[i], b[b_top[i]], a_top[i], a[a_top[i]]
        );
    }
    text
}

#[allow(unsafe_code)]
unsafe extern "C" {
    // The C library's.
    fn signal(signal: i32, handler: usize) -> usize;
}
