// Fixed-token CPU comparison with the pinned llama.cpp C API.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--cpu-features") {
        llama_backend_init();
        std::cout << llama_print_system_info() << '\n';
        llama_backend_free();
        return 0;
    }
    if (argc != 4) return 2;
    int threads = std::stoi(argv[2]), count = std::stoi(argv[3]);
    std::vector<llama_token> prompt;
    for (llama_token id; std::cin >> id;) prompt.push_back(id);
    if (threads < 1 || threads > 2 || count < 2 || count > 128 ||
        prompt.empty() || prompt.size() > 8192) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = prompt.size() + count + 8;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> output;
    output.reserve(count);
    auto forward = [ctx](llama_token *data, int n) {
        if (llama_decode(ctx, llama_batch_get_one(data, n)) != 0)
            throw std::runtime_error("llama_decode failed");
        llama_synchronize(ctx);
    };
    auto start = Clock::now();
    for (size_t i = 0; i < prompt.size(); i += 128)
        forward(prompt.data() + i, std::min<size_t>(128, prompt.size() - i));
    auto prefilled = Clock::now();
    Clock::time_point first, last;
    for (int i = 0; i < count; ++i) {
        auto *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) return 5;
        output.push_back(std::max_element(logits, logits + vocab) - logits);
        last = Clock::now();
        if (i == 0) first = last;
        // Match the CLI profiler, including the unmeasured final KV update.
        forward(&output.back(), 1);
    }
    // Echo the actual input and requested context outside the measured region.
    std::printf("{\"threads\":%d,\"requested_context\":%u,\"prompt_tokens\":[", threads, cp.n_ctx);
    for (size_t i = 0; i < prompt.size(); ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
    std::printf("],\"prefill_ms\":%.9f,\"ttft_ms\":%.9f,\"profile_decode_ms\":%.9f,"
                "\"profile_decode_tokens_per_sec\":%.9f,\"tokens\":[",
                ms(start, prefilled), ms(start, first), ms(first, last), (count-1)*1000.0/ms(first, last));
    for (int i = 0; i < count; ++i) std::printf("%s%d", i ? "," : "", output[i]);
    std::puts("]}");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
