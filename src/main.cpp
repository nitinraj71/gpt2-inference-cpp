#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "attention.h"
#include "layers.h"
#include "tensor.h"
#include "weights.h"

namespace {

int run_check_attn(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: gpt2 --check-attn <weights_path> <tok1> [tok2 ...]\n";
        return 1;
    }

    const std::string weights_path = argv[2];
    std::vector<std::size_t> token_ids;
    for (int i = 3; i < argc; ++i) {
        token_ids.push_back(std::stoull(argv[i]));
    }

    const WeightMap weights = load_gpt2_weights(weights_path);
    const Tensor wte = as_tensor(weights.at("wte.weight"));
    const Tensor wpe = as_tensor(weights.at("wpe.weight"));

    const std::size_t T = token_ids.size();
    const std::size_t C = wte.cols;

    // Embed tokens and add positional embeddings: x has shape (T, C)
    Tensor x(T, C);
    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t tok = token_ids[t];
        if (tok >= wte.rows) {
            throw std::invalid_argument("token id out of range");
        }
        for (std::size_t c = 0; c < C; ++c) {
            x.at(t, c) = wte.at(tok, c) + wpe.at(t, c);
        }
    }

    const Tensor ln1_w = as_tensor(weights.at("h.0.ln_1.weight"));
    const Tensor ln1_b = as_tensor(weights.at("h.0.ln_1.bias"));
    const Tensor ln1_out = layer_norm(x, ln1_w, ln1_b);  // (T, C)

    const Tensor c_attn_w = as_tensor(weights.at("h.0.attn.c_attn.weight"));
    const Tensor c_attn_b = as_tensor(weights.at("h.0.attn.c_attn.bias"));
    const Tensor c_proj_w = as_tensor(weights.at("h.0.attn.c_proj.weight"));
    const Tensor c_proj_b = as_tensor(weights.at("h.0.attn.c_proj.bias"));

    const Tensor attn_out = multi_head_attention(ln1_out, c_attn_w, c_attn_b, c_proj_w, c_proj_b, 12);

    std::cout << std::setprecision(9);
    for (std::size_t i = 0; i < attn_out.data.size(); ++i) {
        if (i > 0) std::cout << ' ';
        std::cout << attn_out.data[i];
    }
    std::cout << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--check-attn") {
            return run_check_attn(argc, argv);
        }

        const std::string weights_path = argc > 1 ? argv[1] : "weights/gpt2.bin";
        WeightFileStats stats;
        load_gpt2_weights(weights_path, &stats);

        const double size_mb = static_cast<double>(stats.file_size_bytes) / (1024.0 * 1024.0);
        std::cout << "Loaded GPT-2 weights from " << weights_path << '\n'
                  << "  tensors:    " << stats.tensor_count << '\n'
                  << "  parameters: " << stats.param_count << '\n'
                  << std::fixed << std::setprecision(2)
                  << "  file size:  " << stats.file_size_bytes << " bytes (" << size_mb << " MB)\n"
                  << "  load time:  " << stats.load_time_ms << " ms\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
