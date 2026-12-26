#include "weights.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

bool read_bytes(std::ifstream& in, void* dst, std::size_t count) {
    if (count == 0) {
        return true;
    }
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(count));
    return in.good() && static_cast<std::size_t>(in.gcount()) == count;
}

std::uint32_t read_u32_le(std::ifstream& in, const char* context) {
    std::uint8_t buf[4];
    if (!read_bytes(in, buf, 4)) {
        throw std::runtime_error(std::string("truncated weights file while reading ") + context);
    }
    return static_cast<std::uint32_t>(buf[0]) |
           (static_cast<std::uint32_t>(buf[1]) << 8) |
           (static_cast<std::uint32_t>(buf[2]) << 16) |
           (static_cast<std::uint32_t>(buf[3]) << 24);
}

std::string format_shape(const std::vector<std::uint32_t>& shape) {
    std::ostringstream oss;
    oss << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << ']';
    return oss.str();
}

}  // namespace

WeightMap load_weights_file(const std::string& path, WeightFileStats* stats) {
    const auto start = std::chrono::steady_clock::now();

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open weights file: " + path);
    }

    const std::streamoff end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("failed to determine weights file size: " + path);
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
    in.seekg(0, std::ios::beg);

    char magic[4];
    if (!read_bytes(in, magic, 4)) {
        throw std::runtime_error("truncated weights file: missing magic header");
    }
    if (std::memcmp(magic, "GP2W", 4) != 0) {
        throw std::runtime_error("invalid weights file magic tag: expected GP2W");
    }

    const std::uint32_t version = read_u32_le(in, "version");
    if (version != 1) {
        throw std::runtime_error("unsupported weights file version: " + std::to_string(version));
    }

    const std::uint32_t tensor_count = read_u32_le(in, "tensor count");

    WeightMap weights;
    weights.reserve(tensor_count);
    std::uint64_t total_params = 0;

    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        const std::uint32_t name_len = read_u32_le(in, "tensor name length");
        if (name_len == 0 || name_len > 4096) {
            throw std::runtime_error("invalid tensor name length: " + std::to_string(name_len));
        }

        std::string name(name_len, '\0');
        if (!read_bytes(in, &name[0], name_len)) {
            throw std::runtime_error("truncated weights file while reading tensor name");
        }

        const std::uint32_t ndim = read_u32_le(in, "tensor ndim");
        if (ndim == 0 || ndim > 8) {
            throw std::runtime_error("invalid tensor ndim for " + name + ": " + std::to_string(ndim));
        }

        LoadedTensor tensor;
        tensor.shape.resize(ndim);
        std::size_t num_elements = 1;
        for (std::uint32_t d = 0; d < ndim; ++d) {
            const std::uint32_t dim = read_u32_le(in, "tensor dimension");
            tensor.shape[d] = dim;
            if (dim > 0 && num_elements > std::numeric_limits<std::size_t>::max() / dim) {
                throw std::runtime_error("tensor size overflow for " + name);
            }
            num_elements *= dim;
        }

        if (static_cast<std::uint64_t>(num_elements) > file_size / sizeof(float)) {
            throw std::runtime_error("truncated weights file: tensor " + name + " exceeds file size");
        }

        tensor.data.resize(num_elements);
        if (!read_bytes(in, tensor.data.data(), num_elements * sizeof(float))) {
            throw std::runtime_error("truncated weights file while reading data for " + name);
        }

        if (!weights.emplace(std::move(name), std::move(tensor)).second) {
            throw std::runtime_error("duplicate tensor in weights file");
        }
        total_params += num_elements;
    }

    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    if (stats) {
        stats->tensor_count = tensor_count;
        stats->param_count = total_params;
        stats->file_size_bytes = file_size;
        stats->load_time_ms = elapsed_ms;
    }

    return weights;
}

void validate_weights(const WeightMap& weights, const std::vector<TensorSpec>& expected) {
    for (const auto& spec : expected) {
        const auto it = weights.find(spec.name);
        if (it == weights.end()) {
            throw std::runtime_error("missing tensor: " + spec.name);
        }
        if (it->second.shape != spec.shape) {
            throw std::runtime_error(
                "wrong shape for tensor " + spec.name + ": expected " +
                format_shape(spec.shape) + ", got " + format_shape(it->second.shape));
        }
    }
}

std::vector<TensorSpec> gpt2_124m_specs() {
    constexpr std::uint32_t vocab_size = 50257;
    constexpr std::uint32_t n_positions = 1024;
    constexpr std::uint32_t n_embd = 768;
    constexpr std::uint32_t n_layer = 12;

    std::vector<TensorSpec> specs;
    specs.reserve(148);

    specs.push_back({"wte.weight", {vocab_size, n_embd}});
    specs.push_back({"wpe.weight", {n_positions, n_embd}});

    for (std::uint32_t i = 0; i < n_layer; ++i) {
        const std::string prefix = "h." + std::to_string(i) + ".";
        specs.push_back({prefix + "ln_1.weight", {n_embd}});
        specs.push_back({prefix + "ln_1.bias", {n_embd}});
        specs.push_back({prefix + "attn.c_attn.weight", {n_embd, 3 * n_embd}});
        specs.push_back({prefix + "attn.c_attn.bias", {3 * n_embd}});
        specs.push_back({prefix + "attn.c_proj.weight", {n_embd, n_embd}});
        specs.push_back({prefix + "attn.c_proj.bias", {n_embd}});
        specs.push_back({prefix + "ln_2.weight", {n_embd}});
        specs.push_back({prefix + "ln_2.bias", {n_embd}});
        specs.push_back({prefix + "mlp.c_fc.weight", {n_embd, 4 * n_embd}});
        specs.push_back({prefix + "mlp.c_fc.bias", {4 * n_embd}});
        specs.push_back({prefix + "mlp.c_proj.weight", {4 * n_embd, n_embd}});
        specs.push_back({prefix + "mlp.c_proj.bias", {n_embd}});
    }

    specs.push_back({"ln_f.weight", {n_embd}});
    specs.push_back({"ln_f.bias", {n_embd}});

    return specs;
}

WeightMap load_gpt2_weights(const std::string& path, WeightFileStats* stats) {
    WeightMap weights = load_weights_file(path, stats);
    validate_weights(weights, gpt2_124m_specs());
    return weights;
}

Tensor as_tensor(const LoadedTensor& lt) {
    if (lt.shape.size() == 1) {
        Tensor t(1, lt.shape[0]);
        t.data = lt.data;
        return t;
    }
    if (lt.shape.size() == 2) {
        Tensor t(lt.shape[0], lt.shape[1]);
        t.data = lt.data;
        return t;
    }
    throw std::invalid_argument("as_tensor: only 1D and 2D tensors are supported");
}
