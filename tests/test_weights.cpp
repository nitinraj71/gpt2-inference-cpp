#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "weights.h"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
    if (!ok) ++failures;
}

void write_u32_le(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFF));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
}

void write_f32_le(std::vector<std::uint8_t>& buf, float v) {
    std::uint8_t bytes[4];
    std::memcpy(bytes, &v, 4);
    buf.insert(buf.end(), bytes, bytes + 4);
}

struct TestTensor {
    std::string name;
    std::vector<std::uint32_t> shape;
    std::vector<float> data;
};

std::vector<std::uint8_t> build_gp2w_bytes(const char magic[4],
                                           std::uint32_t version,
                                           const std::vector<TestTensor>& tensors) {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), magic, magic + 4);
    write_u32_le(buf, version);
    write_u32_le(buf, static_cast<std::uint32_t>(tensors.size()));

    for (const auto& t : tensors) {
        write_u32_le(buf, static_cast<std::uint32_t>(t.name.size()));
        buf.insert(buf.end(), t.name.begin(), t.name.end());
        write_u32_le(buf, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint32_t d : t.shape) {
            write_u32_le(buf, d);
        }
        for (float v : t.data) {
            write_f32_le(buf, v);
        }
    }
    return buf;
}

std::string write_temp_file(const std::string& filename, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(filename, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    return filename;
}

bool throws_runtime_error(const std::string& path,
                          const std::vector<TensorSpec>* specs = nullptr) {
    try {
        WeightMap w = load_weights_file(path);
        if (specs) {
            validate_weights(w, *specs);
        }
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

}  // namespace

int main() {
    const std::vector<TestTensor> valid_tensors = {
        {"wte.weight", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}},
        {"ln_f.bias", {3}, {0.5f, -0.5f, 1.25f}},
    };
    const std::vector<TensorSpec> expected_specs = {
        {"wte.weight", {2, 3}},
        {"ln_f.bias", {3}},
    };

    // 1. Valid small file
    {
        const auto bytes = build_gp2w_bytes("GP2W", 1, valid_tensors);
        const std::string path = write_temp_file("test_valid.bin", bytes);
        WeightFileStats stats;
        WeightMap loaded = load_weights_file(path, &stats);
        validate_weights(loaded, expected_specs);

        check(stats.tensor_count == 2, "valid tensor count");
        check(stats.param_count == 9, "valid param count");
        check(stats.file_size_bytes == bytes.size(), "valid file size");
        check(loaded.at("wte.weight").shape == std::vector<std::uint32_t>{2, 3}, "valid 2D shape");
        check(loaded.at("wte.weight").data == valid_tensors[0].data, "valid 2D data");
        check(loaded.at("ln_f.bias").shape == std::vector<std::uint32_t>{3}, "valid 1D shape");
        check(loaded.at("ln_f.bias").data == valid_tensors[1].data, "valid 1D data");
        std::remove(path.c_str());
    }

    // 2. Wrong magic tag
    {
        const auto bytes = build_gp2w_bytes("BAD!", 1, valid_tensors);
        const std::string path = write_temp_file("test_bad_magic.bin", bytes);
        check(throws_runtime_error(path), "rejects wrong magic tag");
        std::remove(path.c_str());
    }

    // 3. Wrong version
    {
        const auto bytes = build_gp2w_bytes("GP2W", 2, valid_tensors);
        const std::string path = write_temp_file("test_bad_version.bin", bytes);
        check(throws_runtime_error(path), "rejects wrong version");
        std::remove(path.c_str());
    }

    // 4. Truncated header and truncated tensor data
    {
        const auto bytes = build_gp2w_bytes("GP2W", 1, valid_tensors);
        const std::vector<std::uint8_t> short_header(bytes.begin(), bytes.begin() + 6);
        const std::string p1 = write_temp_file("test_trunc_hdr.bin", short_header);
        check(throws_runtime_error(p1), "rejects truncated header");
        std::remove(p1.c_str());

        const std::vector<std::uint8_t> short_data(bytes.begin(), bytes.end() - 4);
        const std::string p2 = write_temp_file("test_trunc_data.bin", short_data);
        check(throws_runtime_error(p2), "rejects truncated tensor data");
        std::remove(p2.c_str());
    }

    // 5. Missing tensor
    {
        const std::vector<TestTensor> partial = {valid_tensors[0]};
        const auto bytes = build_gp2w_bytes("GP2W", 1, partial);
        const std::string path = write_temp_file("test_missing.bin", bytes);
        check(throws_runtime_error(path, &expected_specs), "rejects missing tensor");
        std::remove(path.c_str());
    }

    // 6. Wrong shape
    {
        const std::vector<TestTensor> wrong_shape = {
            {"wte.weight", {3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}},
            {"ln_f.bias", {3}, {0.5f, -0.5f, 1.25f}},
        };
        const auto bytes = build_gp2w_bytes("GP2W", 1, wrong_shape);
        const std::string path = write_temp_file("test_wrong_shape.bin", bytes);
        check(throws_runtime_error(path, &expected_specs), "rejects wrong shape");
        std::remove(path.c_str());
    }

    // 7. GPT-2 124M spec count check
    {
        const auto specs = gpt2_124m_specs();
        std::uint64_t total_params = 0;
        for (const auto& s : specs) {
            std::uint64_t n = 1;
            for (std::uint32_t d : s.shape) n *= d;
            total_params += n;
        }
        check(specs.size() == 148, "gpt2 124M spec has 148 tensors");
        check(total_params == 124439808ULL, "gpt2 124M spec has 124439808 params");
    }

    return failures == 0 ? 0 : 1;
}
