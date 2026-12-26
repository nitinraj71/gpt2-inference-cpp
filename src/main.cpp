#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "weights.h"

int main(int argc, char** argv) {
    const std::string weights_path = argc > 1 ? argv[1] : "weights/gpt2.bin";

    try {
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
