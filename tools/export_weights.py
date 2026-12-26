#!/usr/bin/env python3
"""Export Hugging Face GPT-2 (124M) weights to a custom little-endian binary format.

Format:
  - 4 bytes: magic "GP2W"
  - uint32:  version (1)
  - uint32:  tensor_count
  Per tensor:
    - uint32: name_len
    - bytes:  name (UTF-8, no null terminator)
    - uint32: ndim
    - uint32[ndim]: dims
    - float32[prod(dims)]: data (little-endian, C-contiguous)
"""

import argparse
import os
import struct
import sys

import numpy as np
import torch
from transformers import GPT2Model


MAGIC = b"GP2W"
VERSION = 1


def export_gpt2(output_path: str, model_name: str = "gpt2") -> None:
    print(f"Loading Hugging Face model '{model_name}'...")
    model = GPT2Model.from_pretrained(model_name)
    model.eval()

    tensors = list(model.named_parameters())
    tensor_count = len(tensors)
    total_params = sum(param.numel() for _, param in tensors)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with open(output_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, tensor_count))

        for name, param in tensors:
            name_bytes = name.encode("utf-8")
            arr = param.detach().cpu().to(torch.float32).contiguous().numpy()
            arr = np.ascontiguousarray(arr, dtype="<f4")

            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            f.write(arr.tobytes())

    file_size = os.path.getsize(output_path)
    print(
        f"Exported {tensor_count} tensors ({total_params} parameters) "
        f"to {output_path} ({file_size} bytes)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GPT-2 weights to GP2W binary format.")
    parser.add_argument(
        "--output",
        default="weights/gpt2.bin",
        help="Output binary path (default: weights/gpt2.bin)",
    )
    parser.add_argument(
        "--model",
        default="gpt2",
        help="Hugging Face model name (default: gpt2)",
    )
    args = parser.parse_args()
    export_gpt2(args.output, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
