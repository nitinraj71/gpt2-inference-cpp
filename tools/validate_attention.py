#!/usr/bin/env python3
"""Compare C++ layer 0 multi-head attention against Hugging Face (eager attention)."""

import subprocess
import sys

import numpy as np
import torch
from transformers import GPT2Model


TOKEN_IDS = [15496, 995, 318, 257, 3516]


def main() -> int:
    print(f"Token IDs: {TOKEN_IDS}")

    model = GPT2Model.from_pretrained("gpt2", attn_implementation="eager")
    model.eval()

    input_ids = torch.tensor([TOKEN_IDS], dtype=torch.long)
    captured = {}

    def hook(_module, _inputs, output):
        captured["attn_out"] = output[0].detach().squeeze(0).cpu().numpy()

    handle = model.h[0].attn.register_forward_hook(hook)
    with torch.no_grad():
        model(input_ids)
    handle.remove()

    hf_attn_out = captured["attn_out"]

    cmd = ["./build/gpt2", "--check-attn", "weights/gpt2.bin", *(str(t) for t in TOKEN_IDS)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

    cpp_vals = [float(x) for x in proc.stdout.strip().split()]
    cpp_attn_out = np.array(cpp_vals, dtype=np.float32).reshape(hf_attn_out.shape)

    max_abs_diff = float(np.max(np.abs(cpp_attn_out - hf_attn_out)))
    mean_abs_diff = float(np.mean(np.abs(cpp_attn_out - hf_attn_out)))
    print(f"Output shape: {cpp_attn_out.shape}")
    print(f"Max absolute difference:  {max_abs_diff:.8e}")
    print(f"Mean absolute difference: {mean_abs_diff:.8e}")

    if max_abs_diff >= 1e-4:
        print("FAIL: max_abs_diff >= 1e-4", file=sys.stderr)
        return 1
    print("PASS: C++ layer 0 attention matches Hugging Face eager attention")
    return 0


if __name__ == "__main__":
    sys.exit(main())
