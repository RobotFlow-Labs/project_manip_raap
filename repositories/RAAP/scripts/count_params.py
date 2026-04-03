#!/usr/bin/env python3
import argparse
from pathlib import Path
import torch


def count_state_dict_params(state_dict: dict) -> int:
    total = 0
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            total += v.numel()
    return total


def human_readable(n: int) -> str:
    units = ["", "K", "M", "B"]
    val = float(n)
    i = 0
    while val >= 1000.0 and i < len(units) - 1:
        val /= 1000.0
        i += 1
    return f"{val:.3f}{units[i]}" if i > 0 else str(n)


def main():
    parser = argparse.ArgumentParser(description="Count parameters in a RAAP checkpoint (.pt)")
    parser.add_argument("checkpoint", type=str, nargs="?",
                        default="checkpoints/open_the_microwave_K3_50.pt",
                        help="Path to checkpoint .pt file")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    # Common keys we may have saved
    model_sd = ckpt.get('model_state_dict', None)
    vision_sd = ckpt.get('vision_state_dict', None)

    if model_sd is None and vision_sd is None:
        # Fallback: direct state_dict
        if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            total = count_state_dict_params(ckpt)
            print(f"Total params: {total} ({human_readable(total)})")
            return
        raise KeyError("No 'model_state_dict' or 'vision_state_dict' found in checkpoint.")

    total_model = count_state_dict_params(model_sd) if model_sd is not None else 0
    total_vision = count_state_dict_params(vision_sd) if vision_sd is not None else 0
    total_all = total_model + total_vision

    print(f"Checkpoint: {ckpt_path}")
    if model_sd is not None:
        print(f"  model_state_dict: {total_model} ({human_readable(total_model)}) params")
    else:
        print("  model_state_dict: <missing>")
    if vision_sd is not None:
        print(f"  vision_state_dict: {total_vision} ({human_readable(total_vision)}) params")
    else:
        print("  vision_state_dict: <missing>")
    print(f"  TOTAL: {total_all} ({human_readable(total_all)}) params")


if __name__ == "__main__":
    main()


