"""Smoke test for the LaneATT environment (no dataset required).

Loads a pretrained model + runs a forward pass with NMS on the GPU using a dummy
image. Exercises torch CUDA on the RTX 5060 and the freshly-built NMS extension
(PTX JIT to Blackwell sm_120). Run from the repo root with the venv python:

    .venv\\Scripts\\python.exe verify_env.py
"""
import torch

from lib.config import Config


def main():
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
          "| device", torch.cuda.get_device_name(0))

    # NMS extension import (compiled CUDA op)
    from nms import nms  # noqa: F401
    print("nms extension import: OK")

    cfg_path = "cfgs/laneatt_tusimple_resnet34.yml"
    ckpt_path = "experiments/laneatt_r34_tusimple/models/model_0100.pt"

    cfg = Config(cfg_path)
    model = cfg.get_model().cuda().eval()
    state = torch.load(ckpt_path, weights_only=False)["model"]
    model.load_state_dict(state)
    print("pretrained checkpoint loaded: OK")

    h, w = cfg["model"]["parameters"]["img_h"], cfg["model"]["parameters"]["img_w"]
    x = torch.randn(1, 3, h, w, device="cuda")
    test_params = cfg.get_test_parameters()
    with torch.no_grad():
        output = model(x, **test_params)
    # output is a list (per-image) of decoded proposals after NMS
    n = len(output[0]) if output and output[0] is not None else 0
    print(f"forward + NMS on GPU ({h}x{w}): OK -> {n} proposals after NMS")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
