"""Exercise ATen composite layer_norm and native autograd dispatch."""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import CALLS, initialize_device
from ops.layer_norm.register import registered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    device = initialize_device(parser.parse_args().device)
    torch.manual_seed(42)
    cpu = torch.randn(2, 127, requires_grad=True)
    gpu = cpu.detach().to(device).requires_grad_()
    expected = torch.nn.functional.layer_norm(cpu, (127,))
    gradient = torch.randn_like(cpu)
    expected.backward(gradient)
    before = CALLS.copy()
    with registered(torch._C._dispatch_key_for_device(gpu.device.type)):
        actual = torch.nn.functional.layer_norm(gpu, (127,))
        actual.backward(gradient.to(device))
    assert CALLS["forward"] > before["forward"]
    assert CALLS["backward"] > before["backward"]
    torch.testing.assert_close(actual.cpu(), expected, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(gpu.grad.cpu(), cpu.grad, atol=3e-4, rtol=3e-4)
    print("ATEN_FORWARD_BACKWARD_PASS", dict(CALLS), flush=True)


if __name__ == "__main__":
    main()
