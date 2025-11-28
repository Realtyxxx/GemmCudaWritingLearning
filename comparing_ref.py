import torch
import torch.nn as nn

from typing import List, Tuple, Any
import time
import numpy as np

from handwrite_kernel import ModelNew

TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(int(time.time()))


class Model(nn.Module):
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs the matrix multiplication.

        Args:
            A (torch.Tensor): Input matrix A of shape (N, N).
            B (torch.Tensor): Input matrix B of shape (N, N).

        Returns:
            torch.Tensor: Output matrix C of shape (N, N).
        """
        return torch.matmul(A, B)


class NewModel(nn.Module):
    def __init__(self):
        super(NewModel, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A, B)


N = 2048 * 2


def get_inputs():
    A = torch.rand(N, N)
    B = torch.rand(N, N)
    return [A, B]


def get_init_inputs():
    return []  # No special initialization inputs needed


def _run_once(model: nn.Module, inp: List[Any], dev: torch.device) -> Tuple[Any, float]:
    """Single forward pass with timing in milliseconds.

    Uses CUDA events on GPU, or wall-clock time on CPU.
    """
    model.to(dev).eval()
    inp = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in inp]

    if TORCH_DEVICE == "cpu":
        with torch.inference_mode():
            t0 = time.time()
            out = model(*inp)
            dt_ms = (time.time() - t0) * 1_000.0
        return out, dt_ms

    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize(dev)
    with torch.inference_mode():
        start.record()
        out = model(*inp)
        end.record()
        end.synchronize()
    return out, start.elapsed_time(end)


def _bench(model: nn.Module, inp: List[Any], dev: torch.device, warm: int, rep: int) -> List[float]:
    """Multiple forward passes; return a list of latencies in ms."""
    model.to(dev).eval()
    inp = [x.to(dev) if isinstance(x, torch.Tensor) else x for x in inp]

    # Warmup
    if TORCH_DEVICE == "cpu":
        with torch.inference_mode():
            for _ in range(max(0, warm)):
                model(*inp)
    else:
        with torch.inference_mode():
            for _ in range(max(0, warm)):
                model(*inp)
        torch.cuda.synchronize(dev)

    # Measure
    if TORCH_DEVICE == "cpu":
        res: List[float] = []
        with torch.inference_mode():
            for _ in range(max(1, rep)):
                t0 = time.time()
                model(*inp)
                res.append((time.time() - t0) * 1_000.0)
        return res

    times: List[float] = []
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    with torch.inference_mode():
        for _ in range(max(1, rep)):
            s.record()
            model(*inp)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))
    return times


if __name__ == "__main__":
    model = Model()
    ModelNew = ModelNew()

    inputs = get_inputs()
    ref_out, ref_time = _run_once(model, inputs, torch.device(TORCH_DEVICE))
    new_out, new_time = _run_once(ModelNew, inputs, torch.device(TORCH_DEVICE))

    print(f"Ref time: {ref_time:.2f} ms")
    print(f"New time: {new_time:.2f} ms")
    print(torch.cosine_similarity(ref_out.reshape(1, -1), new_out.reshape(1, -1), dim=1))

    ref_times = _bench(model, inputs, torch.device(TORCH_DEVICE), warm=10, rep=10)
    new_times = _bench(ModelNew, inputs, torch.device(TORCH_DEVICE), warm=10, rep=10)
    print(f"Ref times: {np.mean(ref_times):.2f} ms")
    print(f"New times: {np.mean(new_times):.2f} ms")
