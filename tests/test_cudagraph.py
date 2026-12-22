"""CUDA graph wrapper: transparent on CPU, same results as the plain call on a GPU."""

import pytest
import torch

from voicechange.rvc.cudagraph import Graphed


def double(x, offset=0.0):
    return x * 2 + offset


def test_on_cpu_it_is_just_the_function():
    g = Graphed(double, "double")
    g.arm()
    x = torch.arange(4.0)
    assert torch.equal(g(x, offset=1.0), x * 2 + 1)
    assert not g.active and g.error is None


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.mark.gpu
@needs_cuda
def test_replays_with_new_inputs():
    net = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 3, padding=1), torch.nn.ReLU()).cuda().eval()
    g = Graphed(net, "net")
    x = torch.randn(1, 4, 50, device="cuda")
    with torch.inference_mode():
        net(x)
        g.arm()
        g(x)
        assert g.active and g.error is None
        for _ in range(3):
            x = torch.randn(1, 4, 50, device="cuda")
            torch.testing.assert_close(g(x), net(x), atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@needs_cuda
def test_other_shapes_and_static_arguments_run_normally():
    g = Graphed(double, "double")
    x = torch.ones(8, device="cuda")
    g.arm()
    g(x, offset=1.0)
    assert g.active
    assert torch.equal(g(torch.ones(5, device="cuda"), offset=1.0), torch.full((5,), 3.0).cuda())
    assert torch.equal(g(x, offset=2.0), torch.full((8,), 4.0).cuda())
    assert torch.equal(g(x.cpu(), offset=1.0), torch.full((8,), 3.0))


@pytest.mark.gpu
@needs_cuda
def test_output_is_not_overwritten_by_the_next_replay():
    g = Graphed(double, "double")
    g.arm()
    first = g(torch.ones(8, device="cuda"))
    second = g(torch.full((8,), 5.0, device="cuda"))
    assert first[0].item() == 2.0 and second[0].item() == 10.0


@pytest.mark.gpu
@needs_cuda
def test_a_function_that_cannot_be_recorded_falls_back():
    def syncs(x):
        return x * x.max().item()  # .item() waits for the GPU: not allowed while recording

    g = Graphed(syncs, "syncs")
    g.arm()
    x = torch.full((4,), 3.0, device="cuda")
    assert torch.equal(g(x), x * 3)
    assert not g.active and g.error
    assert torch.equal(g(x), x * 3)  # and it keeps working afterwards


def test_nothing_else_uses_the_gpu_while_a_graph_is_recorded(monkeypatch):
    # PyTorch: with the default capture mode, actions in other threads are errors.
    import contextlib
    import threading

    from voicechange.rvc.cudagraph import GPU_LOCK

    free = []

    def try_lock():
        got = GPU_LOCK.acquire(blocking=False)
        free.append(got)
        if got:
            GPU_LOCK.release()

    def network(x):
        other = threading.Thread(target=try_lock)
        other.start()
        other.join()
        return x

    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: contextlib.nullcontext())
    g = Graphed(network)
    g._record((torch.zeros(3),), {})
    assert g.active and free == [False]
    try_lock()
    assert free == [False, True]  # and it is released afterwards
