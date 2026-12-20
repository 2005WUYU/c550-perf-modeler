"""Real CPU exports compared with the independent mathematical interpreter."""

from pathlib import Path

import numpy as np
import pytest

from gpu_perf_sim.adapters.torch_export import import_exported
from gpu_perf_sim.spec import evaluate_workload

torch = pytest.importorskip("torch")


class Expression(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


def _inputs():
    x = torch.linspace(-2, 2, steps=24, device="cpu").reshape(3, 2, 4)
    return x, x.abs() + 1


def _check(fn, *inputs):
    exported = torch.export.export(Expression(fn), inputs)
    specs = import_exported(exported)
    assert len(specs) == sum(n.op == "call_function" for n in exported.graph.nodes)
    arrays = {f"v{i}": t.numpy() for i, t in enumerate(inputs)}
    for i, spec in enumerate(specs):
        data = {t.name: arrays[t.name] for t in spec.tensors if t.role == "input"}
        outputs = evaluate_workload(spec, data)
        assert tuple(outputs) == (f"v{len(inputs) + i}",)
        arrays.update(outputs)
    np.testing.assert_allclose(
        arrays[specs[-1].tensors[-1].name], fn(*inputs).numpy(), rtol=2e-6, atol=1e-6
    )
    return specs


def test_distinct_reduction_boundaries_and_serial_composition():
    x = _inputs()[0].reshape(3, 8)
    first = _check(lambda z: -z.abs().sum(dim=1), x)
    second = _check(lambda z: (-z.abs()).sum(dim=1), x)
    assert first[1].tensors[-1].shape == (3,)
    assert second[1].tensors[-1].shape == (3, 8)
    assert first[-1].tensors[-1].shape == second[-1].tensors[-1].shape
    assert first[0].tensors[-1].name == first[1].tensors[0].name


def test_serial_prediction_accepts_exported_calls():
    pytest.importorskip("islpy")
    from gpu_perf_sim.composition import simulate_serial
    from gpu_perf_sim.op_sim.profile import HardwareProfile

    specs = _check(lambda x: -x.abs().sum(dim=1), torch.ones((8, 32), device="cpu"))
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    result = simulate_serial(specs, HardwareProfile.from_json(path.read_text()), evaluation_budget=4)
    assert len(result.results) == 3
    assert all(t > 0 for t in result.kernel_pure_us)
    assert result.peak_intermediate_bytes == (8 * 32 + 8) * 4


def test_fanout_and_repeated_operand_are_not_duplicate_allocations():
    def fn(x, y):
        z = torch.relu(x * y + x)
        return torch.maximum(z, z) - torch.minimum(z, y)

    specs = _check(fn, *_inputs())
    assert len(specs[3].tensors) == 2
    assert specs[3].tensors[0].name == specs[4].tensors[0].name


def test_lifted_parameters_and_renamed_inputs():
    class Model(torch.nn.Module):
        def forward(self, renamed):
            return renamed.sin() + renamed.cos()

    x, y = _inputs()
    expected = _check(lambda z: z.sin() + z.cos(), x)
    assert expected == import_exported(torch.export.export(Model(), (x,)))

    class Weighted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(y)

        def forward(self, data):
            return data * self.weight

    spec, = import_exported(torch.export.export(Weighted(), (x,)))
    out = evaluate_workload(spec, {"v0": y.numpy(), "v1": x.numpy()})
    np.testing.assert_allclose(out["v2"], (x * y).numpy())


def test_all_axes_keepdim_and_elementary_math():
    x, y = _inputs()
    _check(lambda a: a.sum(), x)
    _check(lambda a: a.sum(dim=(-1, 1), keepdim=True), x)
    _check(lambda a, b: (a / b).tanh().exp().log() + b.sqrt().reciprocal() - b.rsqrt(), x, y)


@pytest.mark.parametrize("fn", [
    lambda x: x.abs().sigmoid().neg(),
    lambda x: x.sum(dim=1, dtype=torch.float64),
    lambda x: torch.add(x, x, alpha=2),
    lambda x: (x.abs(), x.neg()),
    lambda x: x.add_(x),
    lambda x: x.transpose(0, 1),
    lambda x: x * 3,
])
def test_unsupported_graphs_never_return_partial_predictions(fn):
    program = torch.export.export(Expression(fn), (_inputs()[0],))
    with pytest.raises(ValueError):
        import_exported(program)


def test_unsupported_input_contracts():
    x, y = _inputs()
    for inputs in ((x, y[0]), (x, x), (x.double(), y.double()), (x.transpose(0, 1), y.transpose(0, 1))):
        program = torch.export.export(Expression(torch.add), inputs)
        with pytest.raises(ValueError):
            import_exported(program)
    dynamic = torch.export.export(
        Expression(torch.abs), (x,), dynamic_shapes=(({0: torch.export.Dim("batch", min=2, max=12)},),)
    )
    with pytest.raises(ValueError, match="Dynamic"):
        import_exported(dynamic)
