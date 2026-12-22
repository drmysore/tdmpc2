"""Regression tests for boundary clamping in `common.math.two_hot`."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def tdmpc_math():
	root = Path(__file__).resolve().parents[1]
	path = root / "tdmpc2" / "common" / "math.py"
	spec = importlib.util.spec_from_file_location("tdmpc_math_under_test", path)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module


def make_cfg(num_bins, vmin=-10.0, vmax=10.0, bin_size=None):
	if bin_size is None:
		bin_size = (vmax - vmin) / (num_bins - 1)
	return SimpleNamespace(num_bins=num_bins, vmin=vmin, vmax=vmax, bin_size=bin_size)


@pytest.mark.parametrize(
	"dtype,num_bins,vmin,vmax",
	[
		(torch.float32, 124, -10.0, 10.0),
		(torch.float32, 206, -10.0, 10.0),
		(torch.float32, 30, -10.0, 5.0),
		(torch.float64, 62, -10.0, 10.0),
		(torch.float64, 78, -10.0, 10.0),
		(torch.float64, 123, -10.0, 10.0),
	],
)
def test_two_hot_upper_boundary_does_not_wrap_to_bin_zero(tdmpc_math, dtype, num_bins, vmin, vmax):
	cfg = make_cfg(num_bins, vmin=vmin, vmax=vmax)
	x = torch.tensor([[1e9], [float(torch.expm1(torch.tensor(vmax, dtype=torch.float64)))]], dtype=dtype)
	out = tdmpc_math.two_hot(x, cfg)

	expected = torch.zeros(2, num_bins, dtype=dtype)
	expected[:, -1] = 1.0
	torch.testing.assert_close(out, expected, rtol=0, atol=0)
	assert out[:, 0].eq(0).all()
	torch.testing.assert_close(out.sum(dim=-1), torch.ones(2, dtype=dtype), rtol=0, atol=0)


def test_two_hot_clamps_out_of_range_bin_position_without_index_error(tdmpc_math):
	# Slightly underestimated bin_size forces (vmax - vmin) / bin_size > num_bins.
	cfg = make_cfg(101, vmin=-10.0, vmax=10.0, bin_size=0.19)
	x = torch.tensor([[1e9], [-1e9]], dtype=torch.float32)
	out = tdmpc_math.two_hot(x, cfg)

	expected = torch.zeros(2, 101, dtype=torch.float32)
	expected[0, -1] = 1.0
	expected[1, 0] = 1.0
	torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_two_hot_supports_all_float_dtypes_and_preserves_interior(tdmpc_math, dtype):
	cfg = make_cfg(101, vmin=-10.0, vmax=10.0)
	# Raw values whose symlog transforms are exactly on grid atoms or midpoints.
	vals = torch.tensor([[-10.0], [0.0], [2.5], [10.0]], dtype=torch.float64)
	raw = torch.sign(vals) * (torch.exp(torch.abs(vals)) - 1)
	raw = raw.to(dtype=dtype)
	out = tdmpc_math.two_hot(raw, cfg)

	assert out.dtype == dtype
	assert out.shape == (4, 101)
	assert (out >= 0).all()
	atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
	torch.testing.assert_close(out.sum(dim=-1), torch.ones(4, dtype=dtype), rtol=0, atol=atol)
	assert out[0, 0].item() == pytest.approx(1.0, abs=atol)
	assert out[1, 50].item() == pytest.approx(1.0, abs=atol)
	assert out[3, -1].item() == pytest.approx(1.0, abs=atol)
	# Midpoint between bin 62 (2.4) and bin 63 (2.6).
	assert out[2, 62].item() == pytest.approx(0.5, abs=atol)
	assert out[2, 63].item() == pytest.approx(0.5, abs=atol)


def test_two_hot_sweep_has_zero_wraparound_and_exact_mass(tdmpc_math):
	for dtype in (torch.float32, torch.float64):
		for vmin, vmax in ((-10.0, 10.0), (-10.0, 5.0), (-7.0, 7.0), (-1.0, 1.0)):
			for num_bins in (2, 3, 30, 62, 78, 100, 101, 123, 124, 206):
				cfg = make_cfg(num_bins, vmin=vmin, vmax=vmax)
				x = torch.tensor([[-1e9], [1e9]], dtype=dtype)
				out = tdmpc_math.two_hot(x, cfg)
				assert out[0, 0].item() == 1.0
				assert out[0, 1:].eq(0).all()
				assert out[1, 0].item() == 0.0
				if num_bins > 2:
					assert out[1, :-2].eq(0).all()
				tol = 1e-5 if dtype == torch.float32 else 1e-13
				assert out[1, -1].item() == pytest.approx(1.0, abs=tol)
				assert (out >= 0).all()
				torch.testing.assert_close(
					out.sum(dim=-1), torch.ones(2, dtype=dtype), rtol=0, atol=0
				)


def test_two_hot_empty_batch_and_soft_ce_upper_boundary(tdmpc_math):
	cfg = make_cfg(124, vmin=-10.0, vmax=10.0)
	empty = tdmpc_math.two_hot(torch.empty(0, 1, dtype=torch.float32), cfg)
	assert empty.shape == (0, 124)

	logits = torch.zeros(1, 124, dtype=torch.float32)
	logits[0, -1] = 20.0
	loss = tdmpc_math.soft_ce(logits, torch.tensor([[1e9]], dtype=torch.float32), cfg)
	expected = -torch.nn.functional.log_softmax(logits, dim=-1)[:, -1:]
	torch.testing.assert_close(loss, expected, rtol=0, atol=0)
