import unittest

import numpy as np
import torch
from torch import nn

from mrfi import EasyConfig, MRFI
from mrfi.error_mode import FloatFixedBitFlip, FloatRandomBitFlip


def _raw_tensor(patterns, device):
    signed = [pattern if pattern < 0x8000 else pattern - 0x10000 for pattern in patterns]
    return torch.tensor(signed, dtype=torch.int16, device=device)


def _raw_bits(values):
    return values.detach().contiguous().reshape(-1).view(torch.int16).reshape(values.shape)


def _config(injection_type, module_type):
    return EasyConfig({'faultinject': [{
        'type': injection_type,
        'enabled': True,
        'module_type': [module_type],
        'selector': {'method': 'FixPosition', 'position': 0},
        'error_mode': {'method': 'FloatFixedBitFlip', 'bit': 15},
    }]})


class WeightedIdentity(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, dtype=torch.bfloat16, device=device))

    def forward(self, values):
        return values * self.weight


class BFloat16Tests:
    def test_all_16_bits_and_restoration(self):
        # Signed zero, subnormal, normal, infinity, and NaNs with distinct payloads.
        raw = _raw_tensor(
            [0x0000, 0x8000, 0x0001, 0x3f81, 0x7f80, 0xff80, 0x7f81, 0xffc5],
            self.device,
        )
        original = raw.clone()
        values = raw.view(torch.bfloat16)
        for bit in range(16):
            with self.subTest(bit=bit):
                flipped = FloatFixedBitFlip(values, bit)
                expected = original ^ _raw_tensor([1 << bit], self.device)
                self.assertTrue(torch.equal(_raw_bits(flipped), expected))
                self.assertTrue(torch.equal(_raw_bits(FloatFixedBitFlip(flipped, bit)), original))
                self.assertTrue(torch.equal(raw, original))
                self.assertEqual(flipped.shape, values.shape)
                self.assertEqual(flipped.dtype, values.dtype)
                self.assertEqual(flipped.device, values.device)

    def test_per_element_bit_indices(self):
        raw = _raw_tensor([0x3f80, 0xbf80, 0x4000, 0x3f00], self.device).reshape(2, 2)
        expected = raw ^ _raw_tensor([1, 128, 16384, 32768], self.device).reshape(2, 2)
        for bits in ([0, 7, 14, 15], np.array([[0, 7], [14, 15]]),
                     torch.tensor([0, 7, 14, 15], dtype=torch.int32, device=self.device)):
            self.assertTrue(torch.equal(_raw_bits(FloatFixedBitFlip(raw.view(torch.bfloat16), bits)), expected))

    def test_suppression_checks_post_flip_representation(self):
        raw = _raw_tensor([0x3f80, 0x3f81, 0x7f80, 0xffc3, 0x7f80], self.device)
        values = raw.view(torch.bfloat16)
        bits = [14, 14, 6, 15, 14]
        expected = _raw_tensor([0x7f80, 0x7f81, 0x7fc0, 0x7fc3, 0x3f80], self.device)
        self.assertTrue(torch.equal(_raw_bits(FloatFixedBitFlip(values, bits)), expected))
        suppressed = FloatFixedBitFlip(values, bits, suppress_invalid=True)
        self.assertTrue(torch.equal(_raw_bits(suppressed), _raw_tensor([0, 0, 0, 0, 0x3f80], self.device)))

    def test_random_flips_one_bit_per_element_reproducibly(self):
        raw = _raw_tensor([0x3f80, 0x7f80, 0x7f81, 0x8000] * 64, self.device)
        original = raw.clone()
        values = raw.view(torch.bfloat16)
        torch.manual_seed(412)
        flipped = FloatRandomBitFlip(values, floattype='bfloat16')
        torch.manual_seed(412)
        repeated = FloatRandomBitFlip(values, floattype=torch.bfloat16)
        torch.manual_seed(412)
        inferred = FloatRandomBitFlip(values)
        self.assertTrue(torch.equal(raw, original))
        self.assertTrue(torch.equal(_raw_bits(flipped), _raw_bits(repeated)))
        self.assertTrue(torch.equal(_raw_bits(flipped), _raw_bits(inferred)))
        changed = (_raw_bits(flipped) ^ original).to(torch.int32) & 0xffff
        self.assertTrue(torch.all(changed.ne(0) & ((changed & (changed - 1)) == 0)).item())
        torch.manual_seed(412)
        suppressed = FloatRandomBitFlip(values, suppress_invalid=True)
        expected = _raw_bits(flipped).masked_fill(~torch.isfinite(flipped), 0)
        self.assertTrue(torch.equal(_raw_bits(suppressed), expected))

    def test_non_contiguous_empty_and_scalar(self):
        raw = _raw_tensor([0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0], self.device)
        values = raw.view(torch.bfloat16).reshape(2, 3).t()
        self.assertFalse(values.is_contiguous())
        original = _raw_bits(values).clone()
        flipped = FloatFixedBitFlip(values, 0)
        self.assertTrue(torch.equal(_raw_bits(flipped), original ^ 1))
        self.assertTrue(torch.equal(_raw_bits(values), original))
        empty = torch.empty((2, 0, 3), dtype=torch.bfloat16, device=self.device)
        for result in (FloatFixedBitFlip(empty, 15), FloatFixedBitFlip(empty, []),
                       FloatRandomBitFlip(empty)):
            self.assertEqual(result.shape, empty.shape)
            self.assertEqual(result.device, empty.device)
            self.assertEqual(result.dtype, empty.dtype)
        scalar = values[0, 0]
        scalar_flip = FloatFixedBitFlip(scalar, torch.tensor(15, device=self.device))
        self.assertEqual(scalar_flip.shape, torch.Size([]))
        self.assertEqual(scalar_flip.item(), -1)
        self.assertEqual(FloatRandomBitFlip(scalar).shape, scalar.shape)

    def test_invalid_bit_arguments(self):
        values = torch.ones(2, dtype=torch.bfloat16, device=self.device)
        for bits in (1.0, '1', True, np.bool_(False), [1, False], [1, 1.5],
                     torch.tensor([0., 1.], device=self.device),
                     torch.tensor(True, device=self.device)):
            with self.subTest(bits=bits), self.assertRaises(TypeError):
                FloatFixedBitFlip(values, bits)
        for bits in (-1, 16, 2**64, [0], [0, -1], [0, 16], [0, 0, 0],
                     torch.tensor([0, 19], device=self.device)):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                FloatFixedBitFlip(values, bits)
        with self.assertRaises(TypeError):
            FloatRandomBitFlip(values, floattype='bf16')

    def test_requires_grad_input(self):
        values = torch.ones(3, dtype=torch.bfloat16, device=self.device, requires_grad=True)
        original = _raw_bits(values).clone()
        self.assertTrue(torch.equal(_raw_bits(FloatFixedBitFlip(values, 15)),
                                    original ^ -32768))
        self.assertEqual(FloatRandomBitFlip(values).dtype, values.dtype)
        self.assertTrue(values.requires_grad)
        self.assertTrue(torch.equal(_raw_bits(values), original))

    def test_explicit_floattype_cast_and_output_dtype(self):
        values = torch.tensor([1.001], dtype=torch.float32, device=self.device)
        for floattype in ('bfloat16', torch.bfloat16):
            flipped = FloatFixedBitFlip(values, 15, floattype)
            self.assertEqual(flipped.dtype, torch.float32)
            self.assertEqual(flipped.item(), -1.0)
        original = values.to(dtype=torch.bfloat16)
        flipped = FloatFixedBitFlip(original, 31, 'float32')
        self.assertEqual(flipped.dtype, torch.bfloat16)
        self.assertEqual(flipped.item(), -1.0)
        self.assertEqual(FloatRandomBitFlip(original, 'float64').dtype, torch.bfloat16)

    def test_legacy_precisions_and_input_ownership(self):
        for dtype, sign in ((torch.float16, 15), (torch.float32, 31), (torch.float64, 63)):
            with self.subTest(dtype=dtype):
                values = torch.ones((2, 3), dtype=dtype, device=self.device, requires_grad=True).t()
                original = values.detach().clone()
                flipped = FloatFixedBitFlip(values, sign)
                self.assertTrue(torch.equal(flipped, -original))
                self.assertTrue(torch.equal(FloatFixedBitFlip(values, [sign] * 6), -original))
                self.assertTrue(torch.equal(FloatFixedBitFlip(values[0, 0], sign), -original[0, 0]))
                self.assertEqual(FloatRandomBitFlip(values).dtype, dtype)
                self.assertTrue(torch.equal(values, original))

    def test_mrfi_native_activation_and_golden_run(self):
        model = nn.Sequential(nn.Identity()).to(self.device)
        injected = MRFI(model, _config('activation', 'Identity'))
        values = torch.ones(2, dtype=torch.bfloat16, device=self.device)
        expected = torch.tensor([-1.0, 1.0], dtype=torch.bfloat16, device=self.device)
        self.assertTrue(torch.equal(injected(values.clone()), expected))
        with injected.golden_run():
            self.assertTrue(torch.equal(injected(values.clone()), values))
        self.assertTrue(torch.equal(injected(values.clone()), expected))

    def test_mrfi_native_weight_and_golden_restoration(self):
        layer = WeightedIdentity(self.device)
        injected = MRFI(nn.Sequential(layer), _config('weight', 'WeightedIdentity'))
        values = torch.ones(2, dtype=torch.bfloat16, device=self.device)
        self.assertTrue(torch.equal(injected(values), -values))
        self.assertEqual(layer.weight.item(), -1)
        with injected.golden_run():
            self.assertTrue(torch.equal(injected(values), values))
            self.assertEqual(layer.weight.item(), 1)
        self.assertTrue(torch.equal(injected(values), -values))


class TestBFloat16CPU(BFloat16Tests, unittest.TestCase):
    device = torch.device('cpu')


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class TestBFloat16CUDA(BFloat16Tests, unittest.TestCase):
    device = torch.device('cuda')


if __name__ == '__main__':
    unittest.main()
