"""Minimum complete instruction fragments simultaneously live in a wave.

The tile schedule holds one strip of each operand for one contraction step.
Register assignment, vector lookahead and scratch reuse are compiler decisions
and cannot be inferred from a vectorized memory access alone.
"""
from __future__ import annotations

from typing import NamedTuple


class MatrixLaneWords(NamedTuple):
    accumulator: int
    fragment: int


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def matrix_lane_words(
    *,
    tile: tuple[int, int, int],
    instruction: tuple[int, int, int],
    wave_grid: tuple[int, int],
    wave_width: int,
    operand_bits: int,
    accumulator_bits: int,
) -> MatrixLaneWords:
    """Count whole distributed atoms on the busiest wave, rounding each strip separately."""
    m, n, _ = tile
    am, an, ak = instruction
    wm, wn = wave_grid
    if min(*tile, *instruction, *wave_grid, wave_width, operand_bits, accumulator_bits) <= 0:
        raise ValueError("matrix instruction, tile and wave dimensions must be positive")
    rm, rn = _ceil(m, am * wm), _ceil(n, an * wn)
    bits_per_wave_word = wave_width * 32
    acc = rm * rn * _ceil(am * an * accumulator_bits, bits_per_wave_word)
    left = rm * _ceil(am * ak * operand_bits, bits_per_wave_word)
    right = rn * _ceil(an * ak * operand_bits, bits_per_wave_word)
    return MatrixLaneWords(acc, left + right)
