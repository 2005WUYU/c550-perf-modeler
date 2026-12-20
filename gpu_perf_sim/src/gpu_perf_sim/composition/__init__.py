"""Offline serial composition. Event scheduling is an optional dependency."""

from .serial import SerialPrediction, simulate_serial
from .stream import StreamCosts, schedule_stream
from .timing import compose_serial_timing

__all__ = ["SerialPrediction", "simulate_serial", "StreamCosts", "schedule_stream", "compose_serial_timing"]
