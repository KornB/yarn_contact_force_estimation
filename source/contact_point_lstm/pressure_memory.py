"""Pressure-only causal context; no measured voltages enter the forward model."""
import math
import numpy as np

FEATURES = ['pressure_command_bar', 'pressure_ema_5s_bar', 'pressure_ema_30s_bar', 'pressure_ema_120s_bar']


class PressureMemory:
    def __init__(self):
        self.last_ns = None
        self.previous = 0.
        self.ema = np.zeros(3, dtype=np.float64)

    def step(self, ns, pressure):
        if not math.isfinite(pressure) or not 0 <= pressure <= 1.5:
            raise ValueError('Invalid pressure context')
        if self.last_ns is not None:
            dt = (ns - self.last_ns) / 1e9
            if dt <= 0:
                raise ValueError('Pressure grid must increase')
            self.ema = self.previous + (self.ema-self.previous)*np.exp(-dt/np.array([5., 30., 120.]))
        self.last_ns, self.previous = int(ns), float(pressure)
        return np.asarray([pressure, *self.ema], dtype=np.float32)
