"""Bộ điều khiển PID (anti-windup, lọc đạo hàm, vùng chết deadband) và bộ lọc mượt EMA."""
from __future__ import annotations

from typing import Optional


class EMAFilter:
    def __init__(self, alpha: float = 0.4):
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self._val: Optional[float] = None

    def update(self, x: float) -> float:
        xf = float(x)
        if self._val is None:
            self._val = xf
        else:
            self._val = self.alpha * xf + (1.0 - self.alpha) * self._val
        return self._val

    @property
    def value(self) -> Optional[float]:
        return self._val

    def reset(self) -> None:
        self._val = None


class PIDController:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        out_min: float,
        out_max: float,
        deadband: float = 0.0,
        d_alpha: float = 0.35,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.out_min = float(out_min)
        self.out_max = float(out_max)
        self.deadband = max(0.0, float(deadband))
        self.d_alpha = max(0.05, min(1.0, float(d_alpha)))

        self._integral = 0.0
        self._prev_err: Optional[float] = None
        self._d_filt = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_err = None
        self._d_filt = 0.0

    def step(self, error: float, dt: float) -> float:
        err = float(error)
        dt = max(1e-3, float(dt))

        # Vùng chết chống rung quanh điểm cân bằng
        if abs(err) < self.deadband:
            err_eff = 0.0
        else:
            err_eff = err - (self.deadband if err > 0 else -self.deadband)

        p_term = self.kp * err_eff

        # Thành phần đạo hàm có lọc thông thấp chống nhiễu bbox
        if self._prev_err is None:
            raw_d = 0.0
        else:
            raw_d = (err_eff - self._prev_err) / dt
        self._d_filt = self.d_alpha * raw_d + (1.0 - self.d_alpha) * self._d_filt
        d_term = self.kd * self._d_filt
        self._prev_err = err_eff

        # Thành phần tích phân có chống bão hòa (anti-windup)
        if self.ki > 0.0:
            tentative_i = self._integral + err_eff * dt
            unsat = p_term + self.ki * tentative_i + d_term
            if self.out_min < unsat < self.out_max:
                self._integral = tentative_i
            i_term = self.ki * self._integral
        else:
            i_term = 0.0

        out = p_term + i_term + d_term
        return max(self.out_min, min(self.out_max, out))
