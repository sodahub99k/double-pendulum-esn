import numpy as np
from scipy.integrate import odeint


class DoublePendulum:
    """二重振り子のシミュレータ"""

    def __init__(self, m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81):
        """
        二重振り子のパラメータを設定

        Args:
            m1, m2: 各振り子の質量
            l1, l2: 各振り子の長さ
            g: 重力加速度
        """
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g

    def _derivatives(self, state, t):
        """
        二重振り子の運動方程式の右辺を計算
        state = [θ1, ω1, θ2, ω2]
        """
        theta1, omega1, theta2, omega2 = state

        sin1 = np.sin(theta1)
        sin2 = np.sin(theta2)
        cos12 = np.cos(theta1 - theta2)
        sin12 = np.sin(theta1 - theta2)

        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g

        # 分母の共通項
        denom = (m1 + m2) * l1 - m2 * l1 * cos12 * cos12

        # 角加速度の計算
        alpha1 = (
            (m1 + m2) * g * sin1
            - m2 * g * sin2 * cos12
            - m2 * l2 * omega2 * omega2 * sin12
            - m2 * l1 * omega1 * omega1 * sin12 * cos12
        ) / denom

        denom2 = (m1 + m2) * l2 - m2 * l2 * cos12 * cos12

        alpha2 = (
            (m1 + m2) * (l1 * omega1 * omega1 * sin12 - g * sin2 + g * sin1 * cos12)
            + m2 * l2 * omega2 * omega2 * sin12 * cos12
        ) / denom2

        return [omega1, alpha1, omega2, alpha2]

    def simulate(self, initial_state, time_steps, dt=0.01):
        """
        二重振り子をシミュレーション

        Args:
            initial_state: [θ1, ω1, θ2, ω2]の初期値
            time_steps: シミュレーションのステップ数
            dt: 時間ステップサイズ

        Returns:
            (time, trajectory): 時刻と軌跡のNumPy配列
        """
        t = np.arange(time_steps) * dt
        trajectory = odeint(self._derivatives, initial_state, t)

        return t, trajectory
