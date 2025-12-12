import numpy as np
from typing import Tuple


class EchoStateNetwork:
    """Echo State Network (リザバーコンピューティング)の実装"""

    def __init__(
        self,
        input_dim: int,
        reservoir_dim: int = 100,
        output_dim: int | None = None,
        spectral_radius: float = 0.9,
        input_scale: float = 1.0,
        feedback_scale: float = 0.0,
        sparsity: float = 0.9,
        random_seed: int = 42,
    ):
        """
        ESNを初期化

        Args:
            input_dim: 入力の次元数
            reservoir_dim: リザバーニューロン数
            output_dim: 出力の次元数（省略時は入力と同じ）
            spectral_radius: リザバー行列のスペクトル半径
            input_scale: 入力重み行列のスケール
            feedback_scale: フィードバック重み行列のスケール
            sparsity: リザバー重み行列の疎性（0-1）
            random_seed: 乱数シード
        """
        self.input_dim = input_dim
        self.reservoir_dim = reservoir_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.spectral_radius = spectral_radius
        self.input_scale = input_scale
        self.feedback_scale = feedback_scale
        self.sparsity = sparsity

        np.random.seed(random_seed)

        # 入力重み行列（ランダム）
        self.W_in = np.random.uniform(-1, 1, (reservoir_dim, input_dim)) * input_scale

        # リザバー重み行列（スパース）
        self.W_res = np.random.randn(reservoir_dim, reservoir_dim)
        mask = np.random.rand(reservoir_dim, reservoir_dim) < (1 - sparsity)
        self.W_res[mask] = 0

        # スペクトル半径を正規化
        eigenvalues = np.linalg.eigvals(self.W_res)
        max_eigenvalue = np.max(np.abs(eigenvalues))
        if max_eigenvalue > 0:
            self.W_res *= spectral_radius / max_eigenvalue

        # フィードバック重み行列
        self.W_fb = (
            np.random.uniform(-1, 1, (reservoir_dim, self.output_dim)) * feedback_scale
        )

        # 出力重み行列（学習パラメータ）
        self.W_out = None

        # リザバー状態の履歴
        self.reservoir_states = []

    def _update_reservoir(
        self,
        state: np.ndarray,
        input_signal: np.ndarray,
        feedback: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        リザバー状態を更新

        Args:
            state: 現在のリザバー状態
            input_signal: 入力信号
            feedback: フィードバック信号

        Returns:
            更新されたリザバー状態
        """
        if feedback is None:
            feedback = np.zeros(self.output_dim)

        x = np.tanh(
            self.W_in @ input_signal + self.W_res @ state + self.W_fb @ feedback
        )
        return x

    def train(
        self,
        training_inputs: np.ndarray,
        training_targets: np.ndarray,
        regularization: float = 1e-6,
    ):
        """
        ESNを学習（リッジ回帰）

        Args:
            training_inputs: 学習用入力 (時間ステップ, 入力次元)
            training_targets: 学習用出力 (時間ステップ, 出力次元)
            regularization: リッジ回帰の正則化係数
        """
        n_samples = len(training_inputs)

        # ウォームアップ期間を除外
        warmup = max(100, n_samples // 10)

        # リザバー状態を初期化して計算
        state = np.zeros(self.reservoir_dim)
        states = []

        for i in range(n_samples):
            feedback = np.zeros(self.output_dim)
            if self.W_out is not None and i > 0:
                feedback = self.W_out @ states[-1]

            state = self._update_reservoir(state, training_inputs[i], feedback)
            states.append(state)

        states = np.array(states)

        # ウォームアップ後のデータで学習
        X = states[warmup:]
        Y = training_targets[warmup:]

        # リッジ回帰で出力重みを計算
        # W_out = (X^T X + λI)^{-1} X^T Y
        ridge_matrix = X.T @ X + regularization * np.eye(self.reservoir_dim)
        # 解く結果を転置して正しい形状 (output_dim, reservoir_dim) に
        self.W_out = np.linalg.solve(ridge_matrix, X.T @ Y).T

        self.reservoir_states = states

    def predict(self, input_sequence: np.ndarray, steps_ahead: int = 1) -> np.ndarray:
        """
        入力に対して予測を行う

        Args:
            input_sequence: 入力系列 (時間ステップ, 入力次元)
            steps_ahead: 先読みステップ数（デフォルト1）

        Returns:
            予測出力 (予測ステップ数, 出力次元)
        """
        if self.W_out is None:
            raise ValueError("ESNはまだ学習されていません")

        state = np.zeros(self.reservoir_dim)
        predictions = []

        for i in range(len(input_sequence)):
            feedback = np.zeros(self.output_dim)
            if i > 0:
                feedback = predictions[-1]

            state = self._update_reservoir(state, input_sequence[i], feedback)
            output = self.W_out @ state
            predictions.append(output)

        # 自律予測（steps_ahead > 1の場合）
        last_output = predictions[-1]
        for _ in range(steps_ahead - 1):
            state = self._update_reservoir(state, last_output, last_output)
            output = self.W_out @ state
            predictions.append(output)
            last_output = output

        return np.array(predictions)

    def forecast(self, initial_sequence: np.ndarray, forecast_steps: int) -> np.ndarray:
        """
        初期系列から指定ステップ数先まで予測

        Args:
            initial_sequence: 初期系列 (初期ステップ数, 入力次元)
            forecast_steps: 予測ステップ数

        Returns:
            予測値 (初期ステップ数 + 予測ステップ数, 出力次元)
        """
        if self.W_out is None:
            raise ValueError("ESNはまだ学習されていません")

        state = np.zeros(self.reservoir_dim)
        outputs = []

        # 初期系列を入力
        for i in range(len(initial_sequence)):
            feedback = np.zeros(self.output_dim)
            if i > 0:
                feedback = outputs[-1]

            state = self._update_reservoir(state, initial_sequence[i], feedback)
            output = self.W_out @ state
            outputs.append(output)

        # 自律予測
        for _ in range(forecast_steps):
            last_output = outputs[-1]
            state = self._update_reservoir(state, last_output, last_output)
            output = self.W_out @ state
            outputs.append(output)

        return np.array(outputs)
