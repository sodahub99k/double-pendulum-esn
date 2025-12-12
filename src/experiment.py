import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from double_pendulum import DoublePendulum
from echo_state_network import EchoStateNetwork
from metrics import rmse, mae, normalize_minmax, denormalize_minmax


def run_experiment():
    """ESN実験を実行"""

    print("=" * 60)
    print("二重振り子 + Echo State Network 実験開始")
    print("=" * 60)

    # 結果出力ディレクトリを作成
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # 1. 二重振り子のシミュレーション
    print("\n[1] 二重振り子のシミュレーション...")

    pendulum = DoublePendulum(m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81)

    # シミュレーション条件
    time_steps = 10000
    dt = 0.01

    # 初期条件：カオス領域
    initial_state = [1.5, 0.0, -1.5, 0.0]

    time, trajectory = pendulum.simulate(initial_state, time_steps, dt)

    print(f"  シミュレーション完了: {time_steps}ステップ")
    print(f"  時間: 0 ~ {time[-1]:.2f}秒")
    print(f"  軌跡形状: {trajectory.shape}")

    # 2. データの前処理
    print("\n[2] データの前処理...")

    # 観測対象：両振り子の角度（最初の2列）
    observed_data = trajectory[:, [0, 2]]  # θ1, θ2

    # 正規化
    normalized_data, data_min, data_max = normalize_minmax(observed_data, -1.0, 1.0)

    print(f"  観測データ形状: {observed_data.shape}")
    print(f"  データ範囲: [{observed_data.min():.4f}, {observed_data.max():.4f}]")

    # 3. 学習データとテストデータに分割
    print("\n[3] データセット分割...")

    train_ratio = 0.7
    train_size = int(len(normalized_data) * train_ratio)

    train_data = normalized_data[:train_size]
    test_data = normalized_data[train_size:]

    print(f"  学習データ: {len(train_data)}ステップ")
    print(f"  テストデータ: {len(test_data)}ステップ")

    # 4. ESNの学習
    print("\n[4] Echo State Network の学習...")

    # ESNパラメータ
    input_dim = 2  # θ1, θ2
    reservoir_dim = 300
    output_dim = 2
    spectral_radius = 0.95
    input_scale = 0.5

    esn = EchoStateNetwork(
        input_dim=input_dim,
        reservoir_dim=reservoir_dim,
        output_dim=output_dim,
        spectral_radius=spectral_radius,
        input_scale=input_scale,
        sparsity=0.95,
        random_seed=42,
    )

    # 学習用入力・出力（t -> t+1の予測）
    train_inputs = train_data[:-1]
    train_targets = train_data[1:]

    esn.train(train_inputs, train_targets, regularization=1e-6)

    print(f"  学習完了")
    print(f"  リザバー次元: {reservoir_dim}")
    print(f"  スペクトル半径: {spectral_radius}")
    print(f"  入力スケール: {input_scale}")

    # 5. テストデータでの予測評価
    print("\n[5] テストデータでの1-step先予測...")

    test_inputs = test_data[:-1]
    test_targets = test_data[1:]

    test_predictions = esn.predict(test_inputs, steps_ahead=1)

    # メトリクス計算
    test_rmse = rmse(test_targets, test_predictions)
    test_mae = mae(test_targets, test_predictions)

    print(f"  RMSE: {test_rmse:.6f}")
    print(f"  MAE: {test_mae:.6f}")

    # 6. 短期予測（複数ステップ先）
    print("\n[6] 短期予測の評価...")

    forecast_steps = 20
    initial_window = 100

    forecast_rmse_list = []
    forecast_mae_list = []

    for step in range(1, forecast_steps + 1):
        # テストデータの最初の部分から予測
        test_init = test_data[:initial_window]
        forecast = esn.forecast(test_init, step)

        # 実際の値との比較
        true_forecast = test_data[initial_window : initial_window + step]
        pred_forecast = forecast[-step:]

        if len(true_forecast) == len(pred_forecast):
            step_rmse = rmse(true_forecast, pred_forecast)
            step_mae = mae(true_forecast, pred_forecast)
            forecast_rmse_list.append(step_rmse)
            forecast_mae_list.append(step_mae)

            if step % 5 == 0 or step == 1:
                print(f"  {step:2d}-step: RMSE={step_rmse:.6f}, MAE={step_mae:.6f}")

    # 7. 結果の可視化
    print("\n[7] 結果の可視化...")

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    # (a) シミュレーション結果
    ax = axes[0, 0]
    ax.plot(time[:2000], observed_data[:2000, 0], label="θ1", alpha=0.7)
    ax.plot(time[:2000], observed_data[:2000, 1], label="θ2", alpha=0.7)
    ax.set_xlabel("時間 (秒)")
    ax.set_ylabel("角度 (rad)")
    ax.set_title("二重振り子シミュレーション")
    ax.legend()
    ax.grid(alpha=0.3)

    # (b) 1-step予測結果
    ax = axes[0, 1]
    steps_to_plot = 500
    ax.plot(test_targets[:steps_to_plot, 0], label="実際", alpha=0.7)
    ax.plot(test_predictions[:steps_to_plot, 0], label="予測", alpha=0.7)
    ax.set_xlabel("ステップ")
    ax.set_ylabel("θ1")
    ax.set_title("1-step先予測（θ1）")
    ax.legend()
    ax.grid(alpha=0.3)

    # (c) 予測誤差推移
    ax = axes[1, 0]
    prediction_errors = np.abs(test_targets - test_predictions)
    ax.plot(prediction_errors[:steps_to_plot, 0], label="θ1", alpha=0.7)
    ax.plot(prediction_errors[:steps_to_plot, 1], label="θ2", alpha=0.7)
    ax.set_xlabel("ステップ")
    ax.set_ylabel("絶対誤差")
    ax.set_title("1-step先予測誤差")
    ax.legend()
    ax.grid(alpha=0.3)

    # (d) 複数ステップ先予測誤差
    ax = axes[1, 1]
    steps_range = range(1, len(forecast_rmse_list) + 1)
    ax.plot(steps_range, forecast_rmse_list, "o-", label="RMSE", markersize=4)
    ax.set_xlabel("予測ステップ数")
    ax.set_ylabel("RMSE")
    ax.set_title("複数ステップ先予測性能")
    ax.grid(alpha=0.3)

    # (e) アトラクタ軌道（実際）
    ax = axes[2, 0]
    ax.plot(
        observed_data[5000:8000, 0],
        observed_data[5000:8000, 1],
        alpha=0.5,
        linewidth=0.5,
    )
    ax.set_xlabel("θ1 (rad)")
    ax.set_ylabel("θ2 (rad)")
    ax.set_title("実測アトラクタ軌道")
    ax.grid(alpha=0.3)

    # (f) アトラクタ軌道（予測）
    ax = axes[2, 1]
    test_init = test_data[:200]
    long_forecast = esn.forecast(test_init, 800)
    ax.plot(
        long_forecast[200:1000, 0], long_forecast[200:1000, 1], alpha=0.5, linewidth=0.5
    )
    ax.set_xlabel("θ1 (rad)")
    ax.set_ylabel("θ2 (rad)")
    ax.set_title("予測アトラクタ軌道")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "esn_results.png", dpi=150, bbox_inches="tight")
    print("  グラフを保存: results/esn_results.png")

    # 8. 結果のサマリー
    print("\n" + "=" * 60)
    print("実験結果サマリー")
    print("=" * 60)
    print(f"シミュレーション:")
    print(f"  時間ステップ: {time_steps}")
    print(f"  初期条件: {initial_state}")
    print(f"\nESNパラメータ:")
    print(f"  リザバー次元: {reservoir_dim}")
    print(f"  スペクトル半径: {spectral_radius}")
    print(f"  入力スケール: {input_scale}")
    print(f"\n1-step先予測性能:")
    print(f"  RMSE: {test_rmse:.6f}")
    print(f"  MAE: {test_mae:.6f}")
    print(f"\n複数ステップ先予測:")
    print(f"  最大予測ステップ数: {len(forecast_rmse_list)}")
    print(f"  {forecast_steps}-step RMSE: {forecast_rmse_list[-1]:.6f}")
    print("\n実験完了")


if __name__ == "__main__":
    run_experiment()
