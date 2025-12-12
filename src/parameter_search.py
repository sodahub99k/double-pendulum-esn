import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from double_pendulum import DoublePendulum
from echo_state_network import EchoStateNetwork
from metrics import rmse, mae, normalize_minmax


def run_parameter_search():
    """ESNのパラメータ探索を実施"""

    print("=" * 60)
    print("ESNパラメータ探索実験")
    print("=" * 60)

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # 二重振り子シミュレーション
    print("\n[1] シミュレーションデータの生成...")
    pendulum = DoublePendulum()
    time_steps = 10000
    initial_state = [1.5, 0.0, -1.5, 0.0]
    time, trajectory = pendulum.simulate(initial_state, time_steps, dt=0.01)

    observed_data = trajectory[:, [0, 2]]
    normalized_data, _, _ = normalize_minmax(observed_data, -1.0, 1.0)

    train_size = int(len(normalized_data) * 0.7)
    train_data = normalized_data[:train_size]
    test_data = normalized_data[train_size:]

    print(f"  シミュレーション完了: {time_steps}ステップ")

    # パラメータ探索
    print("\n[2] パラメータ探索中...")

    spectral_radii = [0.7, 0.8, 0.9, 0.95, 0.99]
    input_scales = [0.1, 0.3, 0.5, 0.7, 1.0]
    reservoir_dims = [100, 200, 300, 400]

    results = []

    for sr in spectral_radii:
        for input_scale in input_scales:
            # リザバー次元は固定（300）でスペクトル半径と入力スケールを探索
            esn = EchoStateNetwork(
                input_dim=2,
                reservoir_dim=300,
                output_dim=2,
                spectral_radius=sr,
                input_scale=input_scale,
                sparsity=0.95,
                random_seed=42,
            )

            # 学習
            train_inputs = train_data[:-1]
            train_targets = train_data[1:]
            esn.train(train_inputs, train_targets, regularization=1e-6)

            # テスト
            test_inputs = test_data[:-1]
            test_targets = test_data[1:]
            test_predictions = esn.predict(test_inputs, steps_ahead=1)

            test_rmse = rmse(test_targets, test_predictions)

            results.append(
                {"spectral_radius": sr, "input_scale": input_scale, "rmse": test_rmse}
            )

            print(f"  sr={sr:.2f}, input_scale={input_scale:.1f}: RMSE={test_rmse:.6f}")

    # 結果を行列形式に変換
    sr_unique = sorted(set(r["spectral_radius"] for r in results))
    is_unique = sorted(set(r["input_scale"] for r in results))

    rmse_matrix = np.zeros((len(sr_unique), len(is_unique)))

    for i, sr in enumerate(sr_unique):
        for j, is_val in enumerate(is_unique):
            matching = [
                r
                for r in results
                if r["spectral_radius"] == sr and r["input_scale"] == is_val
            ]
            if matching:
                rmse_matrix[i, j] = matching[0]["rmse"]

    # ヒートマップ
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(rmse_matrix, cmap="viridis", aspect="auto", origin="lower")

    ax.set_xticks(range(len(is_unique)))
    ax.set_yticks(range(len(sr_unique)))
    ax.set_xticklabels([f"{is_val:.1f}" for is_val in is_unique])
    ax.set_yticklabels([f"{sr:.2f}" for sr in sr_unique])

    ax.set_xlabel("入力スケール")
    ax.set_ylabel("スペクトル半径")
    ax.set_title("ESNパラメータ探索: RMSE分布")

    plt.colorbar(im, ax=ax, label="RMSE")
    plt.tight_layout()
    plt.savefig(
        output_dir / "parameter_search_heatmap.png", dpi=150, bbox_inches="tight"
    )
    print("\n  結果を保存: results/parameter_search_heatmap.png")

    # 最良パラメータ
    best_result = min(results, key=lambda x: x["rmse"])
    print("\n最良パラメータ:")
    print(f"  スペクトル半径: {best_result['spectral_radius']:.2f}")
    print(f"  入力スケール: {best_result['input_scale']:.1f}")
    print(f"  RMSE: {best_result['rmse']:.6f}")


if __name__ == "__main__":
    run_parameter_search()
