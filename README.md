# 二重振り子 + Echo State Network 実験プロジェクト

## 概要

カオス的力学系である二重振り子のシミュレーション、およびEcho State Network (ESN) によるリザバーコンピューティングを用いた時系列予測の実装と評価を行うプロジェクト。

## 構造

```
src/
  ├── __init__.py                 # パッケージ初期化
  ├── double_pendulum.py          # 二重振り子シミュレータ
  ├── echo_state_network.py       # ESN実装
  ├── metrics.py                  # 評価指標・前処理関数
  ├── experiment.py               # メイン実験スクリプト
  └── parameter_search.py         # パラメータ探索スクリプト
```

## セットアップ

```bash
# 依存パッケージのインストール
uv sync

# または
pip install numpy scipy matplotlib
```

## 使用方法

### 1. メイン実験の実行

二重振り子のシミュレーション、ESNの学習・テスト、結果の可視化を実行：

```bash
cd project1
uv run src/experiment.py
```

実行内容：
- 二重振り子のシミュレーション（10000ステップ）
- シミュレーション結果の前処理・正規化
- ESNの学習（学習データ70%）
- 1-step先予測の評価
- 複数ステップ先予測の評価
- グラフ出力（results/esn_results.png）

### 2. パラメータ探索

スペクトル半径と入力スケールのパラメータ探索を実行：

```bash
cd project1
uv run src/parameter_search.py
```

実行内容：
- 複数のスペクトル半径（0.7, 0.8, 0.9, 0.95, 0.99）
- 複数の入力スケール（0.1, 0.3, 0.5, 0.7, 1.0）
- 各組み合わせでのRMSE計算
- ヒートマップ出力（results/parameter_search_heatmap.png）

## 主要クラス・関数

### DoublePendulum（src/double_pendulum.py）

二重振り子のシミュレータ。ルンゲ-クッタ法で数値積分。

```python
pendulum = DoublePendulum(m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81)
time, trajectory = pendulum.simulate(initial_state, time_steps, dt=0.01)
```

**状態ベクトル**: [θ1, ω1, θ2, ω2]
- θ1, θ2: 第1・第2振り子の角度
- ω1, ω2: 第1・第2振り子の角速度

### EchoStateNetwork（src/echo_state_network.py）

リザバーコンピューティングの実装。

```python
esn = EchoStateNetwork(
    input_dim=2,
    reservoir_dim=300,
    output_dim=2,
    spectral_radius=0.95,
    input_scale=0.5
)
esn.train(training_inputs, training_targets)
predictions = esn.predict(test_inputs, steps_ahead=1)
forecast = esn.forecast(initial_sequence, forecast_steps=20)
```

**主なメソッド**:
- `train()`: リッジ回帰で出力重みを学習
- `predict()`: 入力系列に対して予測
- `forecast()`: 初期系列から先読み予測

### 評価指標（src/metrics.py）

- `rmse()`: 平均二乗誤差の平方根
- `mae()`: 平均絶対誤差
- `normalize_minmax()`: Min-Max正規化
- `denormalize_minmax()`: 逆正規化

## パラメータ説明

### 二重振り子シミュレーション

| パラメータ | 値                    | 説明                           |
| ---------- | --------------------- | ------------------------------ |
| m1, m2     | 1.0                   | 各振り子の質量                 |
| l1, l2     | 1.0                   | 各振り子の長さ                 |
| g          | 9.81                  | 重力加速度                     |
| time_steps | 10000                 | シミュレーション時間ステップ数 |
| dt         | 0.01                  | 時間刻み（秒）                 |
| 初期条件   | [1.5, 0.0, -1.5, 0.0] | カオス領域の初期条件           |

### ESNパラメータ

| パラメータ      | デフォルト値 | 説明                             |
| --------------- | ------------ | -------------------------------- |
| reservoir_dim   | 300          | リザバーニューロン数             |
| spectral_radius | 0.95         | リザバー重み行列のスペクトル半径 |
| input_scale     | 0.5          | 入力重み行列のスケール           |
| sparsity        | 0.95         | リザバー重み行列の疎性（0-1）    |
| regularization  | 1e-6         | リッジ回帰の正則化係数           |

## 実験結果の解釈

### 1-step先予測

1ステップ先を予測したときの精度。RMSEとMAEで評価。

### 複数ステップ先予測

複数ステップ先を予測したときの精度推移。予測ステップ数が増えるほど、一般的に精度は低下する。

### パラメータ探索

- **スペクトル半径**: 大きいほどカオス的（0.9～0.99が効果的）
- **入力スケール**: 適切な値を探索することで予測精度が改善

## 出力ファイル

実行後、`results/`ディレクトリに以下が生成されます：

- `esn_results.png`: 6つのサブプロット
  - シミュレーション結果
  - 1-step予測結果
  - 予測誤差推移
  - 複数ステップ先予測性能曲線
  - 実測アトラクタ軌道
  - 予測アトラクタ軌道

- `parameter_search_heatmap.png`: パラメータ探索結果のヒートマップ

## 参考文献

[1] T. Shinbrot, C. Grebogi, J. Wisdom, and J. A. Yorke, "Chaos in a double pendulum," American Journal of Physics, vol. 60, no. 6, pp. 491–499, June 1992.

[2] 田中剛平, 中根了昌, 廣瀬明, "リザバーコンピューティング -時系列パターン認識のための高速機械学習の理論とハードウェア-", 森北出版, 2012.
