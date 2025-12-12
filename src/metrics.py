import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """平均二乗誤差の平方根（RMSE）を計算"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """平均絶対誤差（MAE）を計算"""
    return np.mean(np.abs(y_true - y_pred))


def normalize_minmax(
    data: np.ndarray, min_val: float = -1.0, max_val: float = 1.0
) -> tuple:
    """
    データをMin-Max正規化

    Returns:
        normalized_data, original_min, original_max
    """
    original_min = np.min(data, axis=0)
    original_max = np.max(data, axis=0)

    normalized = (data - original_min) / (original_max - original_min + 1e-10)
    normalized = normalized * (max_val - min_val) + min_val

    return normalized, original_min, original_max


def denormalize_minmax(
    data: np.ndarray,
    original_min: np.ndarray,
    original_max: np.ndarray,
    min_val: float = -1.0,
    max_val: float = 1.0,
) -> np.ndarray:
    """Min-Max正規化を逆変換"""
    denormalized = (data - min_val) / (max_val - min_val + 1e-10)
    denormalized = denormalized * (original_max - original_min) + original_min
    return denormalized
