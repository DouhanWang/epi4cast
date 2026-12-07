import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    d += 1e-12
    return 0.01*(u / d).mean()


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))
def PICP(pred_lower, pred_upper, true):
    """Prediction Interval Coverage Probability"""
    covered = (true >= pred_lower) & (true <= pred_upper)
    return np.mean(covered)

def PINAW(pred_lower, pred_upper, true):
    """Prediction Interval Normalized Average Width"""
    return np.mean(pred_upper - pred_lower) / (np.max(true) - np.min(true))
def WMAPE(pred, true):
    """Weighted MAPE: sum|err| / sum|true|"""
    num = np.sum(np.abs(true - pred))
    den = np.sum(np.abs(true))
    return num / den if den != 0 else np.nan

WIS_QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
WIS_COLUMNS = tuple(f"q{q:g}" for q in WIS_QUANTILES)


def forecast_quantiles(frame):
    """Read the common WIS grid from canonical or raw quantile columns."""
    columns = {str(column).strip(): column for column in frame.columns}
    selected = [next((columns[key] for key in (f"q{q:g}", f"{q:g}") if key in columns), None)
                for q in WIS_QUANTILES]
    missing = [name for name, column in zip(WIS_COLUMNS, selected) if column is None]
    if missing:
        raise ValueError(f"Missing WIS forecast quantiles: {', '.join(missing)}")
    return frame[selected].to_numpy(dtype=float)


def weighted_interval_score(quantiles, true):
    """Pointwise WIS on the common grid, equivalent to mean doubled pinball loss."""
    true = np.asarray(true, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if quantiles.shape != true.shape + (len(WIS_QUANTILES),):
        raise ValueError("WIS requires one row of nine quantiles per observation.")
    error = true[..., None] - quantiles
    levels = np.asarray(WIS_QUANTILES)
    return 2 * np.mean(np.maximum(levels * error, (levels - 1) * error), axis=-1)


def metric(pred, true, quantiles=None):
    """
    pred: [B, L, C] for deterministic, or [B, L, C*Q] for quantile outputs
    true: [B, L, C]
    quantiles: list of quantile levels, e.g. [0.1, 0.5, 0.9]
    """

    if quantiles is not None and pred.shape[-1] != true.shape[-1]:
        # --- THIS IS THE FIX ---
        # We have quantile predictions that are "flat"

        # 1. Get dimensions
        num_quantiles = len(quantiles)  # e.g., 3
        num_features = true.shape[-1]  # e.g., 7

        # 2. Reshape pred from (B, L, C*Q) to (B, L, C, Q)
        # e.g., (190, 4, 21) -> (190, 4, 7, 3)
        try:
            pred_reshaped = pred.reshape(pred.shape[0], pred.shape[1], num_features, num_quantiles)
        except ValueError as e:
            print(f"Error reshaping pred: {e}")
            print(f"Pred shape: {pred.shape}, True shape: {true.shape}, Num quantiles: {num_quantiles}")
            # Fallback to just comparing first channel if reshape fails
            pred_median = pred[..., 0]

            # 3. Find median index (e.g., index 1 for [0.1, 0.5, 0.9])
        try:
            median_idx = quantiles.index(0.5)
        except ValueError:
            median_idx = num_quantiles // 2  # Fallback

        # 4. Extract median prediction
        pred_median = pred_reshaped[..., median_idx]

        # 5. Extract bounds for PICP/PINAW (using your new logic)
        lower_bound = pred_reshaped[..., 0]  # Assumes 0.1 is first
        upper_bound = pred_reshaped[..., -1]  # Assumes 0.9 is last

    else:
        # Standard deterministic prediction
        pred_median = pred
        pred_reshaped = None  # No quantiles

    # --- Calculate standard metrics on the median ---
    mae = MAE(pred_median, true)
    mse = MSE(pred_median, true)
    rmse = RMSE(pred_median, true)
    mape = MAPE(pred_median, true)
    mspe = MSPE(pred_median, true)
    rse = RSE(pred_median, true)
    wmape = WMAPE(pred_median, true)
    results = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'MSPE': mspe,
        'RSE': rse,
        'WMAPE': wmape,
    }


    return results
