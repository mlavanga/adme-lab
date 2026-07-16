import numpy as np


def half_width(cal_residuals, alpha=0.1):
    """Split-conformal interval half-width from calibration residuals."""
    r = np.abs(np.asarray(cal_residuals))
    n = len(r)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(r, level))


def coverage(y_true, y_pred, hw):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= hw))
