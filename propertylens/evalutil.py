import numpy as np


def metrics(y_true, y_pred):
    """Dollar MAE, median absolute percentage error, and share within 10%."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ae = np.abs(y_pred - y_true)
    ape = ae / y_true
    return {"MAE": float(ae.mean()), "MdAPE": float(np.median(ape) * 100),
            "within10": float((ape <= 0.10).mean() * 100), "n": int(len(y_true))}
