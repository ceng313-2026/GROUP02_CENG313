"""
Baseline and proposed model implementations for Jane Street Market Forecasting.
"""
import numpy as np
from sklearn.linear_model import Ridge
import lightgbm as lgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

"""
assignment 2 additions
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.optimize import minimize

class ZeroBaseline:
    """Tüm gözlemlere 0.0 atayan resmi naif referans baseline modeli."""
    def fit(self, X_train, y_train=None, w_train=None, **kwargs):
        return self

    def predict(self, X):
        return np.zeros(X.shape[0], dtype=np.float32)


class RidgeBaseline:
    """Çoklu korelasyona karşı L2 regülarizasyonlu doğrusal regresyon baseline modeli."""
    def __init__(self, alpha: float = 100.0, random_state: int = 42):
        self.model = Ridge(alpha=alpha, random_state=random_state)

    def fit(self, X_train, y_train, w_train=None, **kwargs):
        self.model.fit(X_train, y_train, sample_weight=w_train)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.clip(preds, -5.0, 5.0).astype(np.float32)


class LGBMBaseline:
    """Hızlı yaprak odaklı (leaf-wise) LightGBM baseline modeli."""
    def __init__(self, params: dict = None):
        default_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = None

    def fit(self, X_train, y_train, w_train=None, X_val=None, y_val=None, w_val=None):
        self.model = lgb.LGBMRegressor(**self.params)
        fit_kwargs = {"sample_weight": w_train}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_sample_weight"] = [w_val]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
        self.model.fit(X_train, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.clip(preds, -5.0, 5.0).astype(np.float32)


class XGBoostBaseline:
    """Histogram tabanlı derinlik odaklı (depth-wise) XGBoost baseline modeli."""
    def __init__(self, params: dict = None):
        default_params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
            "early_stopping_rounds": 30
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = None

    def fit(self, X_train, y_train, w_train=None, X_val=None, y_val=None, w_val=None):
        fit_params = self.params.copy()
        if X_val is None or y_val is None:
            fit_params.pop("early_stopping_rounds", None)
            
        self.model = XGBRegressor(**fit_params)
        fit_kwargs = {"sample_weight": w_train, "verbose": False}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            if w_val is not None:
                fit_kwargs["sample_weight_eval_set"] = [w_val]
                
        self.model.fit(X_train, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.clip(preds, -5.0, 5.0).astype(np.float32)


class CatBoostBaseline:
    """Gürültüye dayanıklı simetrik ağaçlı CatBoost baseline modeli."""
    def __init__(self, params: dict = None):
        default_params = {
            "iterations": 400,
            "learning_rate": 0.06,
            "depth": 6,
            "loss_function": "RMSE",
            "random_seed": 42,
            "thread_count": -1,
            "verbose": 0
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model = None

    def fit(self, X_train, y_train, w_train=None, X_val=None, y_val=None, w_val=None):
        self.model = CatBoostRegressor(**self.params)
        fit_kwargs = {"sample_weight": w_train, "verbose": False}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = (X_val, y_val)
            fit_kwargs["early_stopping_rounds"] = 30
            
        self.model.fit(X_train, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.clip(preds, -5.0, 5.0).astype(np.float32)

"""
assignment 2 additions
"""

class _TabularMLP(nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_dims=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers = []
        prev_dim = in_features
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MultiTaskMLPModel:
    """
    PyTorch Tabular MLP with sample-weighted MSE loss.
    Supports both single-target (1D y) and multi-task (2D y, e.g. all 9 responders).
    """
    def __init__(
        self,
        hidden_dims=(256, 128, 64),
        dropout=0.2,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=4096,
        epochs=20,
        patience=4,
        target_idx=6,
        random_state=42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.target_idx = target_idx
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.is_multitask = False

    def fit(self, X_train, y_train, w_train=None, X_val=None, y_val=None, w_val=None):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.float32)
        if y_tr.ndim == 1:
            y_tr = y_tr[:, None]
            self.is_multitask = False
        else:
            self.is_multitask = True

        w_tr = np.ones(len(X_tr), dtype=np.float32) if w_train is None else np.asarray(w_train, dtype=np.float32)

        self.model = _TabularMLP(
            in_features=X_tr.shape[1],
            out_features=y_tr.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(w_tr)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0

        for _ in range(self.epochs):
            self.model.train()
            for bx, by, bw in train_loader:
                bx, by, bw = bx.to(self.device), by.to(self.device), bw.to(self.device)
                optimizer.zero_grad()
                preds = self.model(bx)
                # Weighted MSE across all target columns
                loss = (bw[:, None] * (preds - by) ** 2).sum() / (bw.sum() * by.shape[1] + 1e-8)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                y_v = np.asarray(y_val, dtype=np.float32)
                if y_v.ndim > 1:
                    y_v = y_v[:, self.target_idx]
                w_v = np.ones(len(y_v), dtype=np.float32) if w_val is None else np.asarray(w_val, dtype=np.float32)
                val_loss = float(np.sum(w_v * (y_v - val_preds) ** 2) / (np.sum(w_v) + 1e-8))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.model.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        preds_list = []
        with torch.no_grad():
            for i in range(0, len(X_arr), self.batch_size * 2):
                bx = torch.from_numpy(X_arr[i : i + self.batch_size * 2]).to(self.device)
                out = self.model(bx).cpu().numpy()
                col = out[:, self.target_idx] if self.is_multitask else out[:, 0]
                preds_list.append(col)
        preds = np.concatenate(preds_list, axis=0)
        return np.clip(preds, -5.0, 5.0).astype(np.float32)


class WeightedEnsemble:
    """
    Combines predictions from multiple models using weights optimized
    for sample-weighted zero-mean R^2 on validation data.
    """
    def __init__(self, weights=None):
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)

    def fit_weights(self, val_preds_list, y_val, w_val):
        n_models = len(val_preds_list)
        P = np.column_stack(val_preds_list).astype(np.float64)
        y = np.asarray(y_val, dtype=np.float64)
        w = np.asarray(w_val, dtype=np.float64)
        denom = np.sum(w * (y ** 2)) + 1e-12

        def neg_weighted_r2(weights):
            blend = P @ weights
            return np.sum(w * ((y - blend) ** 2)) / denom

        init_w = np.ones(n_models) / n_models
        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        res = minimize(neg_weighted_r2, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        self.weights = res.x
        return self

    def predict_from_preds(self, preds_list):
        P = np.column_stack(preds_list).astype(np.float64)
        blend = P @ self.weights
        return np.clip(blend, -5.0, 5.0).astype(np.float32)
