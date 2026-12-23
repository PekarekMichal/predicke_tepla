"""
Heat demand prediction — XGBoost with Bayesian hyperparameter optimization.
Predicts hourly heat delivery [GJ/h] from weather, time features, and lagged demand.
"""
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from bayes_opt import BayesianOptimization
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 100)


@dataclass
class Config:
    data_path: Path = Path(r"c:\Users\pekarekmic1\OneDrive - Skupina ČEZ\Plocha\práce\## PREDIKTIVNÍ MODELY - TAS\#2_modely\EPRU\model_2026\vstupní_data\epru_2.parquet")
    model_save_path: Path = Path(r"C:\Users\pekarekmic1\OneDrive - Skupina ČEZ\Plocha\práce\## PREDIKTIVNÍ MODELY - TAS\#2_modely\EPRU\model_2026\modely\EPRU_model_05_2026_final.json")
    sheet_name: str = "hodinové_data_2"
    target: str = "dodavka_tepla"
    t_base: float = 15.0

    train_start: str = "2020-06-01"
    holdout_start: str = "2026-01-01"
    holdout_es_months: int = 3

    cv_n_splits: int = 10
    cv_first_train_frac: float = 0.5
    cv_test_size_hours: int = 24 * 5 * 30

    bo_init_points: int = 20
    bo_n_iter: int = 20
    es_rounds: int = 200
    max_boost_rounds: int = 20_000

    param_bounds: dict = field(default_factory=lambda: {
        "max_depth": (3, 14),
        "learning_rate": (0.01, 0.15),
        "reg_alpha": (0, 7),
        "reg_lambda": (0, 7),
        "min_child_weight": (1, 8),
        "gamma": (0, 1),
        "subsample": (0.7, 0.95),
        "colsample_bytree": (0.6, 1),
        "max_leaves": (32, 256),
    })

    columns_to_drop: list = field(
        default_factory=lambda: [] #"hodina", "mesic", "sin_mesic", "cos_mesic", "sezona"
    )

    use_lag_features: bool = True
    lag_hours: list = field(default_factory=lambda: [24,48])
    rolling_windows: list = field(default_factory=lambda: [6, 24])


CFG = Config()

def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-9)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom) * 100)


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=w)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "SMAPE": smape(y_true, y_pred),
    }


def print_metrics(metrics: dict, prefix: str = "", y_true: np.ndarray = None):
    parts = [f"{k}={v:.2f}" for k, v in metrics.items()]
    if y_true is not None:
        parts += [f"Mean={y_true.mean():.2f}", f"Min={y_true.min():.2f}"]
    print(f"{prefix}{', '.join(parts)}")


def load_raw_data(cfg: Config) -> pd.DataFrame:
    df = pd.read_parquet(cfg.data_path)
    #df = df.set_index("Datum")

    out = pd.DataFrame(index=df.index)
    out["venkovni_teplota"] = df["teplota_venkovní"]
    out[cfg.target] = df["dodavka_tepla"] 
    out = out[out["dodavka_tepla"] >= 18]
    #out["ekvitermni_teplota"] = df["EPRU Požadovaná výstupní teplota GVT"]
    out = out.dropna()


    return out

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index

    df["hodina"] = idx.hour
    df["mesic"] = idx.month
    #df["den_v_tydnu"] = idx.dayofweek
    #df["rok"] = idx.year
    #df["vikend"] = (df.index.dayofweek >= 5).astype(int)
    df["vikend_x_hour"] = (df.index.dayofweek >= 5).astype(int) * df["hodina"]

    df["cos_mesic"] = np.cos(2 * np.pi * idx.month / 12)
    df["sin_mesic"] = np.sin(2 * np.pi * idx.month / 12)
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    #df["den_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    #df["den_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    #df["day_of_year_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365)
    #df["day_of_year_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365)

    if "sezona" not in df.columns:
        month_day = pd.Series(df.index.strftime("%m-%d"), index=df.index)
        df["sezona"] = month_day.between("05-15", "09-20").astype(int)
        
    return df


def add_physics_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    
    df = df.copy()
    idx = df.index
    df["velka_zima"] = (df["venkovni_teplota"] <= -10).astype(int) * idx.hour
    df["stredni_zima"] = (df["venkovni_teplota"] <= -2).astype(int) * idx.hour
    df["mala_zima"] = (df["venkovni_teplota"] <= 5).astype(int) * idx.hour
    return df

def add_lag_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if not cfg.use_lag_features:
        return df

    df = df.copy()
    target = cfg.target

    for lag in cfg.lag_hours:
        df[f"lag_{lag}h"] = df[target].shift(lag)
        #df[f"lag_teplota_{lag}h"] = df["venkovni_teplota"].shift(-lag)
    return df


def add_interaction_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    hdh = np.maximum(cfg.t_base - df["venkovni_teplota"], 0)
    #df["HDH"] = hdh
    t = df["venkovni_teplota"]
    #df["HDH_sq"] = (np.maximum(cfg.t_base - t, 0)) ** 2
    df["HDH_x_hour_sin"] = hdh * df["hour_sin"]
    df["HDH_x_hour_cos"] = hdh * df["hour_cos"]
    return df


def build_features(df: pd.DataFrame, cfg: Config, drop_cols: bool = True, drop_na: bool = True) -> pd.DataFrame:
    df = add_time_features(df)
    #df = add_physics_features(df, cfg)
    #df = add_lag_features(df, cfg)
    #df = add_interaction_features(df, cfg)

    if drop_cols:
        df = df.drop(columns=cfg.columns_to_drop, errors="ignore")

    if drop_na:
        n_before = len(df)
        df = df.dropna()
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            print(f"Dropped {n_dropped} rows with NaN (from lag features)")

    return df

def get_feature_cols(df: pd.DataFrame, cfg: Config) -> list[str]:
    return [c for c in df.columns if c not in (cfg.target)]


def show_correlation(df: pd.DataFrame, threshold: float = 0.75):
    plt.figure(figsize=(20, 10))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
    plt.tight_layout()
    plt.show()

    corr = df.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_pairs = [
        (col, row, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if upper.loc[row, col] > threshold
    ]
    if high_pairs:
        print(f"\nFeature pairs with |corr| > {threshold}:")
        for a, b, val in sorted(high_pairs, key=lambda x: -x[2]):
            print(f"  {a:25s} <-> {b:25s}  {val:.2f}")


def expanding_window_splits(
    n_samples: int, n_splits: int, first_train_frac: float, test_size: int,
) -> list[tuple[list[int], list[int]]]:
    first_train_end = int(n_samples * first_train_frac)
    splits = []
    test_start = first_train_end

    for _ in range(n_splits):
        if test_start + test_size > n_samples:
            break
        splits.append((list(range(test_start)), list(range(test_start, test_start + test_size))))
        test_start += test_size

    print(f"Created {len(splits)} CV folds")
    return splits


def make_xgb_params(
    max_depth, learning_rate, reg_alpha, reg_lambda,
    min_child_weight, gamma, subsample, colsample_bytree, max_leaves,
) -> dict:
    return {
        "booster": "gbtree",
        "max_depth": int(max_depth),
        "eta": float(learning_rate),
        "alpha": float(reg_alpha),
        "lambda": float(reg_lambda),
        "gamma": float(gamma),
        "min_child_weight": int(min_child_weight),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "seed": 42,
        "max_leaves": int(max_leaves),
        "grow_policy": "lossguide",
    }


def train_booster(
    X_train, y_train, X_val, y_val,
    params: dict, features: list[str],
    train_weights=None, val_weights=None,   
    es_rounds: int = 150, num_boost_round: int = 20_000,
    verbose_eval=False,
) -> tuple[xgb.Booster, dict]:
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=train_weights, feature_names=features)
    dval = xgb.DMatrix(X_val, label=y_val, weight=val_weights, feature_names=features)

    evals_result = {}
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "valid")],
        early_stopping_rounds=es_rounds,
        evals_result=evals_result,
        verbose_eval=verbose_eval,
    )
    return booster, evals_result


def predict_best(booster: xgb.Booster, X, features: list[str]) -> np.ndarray:
    dX = xgb.DMatrix(X, feature_names=features)
    try:
        return booster.predict(dX, iteration_range=(0, booster.best_iteration + 1))
    except Exception:
        return booster.predict(dX)


def run_bayesian_optimization(
    df: pd.DataFrame, splits: list, features: list[str], cfg: Config,
) -> dict:
    def objective(**kwargs):
        params = make_xgb_params(**kwargs)
        rmses = []
        for train_idx, val_idx in splits:
            train = df.iloc[train_idx]
            val = df.iloc[val_idx]
            booster, _ = train_booster(
                train[features], train[cfg.target],
                val[features], val[cfg.target],
                params, features,
                es_rounds=cfg.es_rounds,
            )
            y_pred = predict_best(booster, val[features], features)
            rmse = np.sqrt(mean_squared_error(val[cfg.target].values, y_pred))
            rmses.append(rmse)
        return -float(np.mean(rmses))

    optimizer = BayesianOptimization(
        f=objective, pbounds=cfg.param_bounds, random_state=42, allow_duplicate_points=False,
    )
    optimizer.set_gp_params(alpha=1e-4)
    optimizer.maximize(init_points=cfg.bo_init_points, n_iter=cfg.bo_n_iter)

    best = optimizer.max["params"]
    best["max_depth"] = int(best["max_depth"])
    best["min_child_weight"] = int(best["min_child_weight"])
    best["max_leaves"] = int(best["max_leaves"])

    print(f"Best BO score (neg RMSE): {optimizer.max['target']:.4f}")
    return best


def run_cv_evaluation(
    df: pd.DataFrame, splits: list, params: dict, features: list[str], cfg: Config,
) -> tuple[np.ndarray, list[int]]:
    oof_pred = np.full(len(df), np.nan)
    best_iters = []
    train_curves, val_curves = [], []

    fig_splits, ax_splits = plt.subplots(figsize=(20, 8))
    ax_splits.set_title("Train / Validation splits")

    for fold_i, (train_idx, val_idx) in enumerate(splits, 1):
        train = df.iloc[train_idx]
        val = df.iloc[val_idx]

        train[cfg.target].plot(ax=ax_splits, alpha=0.15, color="grey")
        val[cfg.target].plot(ax=ax_splits, alpha=0.6)
        ax_splits.axvline(val.index.min(), color="black", ls="--", alpha=0.3)

        booster, evals_result = train_booster(
            train[features], train[cfg.target],
            val[features], val[cfg.target],
            params, features,
            es_rounds=cfg.es_rounds,
            verbose_eval=100,
        )

        best_iters.append(booster.best_iteration)
        train_curves.append(evals_result["train"]["rmse"])
        val_curves.append(evals_result["valid"]["rmse"])

        y_pred = predict_best(booster, val[features], features)
        oof_pred[val_idx] = y_pred

        m = compute_metrics(val[cfg.target].values, y_pred)
        train_pred = predict_best(booster, train[features], features)
        rmse_train = np.sqrt(mean_squared_error(train[cfg.target], train_pred))
        gap = m["RMSE"] - rmse_train

        print(f"\nFold {fold_i}  |  best_iter={booster.best_iteration}")
        print(f"  Train: {train.index.min()} -> {train.index.max()}")
        print(f"  Val:   {val.index.min()} -> {val.index.max()}")
        print_metrics(m, prefix="  Val:  ", y_true=val[cfg.target].values)
        print(f"  Train RMSE={rmse_train:.2f}  |  Val RMSE={m['RMSE']:.2f}  |  gap={gap:.2f}", end="")
        print("  overfitting" if gap > 2.0 else "  neni overfitting")

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(14, 6))
    for i, (tc, vc) in enumerate(zip(train_curves, val_curves), 1):
        plt.plot(tc, label=f"Train F{i}", alpha=0.7)
        plt.plot(vc, label=f"Val F{i}", alpha=0.7, linestyle="--")
    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title("Learning Curves")
    plt.legend(ncol=4, fontsize="small")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    mask = ~np.isnan(oof_pred)
    oof_m = compute_metrics(df[cfg.target].values[mask], oof_pred[mask])
    print(f"\nOOF metrics:")
    print_metrics(oof_m, prefix="  ")
    print(f"  best_iters: {best_iters}")

    return oof_pred, best_iters


def train_final_model(
    df: pd.DataFrame, params: dict, features: list[str], cfg: Config, cv_best_iters: list[int],
) -> xgb.Booster:
    """    cutoff = df.index.max() - pd.DateOffset(months=cfg.holdout_es_months)
    df_train_es = df[df.index <= cutoff]
    df_eval_es = df[df.index > cutoff]

    print(f"  ES train: {df_train_es.index.min()} -> {df_train_es.index.max()} ({len(df_train_es)} rows)")
    print(f"  ES eval:  {df_eval_es.index.min()} -> {df_eval_es.index.max()} ({len(df_eval_es)} rows)")

    booster_es, _ = train_booster(
        df_train_es[features], df_train_es[cfg.target],
        df_eval_es[features], df_eval_es[cfg.target],
        params, features,
        es_rounds=cfg.es_rounds,
        num_boost_round=cfg.max_boost_rounds,
        verbose_eval=100,
    )
    optimal_rounds = booster_es.best_iteration + 1
    print(f"  Optimal rounds: {optimal_rounds}")
    """
    median_iters = int(np.median(cv_best_iters))
    optimal_rounds = int(median_iters * 1.15)
    print(f"  Using {optimal_rounds} rounds (CV median × 1.15)")

    dall = xgb.DMatrix(df[features], label=df[cfg.target], feature_names=features,)
    final_model = xgb.train(params=params, dtrain=dall, num_boost_round=optimal_rounds)

    final_model.save_model(str(cfg.model_save_path))
    print(f"  Model saved: {cfg.model_save_path}")

    y_pred = final_model.predict(dall)
    m = compute_metrics(df[cfg.target].values, y_pred)
    print_metrics(m, prefix="  Train metrics: ", y_true=df[cfg.target].values)

    gain = final_model.get_score(importance_type="gain")
    print("\n  Feature importances (gain):")
    for k, v in sorted(gain.items(), key=lambda x: -x[1])[:15]:
        print(f"    {k:30s}  {v:.2f}")

    plt.figure(figsize=(20, 8))
    plt.plot(df.index, df[cfg.target], label="Actual", color="blue", alpha=0.7)
    plt.plot(df.index, y_pred, label="Predicted", color="red", ls="--", alpha=0.7)
    plt.xlabel("Time")
    plt.ylabel("Heat demand [GJ/h]")
    plt.title("Final Model: Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    print("\n")
    df["predikce_dodavky"] = y_pred
    df_output = df[["predikce_dodavky", "dodavka_tepla"]].resample("1D").sum()
    
    print(df_output.tail(5))

    return final_model


def predict_new_data(
    df_new: pd.DataFrame,
    df_history: pd.DataFrame,
    cfg: Config,
    model_path: Path = None,
    model: xgb.Booster = None,
    features: list[str] = None,
) -> pd.DataFrame:
    if model is None:
        model = xgb.Booster()
        model.load_model(str(model_path))

    cols_needed = ["venkovni_teplota", cfg.target]
    cols_available = [c for c in cols_needed if c in df_history.columns and c in df_new.columns]

    combined = pd.concat([df_history[cols_available].iloc[-48:], df_new[cols_available]])
    combined = build_features(combined, cfg, drop_na=False)
    df_pred = combined.loc[df_new.index].copy()

    if df_pred[features].isna().any().any():
        nan_cols = df_pred[features].columns[df_pred[features].isna().any()].tolist()
        raise ValueError(
            f"NaN in features {nan_cols}. predict_holdout requires df_new to contain "
            f"real {cfg.target} values. For forecasting future data, use predict_future()."
        )
    

    dX = xgb.DMatrix(df_pred[features], feature_names=features)
    df_new = df_new.copy()
    df_new["prediction"] = model.predict(dX)

    mask = df_new[cfg.target].notna()
    if mask.sum() > 0:
        m = compute_metrics(df_new.loc[mask, cfg.target].values, df_new.loc[mask, "prediction"].values)
        print_metrics(m, prefix="  Inference: ", y_true=df_new.loc[mask, cfg.target].values)
    
    return df_new


def plot_predictions(df: pd.DataFrame, cfg: Config, date_from=None, date_to=None):
    subset = df.copy()
    if date_from:
        subset = subset[subset.index >= date_from]
    if date_to:
        subset = subset[subset.index < date_to]

    plt.figure(figsize=(20, 8))
    plt.plot(subset.index, subset["prediction"], label="Predicted", color="red", alpha=0.8)
    if cfg.target in subset.columns:
        plt.plot(subset.index, subset[cfg.target], label="Actual", color="blue", alpha=0.7)
    plt.xlabel("Time")
    plt.ylabel("Heat demand [GJ/h]")
    plt.title("Prediction vs Actual")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\n")
    df_output = subset[["prediction", cfg.target]].resample("1D").sum()
    print(df_output)
    

def predict_future(df_new, df_history, cfg, model, features):

    cols_needed = ["venkovni_teplota", cfg.target, "sezona"]
    cols_available = [c for c in cols_needed if c in df_history.columns]
    
    # Start with history + forecast window
    hist = df_history[cols_available].iloc[-max(cfg.lag_hours)*2:].copy()
    future = df_new.copy()
    if cfg.target not in future.columns:
        future[cfg.target] = np.nan
    
    combined = pd.concat([hist[cols_available], future[cols_available]])
    combined = build_features(combined, cfg, drop_na=False)
    
    predictions = {}
    
    for ts in df_new.index:
        # Recompute lags from the evolving target series
        for lag in cfg.lag_hours:
            lag_ts = ts - pd.Timedelta(hours=lag)
            if lag_ts in combined.index:
                combined.at[ts, f"lag_{lag}h"] = combined.at[lag_ts, cfg.target]
        
        X_row = combined.loc[[ts], features]
        if X_row.isna().any().any():
            raise ValueError(
                f"NaN at {ts} in features. Check df_history has enough rows "
                f"(need at least {max(cfg.lag_hours)}h before forecast start)."
            )
        
        y_hat = float(model.predict(xgb.DMatrix(X_row, feature_names=features))[0])
        predictions[ts] = y_hat
        combined.at[ts, cfg.target] = y_hat  # feed back for next iteration's lags
    
    df_new = df_new.copy()
    df_new["prediction"] = pd.Series(predictions)
    return df_new


def train_pipeline(cfg: Config = CFG):
    print("Loading data...")
    df_raw = load_raw_data(cfg)

    df_holdout_raw = df_raw[df_raw.index >= cfg.holdout_start].copy()
    df_train_raw = df_raw[
        (df_raw.index >= cfg.train_start) & (df_raw.index < cfg.holdout_start)
    ].sort_index()

    print(f"Train: {df_train_raw.index.min()} -> {df_train_raw.index.max()} ({len(df_train_raw)} rows)")
    print(f"Holdout: {len(df_holdout_raw)} rows\n")

    df = build_features(df_train_raw, cfg)
    features = get_feature_cols(df, cfg)
    print(f"Features ({len(features)}): {features}\n")
    show_correlation(df, threshold=0.8)

    splits = expanding_window_splits(
        len(df), cfg.cv_n_splits, cfg.cv_first_train_frac, cfg.cv_test_size_hours,
    )

    def user_confirm():
        print("\n")
        print(f"Načítám model a připravuji data pro predikci {len(df)} řádků. Pokračovat? (y/n): ", end="", flush=True)
        user_input = input()
        if user_input.lower() != "y":
            print("Predikce zrušena uživatelem.")
            return False
        print("Pokračuji s predikcí...")
        return True

    if not user_confirm():
        sys.exit(0)



    print("\nRunning Bayesian optimization...")
    best_params = run_bayesian_optimization(df, splits, features, cfg)
    print(f"Best params: {best_params}\n")

    core_params = make_xgb_params(**best_params)
    oof_pred, best_iters = run_cv_evaluation(df, splits, core_params, features, cfg)

    print("\nTraining final model...")
    final_model = train_final_model(df, core_params, features, cfg, best_iters)

    if len(df_holdout_raw) > 0:
        print("\n Holdout prediction...")
        df_holdout = predict_new_data(
            df_new=df_holdout_raw, df_history=df_train_raw,
            cfg=cfg, model=final_model, features=features,
        )
        plot_predictions(df_holdout, cfg)

    return final_model, features, df, df_holdout_raw


def predict_pipeline(
    df_new: pd.DataFrame, df_history: pd.DataFrame,
    cfg: Config = CFG, model_path: Path = None,
):
    if model_path is None:
        model_path = cfg.model_save_path

    df_dummy = build_features(df_history.iloc[-49:].copy(), cfg)
    features = get_feature_cols(df_dummy, cfg)

    return predict_new_data(
        df_new=df_new, df_history=df_history,
        cfg=cfg, model_path=model_path, features=features,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Heat demand prediction")
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    args = parser.parse_args()

    if args.mode == "train":
        model, feats, df_train, df_hold = train_pipeline()
    else:
        print("Load your data and call predict_pipeline(df_new, df_history)")