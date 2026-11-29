import pandas as pd
import os
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
from matplotlib import pyplot as plt
from sklearn.model_selection import GridSearchCV

base = os.path.dirname(os.path.abspath(__file__))
df = joblib.load(os.path.join(base, "development.pkl"))

categorical_A = ["hr", "weekday", "season", "mnth", "hour_workingday"]
numeric_A = ["workingday", "yr"]
features_A = categorical_A + numeric_A
x_A = df[features_A]
y = np.log1p(df["cnt"]) #y = df["cnt"]
categorical_B = categorical_A + ["weathersit"]
numeric_B = numeric_A + ["temp", "hum", "windspeed"]
features_B = categorical_B + numeric_B
x_B = df[features_B]


def create_outer_folds(df):
    validation_starts = pd.date_range(
        start="2012-04-01",
        end="2012-09-01",
        freq="MS"
    )
    
    folds = []
    for val_start in validation_starts:
        val_end = val_start + pd.offsets.MonthBegin(1)
        train_idx = np.flatnonzero(
            (df["dteday"] < val_start).to_numpy()
        )
        val_idx = np.flatnonzero(
            (
                (df["dteday"] >= val_start)
                & (df["dteday"] < val_end)
            ).to_numpy()
        )
        assert len(train_idx) > 0
        assert len(val_idx) > 0
        folds.append((train_idx, val_idx))

    return folds

outer_folds = create_outer_folds(df)

def original_rmse(estimator, X, y):
    y_pred = np.expm1(estimator.predict(X)) #y_pred = estimator.predict(X)
    y_true = np.expm1(y) #y_true = y
    return -root_mean_squared_error(y_true, y_pred)

def build_model(categorical_features, numeric_features):
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ( "num", "passthrough", numeric_features)])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge())])
    
    search = GridSearchCV(
        estimator=model,
        param_grid={
            "regressor__alpha": [0.01, 0.1, 1, 10, 100]
        },
        cv=TimeSeriesSplit(
            n_splits=3,
            test_size=24 * 14
        ),
        scoring=original_rmse,
        refit=True
    )

    return search

def cross_validate(x, y, df, folds, categorical_features, numeric_features):
    fold_records = []
    validation_records = []

    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        x_train = x.iloc[train_idx]
        y_train = y.iloc[train_idx]
        x_val = x.iloc[val_idx]
        y_val = y.iloc[val_idx]

        search = build_model(categorical_features, numeric_features)
        search.fit(x_train, y_train)
        best_alpha = search.best_params_["regressor__alpha"]

        y_pred = np.expm1(search.predict(x_val))
        y_true = np.expm1(y_val.to_numpy())
        rmse = root_mean_squared_error(y_true, y_pred)

        train_mean = np.expm1(y_train).mean()
        mean_predictions = np.full(
            len(y_true),
            train_mean
        )

        mean_baseline_rmse = root_mean_squared_error(
            y_true,
            mean_predictions
        )

        fold_records.append({
            "fold": k,
            "train_end": df.iloc[train_idx]["dteday"].max(),
            "val_start": df.iloc[val_idx]["dteday"].min(),
            "val_end": df.iloc[val_idx]["dteday"].max(),
            "best_alpha": best_alpha,
            "ridge_rmse": rmse,
            "training_mean_rmse": mean_baseline_rmse
        })

        validation_records.append(
            pd.DataFrame({
                "dteday": df.iloc[val_idx]["dteday"].to_numpy(),
                "fold": k,
                "actual": y_true,
                "predicted": y_pred,
                "residual": y_true - y_pred
            })
        )

        print(
            f"Fold {k}: "
            f"Validation {df.iloc[val_idx]['dteday'].min().date()} "
            f"to {df.iloc[val_idx]['dteday'].max().date()} | "
            f"Alpha={best_alpha} | "
            f"RMSE={rmse:.4f}"
        )

    fold_results = pd.DataFrame(fold_records)

    validation_results = pd.concat(
        validation_records,
        ignore_index=True
    )

    return fold_results, validation_results

def report_results(model_name, fold_results, validation_results, base):
    rmse = fold_results["ridge_rmse"].to_numpy()
    rmse_floor = fold_results["training_mean_rmse"].to_numpy()
    best_alphas = fold_results["best_alpha"].tolist()

    mean_rmse = np.mean(rmse)
    std_rmse = np.std(rmse, ddof=1)
    se_rmse = std_rmse / np.sqrt(len(rmse))

    mean_floor = np.mean(rmse_floor)
    std_floor = np.std(rmse_floor, ddof=1)
    se_floor = std_floor / np.sqrt(len(rmse_floor))

    print(f"\n======= {model_name} RESULTS =======")
    print(fold_results.to_string(index=False))
    print(f"\n{model_name} Mean RMSE: {mean_rmse:.4f}")
    print(f"{model_name} Std RMSE: {std_rmse:.4f}")
    print(f"{model_name} SE: {se_rmse:.4f}")
    print(f"{model_name} RMSE ± SE: {mean_rmse:.4f} ± {se_rmse:.4f}")
    print(f"\nTraining Mean RMSE: {mean_floor:.4f}")
    print(f"Training Mean SE: {se_floor:.4f}")
    print(f"\nBest Alphas by Fold: {best_alphas}")

    fold_results.to_csv(
        os.path.join(base, f"fold_results_{model_name}.csv"),
        index=False
    )
    validation_results.to_csv(
        os.path.join(base, f"validation_results_{model_name}.csv"),
        index=False
    )

    # Residual vs Date
    plt.figure(figsize=(10, 5))
    plt.scatter(validation_results["dteday"], validation_results["residual"], alpha=0.2)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"{model_name}: Residuals vs Date")
    plt.tight_layout()
    plt.savefig(os.path.join(base, f"residual_date_{model_name}.png"), dpi=200)
    plt.show()

    # Residual vs Predicted Count
    plt.figure(figsize=(8, 5))
    plt.scatter(validation_results["predicted"], validation_results["residual"], alpha=0.2)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Rental Count")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"{model_name}: Residuals vs Predicted Count")
    plt.tight_layout()
    plt.savefig(os.path.join(base, f"residual_predicted_{model_name}.png"), dpi=200)
    plt.show()

    return {
        "rmse": rmse,
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "se_rmse": se_rmse,
        "best_alphas": best_alphas
    }

def compare_models(fold_results_A, fold_results_B, base):
    comparison = fold_results_A[
        ["fold", "val_start", "val_end", "ridge_rmse"]
    ].merge(
        fold_results_B[
            ["fold", "val_start", "val_end", "ridge_rmse"]
        ],
        on=["fold", "val_start", "val_end"],
        suffixes=("_A", "_B"),
        validate="one_to_one"
    )
    assert len(comparison) == len(fold_results_A) == len(fold_results_B)
    
    comparison["rmse_diff"] = (
        comparison["ridge_rmse_A"] - comparison["ridge_rmse_B"]
    )
    paired_diff = comparison["rmse_diff"].to_numpy()
    mean_diff = np.mean(paired_diff)
    std_diff = np.std(paired_diff, ddof=1)
    se_diff = std_diff / np.sqrt(len(paired_diff))

    print("\n======= MODEL A VS MODEL B =======")
    print(comparison.to_string(index=False))
    print(f"\nModel A Mean RMSE: {comparison['ridge_rmse_A'].mean():.4f}")
    print(f"Model B Mean RMSE: {comparison['ridge_rmse_B'].mean():.4f}")
    print(f"\nMean Paired Difference: {mean_diff:.4f}")  
    print(f"Paired Difference SD: {std_diff:.4f}")
    print(f"Paired Difference SE: {se_diff:.4f}")
    comparison.to_csv(
        os.path.join(base, "paired_comparison.csv"),
        index=False
    )

    plt.figure(figsize=(9, 5))
    plt.bar(comparison["fold"],comparison["rmse_diff"])
    plt.axhline(0, color="black", linestyle="--")
    plt.axhline(
        mean_diff,
        color="red",
        linestyle="--",
        label=f"Mean Difference = {mean_diff:.2f}"
    )
    plt.xlabel("Validation Fold")
    plt.ylabel("RMSE A - RMSE B (rentals/hour)")
    plt.title("Paired RMSE Difference Across Folds")
    plt.xticks(comparison["fold"])
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(base, "paired_rmse_difference.png"),
        dpi=200
    )
    plt.show()

    return comparison


def fit_final_models(x_A, x_B, y, base):
    final_models = {}
    final_alphas = {}

    model_configs = {
        "A": (x_A, categorical_A, numeric_A),
        "B": (x_B, categorical_B, numeric_B)
    }

    for name, (x, categorical, numeric) in model_configs.items():
        search = build_model(categorical, numeric)
        search.fit(x, y)
        final_models[name] = search.best_estimator_
        final_alphas[name] = search.best_params_["regressor__alpha"]
        joblib.dump(
            final_models[name],
            os.path.join(base, f"final_model_{name}.pkl")
        )
        print(
            f"Model {name} Final Alpha: {final_alphas[name]}"
        )

    return final_models, final_alphas


def evaluate_final_test(final_models, base, train_mean):

    test_df = joblib.load(os.path.join(base, "test.pkl"))
    test_df["dteday"] = pd.to_datetime(test_df["dteday"])
    test_df = test_df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    y_true = test_df["cnt"].to_numpy()
    pred_A = np.expm1(final_models["A"].predict(test_df[features_A]))
    pred_B = np.expm1(final_models["B"].predict(test_df[features_B]))
    pred_mean = np.full(len(y_true), train_mean)
    rmse_floor = root_mean_squared_error(y_true, pred_mean)
    rmse_A = root_mean_squared_error(y_true, pred_A)
    rmse_B = root_mean_squared_error(y_true, pred_B)
    diff = rmse_A - rmse_B

    predictions = pd.DataFrame({
        "dteday": test_df["dteday"],
        "hr": test_df["hr"],
        "actual": y_true,
        "pred_A": pred_A,
        "pred_B": pred_B,
        "residual_A": y_true - pred_A,
        "residual_B": y_true - pred_B
    })
    metrics = {
        "Training Mean": rmse_floor,
        "Model A": rmse_A,
        "Model B": rmse_B,
        "Paired Difference": diff
    }

    print("\n======= FINAL TEST RESULTS =======")
    print(f"Training Mean RMSE: {rmse_floor:.4f}")
    print(f"Model A RMSE: {rmse_A:.4f}")
    print(f"Model B RMSE: {rmse_B:.4f}")
    print(f"RMSE A - RMSE B: {diff:.4f}")
    predictions.to_csv(os.path.join(base, "final_test_predictions.csv"),index=False)

    pd.DataFrame(
        [metrics]
    ).to_csv(
        os.path.join(base, "final_test_results.csv"),
        index=False
    )

    return predictions, metrics


def day_block_bootstrap(predictions, base, n_boot=5000, seed=5420):

    data = predictions.copy()

    # Squared prediction errors for both models
    data["sqerr_A"] = data["residual_A"] ** 2
    data["sqerr_B"] = data["residual_B"] ** 2

    # Keep all observations from each day as one block
    daily = data.groupby("dteday").agg(
        sse_A=("sqerr_A", "sum"),
        sse_B=("sqerr_B", "sum"),
        n=("actual", "size")
    )

    sse_A = daily["sse_A"].to_numpy()
    sse_B = daily["sse_B"].to_numpy()
    counts = daily["n"].to_numpy()

    n_days = len(daily)
    rng = np.random.default_rng(seed)

    # Sample whole days with replacement
    indices = rng.integers(
        0, n_days,
        size=(n_boot, n_days)
    )

    # Total squared errors for each bootstrap sample
    boot_sse_A = sse_A[indices].sum(axis=1)
    boot_sse_B = sse_B[indices].sum(axis=1)
    boot_counts = counts[indices].sum(axis=1)

    boot_rmse_A = np.sqrt(boot_sse_A / boot_counts)
    boot_rmse_B = np.sqrt(boot_sse_B / boot_counts)

    # Paired bootstrap differences
    boot_diff = boot_rmse_A - boot_rmse_B

    ci_lower, ci_upper = np.percentile(
        boot_diff, [2.5, 97.5]
    )

    print("\n======= DAY-BLOCK BOOTSTRAP =======")
    print(f"Bootstrap iterations: {n_boot}")
    print(f"Mean bootstrap difference: {boot_diff.mean():.4f}")
    print(f"95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")

    if ci_lower <= 0 <= ci_upper:
        print("Result: No clear advantage (interval includes zero)")
    elif ci_lower > 0:
        print("Result: Model B has lower RMSE")
    else:
        print("Result: Model A has lower RMSE")

    pd.DataFrame({
        "rmse_difference": boot_diff
    }).to_csv(
        os.path.join(base, "bootstrap_differences.csv"),
        index=False
    )

    # Plot bootstrap distribution
    plt.figure(figsize=(9, 5))
    plt.hist(boot_diff, bins=40, alpha=0.7)
    plt.axvline(0, linestyle="--", label="No difference")
    plt.axvline(ci_lower, linestyle=":",label="95% CI bounds")
    plt.axvline(ci_upper, linestyle=":")
    plt.xlabel("RMSE A - RMSE B (rentals/hour)")
    plt.ylabel("Frequency")
    plt.title("Day-block Bootstrap: Paired RMSE Difference")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(base, "bootstrap_difference.png"),dpi=200)
    plt.show()

    return boot_diff, (ci_lower, ci_upper)


#Model A: Calendar Features Only
fold_results_A, validation_results_A = cross_validate(
    x_A,y,df,outer_folds,categorical_A,numeric_A
    )
results_A = report_results(
    "A", fold_results_A, validation_results_A, base
    )

# Model B: Calendar + Weather Features
fold_results_B, validation_results_B = cross_validate(
    x_B, y, df, outer_folds,categorical_B, numeric_B
    )
results_B = report_results(
    "B", fold_results_B, validation_results_B, base
    )

# Model Comparison
comparison = compare_models(fold_results_A, fold_results_B, base)  

# Final Test Evaluation
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    final_models, final_alphas = fit_final_models(x_A, x_B, y, base)

    final_predictions, final_metrics = evaluate_final_test(final_models,base,train_mean=df["cnt"].mean())

    bootstrap_diffs, bootstrap_ci = day_block_bootstrap(final_predictions,base,n_boot=5000,seed=5420)
