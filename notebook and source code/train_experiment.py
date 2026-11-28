from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


def load_and_preprocess_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    drop_initial_cols = [
        "index",
        "id",
        "scrape_id",
        "host_id",
        "square_feet",
        "license",
    ]
    df = df.drop(columns=drop_initial_cols, errors="ignore")

    drop_meta_cols = [
        "listing_url",
        "last_scraped",
        "name",
        "summary",
        "experiences_offered",
        "thumbnail_url",
        "medium_url",
        "picture_url",
        "xl_picture_url",
        "host_url",
        "host_name",
        "host_since",
        "host_about",
        "host_thumbnail_url",
        "host_picture_url",
        "calendar_last_scraped",
        "first_review",
        "last_review",
        "host_response_rate",
        "host_acceptance_rate",
    ]
    df = df.drop(columns=drop_meta_cols, errors="ignore")

    price_cols = [
        "price",
        "weekly_price",
        "monthly_price",
        "security_deposit",
        "cleaning_fee",
        "extra_people",
    ]
    for col in price_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r"[$,]", "", regex=True)
                .str.strip()
                .pipe(pd.to_numeric, errors="coerce")
            )

    if "amenities" in df.columns:
        amenities_list = (
            df["amenities"]
            .fillna("")
            .astype(str)
            .str.strip("{}")
            .str.replace('"', "", regex=False)
            .str.split(",")
        )
        amenities_dummy = (
            amenities_list.apply(lambda items: ",".join(i.strip() for i in items if i.strip()))
            .str.get_dummies(sep=",")
            .add_prefix("aminity_")
        )
        df = pd.concat([df.drop(columns=["amenities"]), amenities_dummy], axis=1)

    if "host_verifications" in df.columns:
        host_list = (
            df["host_verifications"]
            .fillna("")
            .astype(str)
            .str.strip("[]")
            .str.replace("'", "", regex=False)
            .str.split(",")
        )
        host_dummy = (
            host_list.apply(lambda items: ",".join(i.strip() for i in items if i.strip()))
            .str.get_dummies(sep=",")
            .add_prefix("host_")
        )
        df = pd.concat([df.drop(columns=["host_verifications"]), host_dummy], axis=1)

    desc_cols = [
        "street",
        "space",
        "description",
        "neighborhood_overview",
        "notes",
        "transit",
    ]
    existing_desc_cols = [col for col in desc_cols if col in df.columns]
    if existing_desc_cols:
        df["text"] = (
            df[existing_desc_cols]
            .astype(str)
            .agg(" ".join, axis=1)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        df = df.drop(columns=existing_desc_cols)
    else:
        df["text"] = ""

    df = df.dropna(subset=["price"]).reset_index(drop=True)
    return df


def build_preprocessor(x_train: pd.DataFrame) -> ColumnTransformer:
    num_cols = x_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cand = x_train.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_cols = [col for col in cat_cand if col != "text"]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
            (
                "txt",
                TfidfVectorizer(max_features=300, stop_words="english"),
                "text",
            ),
        ],
        remainder="drop",
    )


def build_model(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                XGBRegressor(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def generate_synthetic_pool(
    x_train_reset: pd.DataFrame,
    y_train_reset: pd.Series,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n_total = len(x_train_reset)

    idx = rng.choice(x_train_reset.index, size=n_total, replace=True)
    x_syn_pool = x_train_reset.loc[idx].copy().reset_index(drop=True)
    y_syn_pool = y_train_reset.loc[idx].copy().reset_index(drop=True)

    nums = x_train_reset.select_dtypes(include=[np.number]).columns
    dummy_cols = [col for col in nums if col.startswith(("aminity_", "host_"))]
    cont_cols = [col for col in nums if col not in dummy_cols]

    for col in cont_cols:
        col_std = x_train_reset[col].std()
        if pd.notna(col_std) and col_std > 0:
            noise = rng.normal(0, 0.1 * col_std, size=n_total)
            x_syn_pool[col] = x_syn_pool[col].astype(float) + noise

    y_std = y_train_reset.std()
    if pd.notna(y_std) and y_std > 0:
        noise_y = rng.normal(0, 0.1 * y_std, size=n_total)
        y_syn_pool = pd.Series(
            np.clip(y_syn_pool.astype(float) + noise_y, a_min=1.0, a_max=None),
            index=x_syn_pool.index,
        )

    if "text" in x_syn_pool.columns:
        x_syn_pool["text"] = rng.permutation(x_syn_pool["text"].values)

    return x_syn_pool, y_syn_pool


def run_experiment(
    data_path: Path = Path("data/listings.csv"),
    output_csv: Path = Path("outputs/synthetic_ratio_results.csv"),
    ratios: list[float] | None = None,
) -> pd.DataFrame:
    if ratios is None:
        ratios = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    df = load_and_preprocess_data(data_path)
    x = df.drop(columns=["price"])
    y = df["price"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(x_train)
    baseline_model = build_model(preprocessor)
    baseline_model.fit(x_train, y_train)
    baseline_metrics = evaluate_predictions(y_test, baseline_model.predict(x_test))
    print(
        f"Baseline -> RMSE: {baseline_metrics['RMSE']:.2f}, "
        f"MAE: {baseline_metrics['MAE']:.2f}, R2: {baseline_metrics['R2']:.4f}"
    )

    x_train_reset = x_train.reset_index(drop=True)
    y_train_reset = y_train.reset_index(drop=True)
    n_total = len(x_train_reset)

    x_syn_pool, y_syn_pool = generate_synthetic_pool(
        x_train_reset, y_train_reset, seed=42
    )

    results = []
    for r in ratios:
        n_syn = int(round(n_total * r))
        n_real = n_total - n_syn

        if n_real == n_total:
            x_mix, y_mix = x_train_reset, y_train_reset
        elif n_syn == n_total:
            x_mix, y_mix = x_syn_pool, y_syn_pool
        else:
            x_mix = pd.concat(
                [x_train_reset.iloc[:n_real], x_syn_pool.iloc[:n_syn]],
                ignore_index=True,
            )
            y_mix = pd.concat(
                [y_train_reset.iloc[:n_real], y_syn_pool.iloc[:n_syn]],
                ignore_index=True,
            )

        model = build_model(build_preprocessor(x_mix))
        model.fit(x_mix, y_mix)
        metrics = evaluate_predictions(y_test, model.predict(x_test))

        results.append(
            {
                "synthetic_ratio": f"{int(r * 100)}%",
                "real_samples": n_real,
                "synthetic_samples": n_syn,
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_csv, index=False)
    return results_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    summary_df = run_experiment(
        data_path=project_root / "data" / "listings.csv",
        output_csv=project_root / "outputs" / "synthetic_ratio_results.csv",
    )
    print("\nExperiment Results:")
    print(summary_df.to_string(index=False))
