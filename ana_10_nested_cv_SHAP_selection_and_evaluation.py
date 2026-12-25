from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import pandas as pd
import shap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor


RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
N_ESTIMATORS = 200
N_JOBS = 1
N_MORPH_FEATURES = 156
N_DELTA_SAMPLES = 4

DEFAULT_DATA_DIR = (
    "/Users/ziyiwang/Documents/Project_2026_month1_6/"
    "Work_260223_continuous_BP_monitoring/OUTPUT"
)
DEFAULT_ANALYSIS_DIR = (
    "/Users/ziyiwang/Documents/Project_2026_month7_9/"
    "Work_260827_Multi_Feature_Relation"
)
DEFAULT_EXCEL_DEFS = "supplement_feature_definitions.xlsx"

EXCLUDE_SUBJECTS = {
    "yy04_subject_000",
    "yy04_subject_001",
    "yy04_subject_002",
    "yy04_subject_003",
    "yy04_subject_004",
}

# Match ana_6 column layout: 156 delta morphology + 5 static demographics (cols 5..9)
DEMO_INDICES_0BASED = [5, 6, 7, 8, 9]
DEMO_NAMES = ["Height", "Weight", "BMI", "Gender", "Age"]
SIGNAL_INDICES_0BASED = list(range(10, 166))

METHOD_ORDER = [
    "Zero-change baseline",
    "Per-posture mean baseline",
    "All features (161)",
    "Selected features (Nested)",
]


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def find_file(filename: str, search_dirs: list[str]) -> Path | None:
    candidate_path = Path(filename)
    if candidate_path.exists():
        return candidate_path
    for d in search_dirs:
        if not d:
            continue
        p = Path(d) / filename
        if p.exists():
            return p
    return None


def load_morph_feature_names(excel_path: Path | None) -> list[str]:
    if excel_path is None or not excel_path.exists():
        return [f"Feat_{i}" for i in range(1, N_MORPH_FEATURES + 1)]
    df_def = pd.read_excel(excel_path, header=None)
    if len(df_def) != N_MORPH_FEATURES:
        raise ValueError(f"Expected {N_MORPH_FEATURES} rows in {excel_path}, got {len(df_def)}.")
    if df_def.shape[1] == 1:
        return [str(df_def.iloc[i, 0]).strip() for i in range(N_MORPH_FEATURES)]
    return [str(df_def.iloc[i, 1]).strip() for i in range(N_MORPH_FEATURES)]


def encode_gender(val) -> float:
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower()
    return 1.0 if s in {"m", "male", "1", "1.0", "男"} else 0.0


def identify_bp_columns(df: pd.DataFrame) -> tuple[str, str]:
    sbp_col, dbp_col = None, None
    for col in df.columns[:10]:
        name = str(col).strip().upper()
        if ("SBP" in name or "SYS" in name) and "DBP" not in name and "DIA" not in name:
            sbp_col = col
        elif ("DBP" in name or "DIA" in name) and "SBP" not in name and "SYS" not in name:
            dbp_col = col
    if sbp_col is None or dbp_col is None:
        raise ValueError(f"Cannot identify SBP/DBP columns in {list(df.columns[:10])}")
    return sbp_col, dbp_col


def load_subject_dataset(data_dir: Path) -> tuple[list[str], dict[str, list[dict]]]:
    """Load all valid subjects using the same preprocessing and sorting as ana_6."""
    subject_data: dict[str, list[dict]] = {}
    for folder_name in sorted(os.listdir(data_dir)):
        if folder_name in EXCLUDE_SUBJECTS:
            continue
        folder_path = data_dir / folder_name
        if not folder_path.is_dir():
            continue

        csv_path = folder_path / "all_trimmed.csv"
        if not csv_path.exists():
            candidates = sorted(
                f for f in os.listdir(folder_path)
                if f.startswith("all_trimmed") and f.endswith(".csv")
            )
            if not candidates:
                continue
            csv_path = folder_path / candidates[0]

        df = pd.read_csv(csv_path)
        if len(df) < 5 or df.shape[1] < 166:
            continue

        df_clean = df.copy()
        sbp_col, dbp_col = identify_bp_columns(df_clean)
        gender_col = df_clean.columns[8]
        df_clean[gender_col] = df_clean[gender_col].apply(encode_gender).astype(float)

        demo_cols = [df_clean.columns[i] for i in DEMO_INDICES_0BASED]
        signal_cols = [df_clean.columns[i] for i in SIGNAL_INDICES_0BASED]
        for col in list(dict.fromkeys(demo_cols + signal_cols + [sbp_col, dbp_col])):
            df_clean[col] = (
                pd.to_numeric(df_clean[col], errors="coerce")
                .astype(float)
                .ffill()
                .bfill()
                .fillna(0.0)
            )

        static_demo = df_clean.iloc[0, DEMO_INDICES_0BASED].to_numpy(dtype=float)
        base_signal = df_clean.iloc[0, SIGNAL_INDICES_0BASED].to_numpy(dtype=float)
        base_sbp = float(df_clean.iloc[0][sbp_col])
        base_dbp = float(df_clean.iloc[0][dbp_col])
        base_map = (base_sbp + 2.0 * base_dbp) / 3.0

        records = []
        for idx in range(1, 5):
            cur_row = df_clean.iloc[idx]
            cur_sbp = float(cur_row[sbp_col])
            cur_dbp = float(cur_row[dbp_col])
            cur_map = (cur_sbp + 2.0 * cur_dbp) / 3.0
            delta_signal = cur_row.iloc[SIGNAL_INDICES_0BASED].to_numpy(dtype=float) - base_signal
            full_feat = np.concatenate([delta_signal, static_demo])

            records.append({
                "subject": folder_name,
                "record_idx": idx,
                "X": full_feat,
                "SBP": cur_sbp - base_sbp,
                "DBP": cur_dbp - base_dbp,
                "MAP": cur_map - base_map,
                "base_SBP": base_sbp,
                "base_DBP": base_dbp,
                "base_MAP": base_map,
                "abs_SBP": cur_sbp,
                "abs_DBP": cur_dbp,
                "abs_MAP": cur_map,
            })

        if len(records) == N_DELTA_SAMPLES:
            subject_data[folder_name] = records

    subjects = sorted(subject_data.keys())
    if len(subjects) < N_OUTER_FOLDS:
        raise ValueError(f"Found only {len(subjects)} valid subjects; need at least {N_OUTER_FOLDS}.")
    return subjects, subject_data


def run_inner_shap_and_two_stage_selection(
    train_subjects: list[str],
    subject_data: dict[str, list[dict]],
    target: str,
    feature_names: list[str],
    n_estimators: int,
    step: float,
    seed: int,
) -> dict:
    """Perform inner 5-fold subject-level SHAP analysis and two-stage selection strictly on outer training subjects."""
    n_train_sub = len(train_subjects)
    n_features = len(feature_names)

    X_outer_train = np.vstack([r["X"] for s in train_subjects for r in subject_data[s]])
    y_outer_train = np.array([r[target] for s in train_subjects for r in subject_data[s]], dtype=float)
    groups = np.repeat(np.arange(n_train_sub), N_DELTA_SAMPLES)

    inner_kf = KFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=seed)
    fold_mean_abs_shap = np.zeros((N_INNER_FOLDS, n_features), dtype=float)
    oof_shap = np.zeros_like(X_outer_train, dtype=float)

    for inner_fold, (tr_idx, va_idx) in enumerate(inner_kf.split(np.arange(n_train_sub))):
        tr_mask = np.isin(groups, tr_idx)
        va_mask = np.isin(groups, va_idx)

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=N_JOBS,
        )
        rf.fit(X_outer_train[tr_mask], y_outer_train[tr_mask])

        explainer = shap.TreeExplainer(rf)
        shap_train = np.asarray(explainer.shap_values(X_outer_train[tr_mask]), dtype=float)
        fold_mean_abs_shap[inner_fold] = np.mean(np.abs(shap_train), axis=0)
        oof_shap[va_mask] = np.asarray(explainer.shap_values(X_outer_train[va_mask]), dtype=float)

    # Stage 1: Retain features with inner 5-fold mean |SHAP| >= overall average
    mean_abs_all = np.mean(fold_mean_abs_shap, axis=0)
    stage1_threshold = float(np.mean(mean_abs_all))
    stage1_indices = [i for i in range(n_features) if mean_abs_all[i] >= stage1_threshold]
    if len(stage1_indices) == 0:
        stage1_indices = [int(np.argmax(mean_abs_all))]

    # Stage 2: Silhouette-optimized hierarchical clustering on inner OOF SHAP correlations
    if len(stage1_indices) <= 2:
        selected_indices = stage1_indices
        best_r, best_score = np.nan, np.nan
    else:
        df_shap_s1 = pd.DataFrame(oof_shap[:, stage1_indices])
        corr_s1 = df_shap_s1.corr(method="pearson").fillna(0.0).to_numpy(dtype=float, copy=True)
        np.fill_diagonal(corr_s1, 1.0)
        dist_mat_s1 = np.clip(1.0 - corr_s1, 0.0, 2.0)
        np.fill_diagonal(dist_mat_s1, 0.0)
        linkage_mat = linkage(squareform(dist_mat_s1, checks=False), method="average")

        r_grid = np.round(np.arange(0.20, 0.80 + 1e-5, step), 4)
        best_r, best_score, best_clusters = np.nan, -np.inf, None

        for r in r_grid:
            clusters = fcluster(linkage_mat, t=1.0 - r, criterion="distance")
            n_clusters = len(np.unique(clusters))
            if 1 < n_clusters < len(stage1_indices):
                score = float(silhouette_score(dist_mat_s1, clusters, metric="precomputed"))
                if score > best_score:
                    best_score = score
                    best_r = float(r)
                    best_clusters = clusters

        if best_clusters is None:
            selected_indices = stage1_indices
            best_r, best_score = np.nan, np.nan
        else:
            selected_indices = []
            for cid in np.unique(best_clusters):
                member_pos = [stage1_indices[k] for k, c in enumerate(best_clusters) if c == cid]
                rep_idx = max(member_pos, key=lambda idx: mean_abs_all[idx])
                selected_indices.append(rep_idx)
            selected_indices.sort(key=lambda idx: -mean_abs_all[idx])

    return {
        "stage1_count": len(stage1_indices),
        "stage2_count": len(selected_indices),
        "selected_indices": selected_indices,
        "selected_names": [feature_names[i] for i in selected_indices],
        "optimal_r": best_r,
        "max_silhouette": best_score if np.isfinite(best_score) else np.nan,
    }


def safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if (
        len(np.unique(y_pred)) <= 1
        or np.isnan(y_pred).any()
        or np.std(y_true) == 0.0
        or np.std(y_pred) == 0.0
    ):
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def compute_bp_metrics(
    y_true_delta: np.ndarray,
    y_pred_delta: np.ndarray,
    y_true_abs: np.ndarray,
    y_pred_abs: np.ndarray,
) -> dict:
    # Matches ana_6 / Table 6: errors on reconstructed absolute BP (mathematically identical to delta errors)
    err_abs = y_pred_abs - y_true_abs
    mae = float(mean_absolute_error(y_true_abs, y_pred_abs))
    rmse = float(np.sqrt(mean_squared_error(y_true_abs, y_pred_abs)))
    sde = float(np.std(err_abs, ddof=1)) if len(err_abs) > 1 else 0.0
    abs_r = safe_pearson_r(y_true_abs, y_pred_abs)
    abs_r2 = float(r2_score(y_true_abs, y_pred_abs))
    delta_r = safe_pearson_r(y_true_delta, y_pred_delta)
    delta_r2 = float(r2_score(y_true_delta, y_pred_delta))
    return {
        "MAE": mae,
        "RMSE": rmse,
        "SDE": sde,
        "Abs_Pearson_r": abs_r,
        "Abs_R2": abs_r2,
        "Delta_Pearson_r": delta_r,
        "Delta_R2": delta_r2,
    }


def get_sig_label(p_val: float) -> str:
    if pd.isna(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def subject_level_delta_mae(
    df_ref: pd.DataFrame,
    df_method: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> dict:
    """Compute subject-level Delta MAE = Subject_MAE(Ref) - Subject_MAE(Method),
    2000-iteration subject-cluster bootstrap 95% CI, and Wilcoxon signed-rank test."""
    s_ref = df_ref.groupby("Subject_ID", sort=True)["Abs_Error"].mean()
    s_meth = df_method.groupby("Subject_ID", sort=True)["Abs_Error"].mean()
    common = s_ref.index.intersection(s_meth.index)

    ae_ref = s_ref.loc[common].to_numpy(dtype=float)
    ae_meth = s_meth.loc[common].to_numpy(dtype=float)
    delta_subj = ae_ref - ae_meth
    n_subj = len(delta_subj)

    if n_subj == 0 or np.allclose(delta_subj, 0.0, atol=1e-12):
        return {
            "Delta_MAE": 0.0,
            "Delta_MAE_95CI": "0.0000 [0.0000, 0.0000]",
            "Wilcoxon_p": np.nan,
            "Sig": "",
        }

    try:
        _, p_val = wilcoxon(ae_ref, ae_meth)
        p_val = float(p_val)
    except ValueError:
        p_val = np.nan

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_subj, size=(n_boot, n_subj))
    boot_means = np.mean(delta_subj[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    delta_mean = float(np.mean(delta_subj))

    return {
        "Delta_MAE": delta_mean,
        "Delta_MAE_95CI": f"{delta_mean:.4f} [{ci_low:.4f}, {ci_high:.4f}]",
        "Wilcoxon_p": p_val,
        "Sig": get_sig_label(p_val),
    }


def fmt_mean_sd(series: pd.Series) -> str:
    valid = series.dropna()
    if valid.empty:
        return "NaN"
    return f"{valid.mean():.4f} ± {valid.std(ddof=1):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nested 5-fold subject-level CV combining SHAP two-stage selection and Decision Tree evaluation."
    )
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory with yy04_subject_* folders.")
    parser.add_argument("--excel_defs", default=DEFAULT_EXCEL_DEFS, help="156 morphological feature definitions Excel.")
    parser.add_argument("--output_csv", default="nested_5fold_cv_shap_dt_results.csv", help="Output CSV path.")
    parser.add_argument("--targets", nargs="+", default=["SBP", "DBP", "MAP"], choices=["SBP", "DBP", "MAP"])
    parser.add_argument("--n_estimators", type=int, default=N_ESTIMATORS, help="Random Forest trees for SHAP.")
    parser.add_argument("--step", type=float, default=0.05, help="Threshold step for Stage 2 clustering.")
    parser.add_argument("--n_boot", type=int, default=2000, help="Subject-cluster bootstrap iterations.")
    parser.add_argument("--random_state", type=int, default=RANDOM_STATE, help="Random seed.")
    args = parser.parse_args()

    set_global_seed(args.random_state)
    data_dir = Path(args.data_dir)
    search_dirs = [DEFAULT_ANALYSIS_DIR, str(data_dir), os.getcwd()]
    excel_path = find_file(args.excel_defs, search_dirs)

    morph_names = load_morph_feature_names(excel_path)
    feature_names = morph_names + DEMO_NAMES

    subjects, subject_data = load_subject_dataset(data_dir)
    print(f"Loaded {len(subjects)} subjects ({len(subjects) * N_DELTA_SAMPLES} delta records).")

    # Exact same outer 5-fold subject split as ana_6
    kf_outer = KFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=args.random_state)
    outer_splits = list(kf_outer.split(subjects))

    split_fs_rows = []
    fold_metric_rows = []
    summary_rows = []

    for target in args.targets:
        print(f"\n=== Running Nested 5-Fold CV for {target} ===")
        oof_sample_records = []

        for fold_no, (train_sub_idx, test_sub_idx) in enumerate(outer_splits, start=1):
            train_subs = [subjects[i] for i in train_sub_idx]
            test_subs = [subjects[i] for i in test_sub_idx]

            train_recs = [r for s in train_subs for r in subject_data[s]]
            test_recs = [r for s in test_subs for r in subject_data[s]]

            X_train_full = np.vstack([r["X"] for r in train_recs])
            y_train_delta = np.array([r[target] for r in train_recs], dtype=float)
            X_test_full = np.vstack([r["X"] for r in test_recs])
            y_test_delta = np.array([r[target] for r in test_recs], dtype=float)
            base_test = np.array([r[f"base_{target}"] for r in test_recs], dtype=float)
            y_test_abs = np.array([r[f"abs_{target}"] for r in test_recs], dtype=float)

            # Nested feature selection strictly inside outer training fold
            fs_info = run_inner_shap_and_two_stage_selection(
                train_subjects=train_subs,
                subject_data=subject_data,
                target=target,
                feature_names=feature_names,
                n_estimators=args.n_estimators,
                step=args.step,
                seed=args.random_state,
            )
            sel_idx = fs_info["selected_indices"]

            print(
                f"  Fold {fold_no}: train={len(train_subs)} subj ({len(train_recs)} rec), "
                f"test={len(test_subs)} subj ({len(test_recs)} rec) | "
                f"Stage1={fs_info['stage1_count']}, Stage2={fs_info['stage2_count']} "
                f"(r*={fs_info['optimal_r']})"
            )

            split_fs_rows.append({
                "Target_BP": target,
                "Fold": fold_no,
                "Train_Subjects": len(train_subs),
                "Train_Records": len(train_recs),
                "Test_Subjects": len(test_subs),
                "Test_Records": len(test_recs),
                "Stage1_Feature_Count": fs_info["stage1_count"],
                "Stage2_Feature_Count": fs_info["stage2_count"],
                "Optimal_r": round(fs_info["optimal_r"], 4) if not pd.isna(fs_info["optimal_r"]) else np.nan,
                "Max_Silhouette": round(fs_info["max_silhouette"], 4) if not pd.isna(fs_info["max_silhouette"]) else np.nan,
                "Stage2_Selected_Features": "; ".join(fs_info["selected_names"]),
            })

            # 1. Zero-change baseline
            pred_delta_zero = np.zeros_like(y_test_delta)

            # 2. Per-posture mean baseline (estimated strictly from outer training fold)
            posture_means = {
                p_idx: float(np.mean([r[target] for r in train_recs if r["record_idx"] == p_idx]))
                for p_idx in range(1, 5)
            }
            pred_delta_posture = np.array([posture_means[r["record_idx"]] for r in test_recs], dtype=float)

            # 3. Decision Tree on all 161 features (fixed parameters matching ana_6)
            dt_full = DecisionTreeRegressor(
                max_depth=5,
                min_samples_leaf=5,
                random_state=args.random_state,
            )
            dt_full.fit(X_train_full, y_train_delta)
            pred_delta_full = dt_full.predict(X_test_full)

            # 4. Decision Tree on fold-specific Stage 2 selected features
            dt_sel = DecisionTreeRegressor(
                max_depth=5,
                min_samples_leaf=5,
                random_state=args.random_state,
            )
            dt_sel.fit(X_train_full[:, sel_idx], y_train_delta)
            pred_delta_sel = dt_sel.predict(X_test_full[:, sel_idx])

            fold_preds = {
                "Zero-change baseline": (0, pred_delta_zero),
                "Per-posture mean baseline": (0, pred_delta_posture),
                "All features (161)": (X_train_full.shape[1], pred_delta_full),
                "Selected features (Nested)": (len(sel_idx), pred_delta_sel),
            }

            # Store sample-level test predictions (both delta and reconstructed absolute BP)
            fold_sample_dfs = {}
            for method_name in METHOD_ORDER:
                _, pred_delta = fold_preds[method_name]
                pred_abs = base_test + pred_delta
                rows = [
                    {
                        "Target_BP": target,
                        "Fold": fold_no,
                        "Method": method_name,
                        "Subject_ID": rec["subject"],
                        "Record_Idx": rec["record_idx"],
                        "Baseline_BP": float(b_bp),
                        "True_Delta_BP": float(yt_d),
                        "Pred_Delta_BP": float(yp_d),
                        "True_BP": float(yt_a),
                        "Pred_BP": float(yp_a),
                        "Abs_Error": float(abs(yt_a - yp_a)),
                    }
                    for rec, b_bp, yt_d, yp_d, yt_a, yp_a in zip(
                        test_recs, base_test, y_test_delta, pred_delta, y_test_abs, pred_abs
                    )
                ]
                fold_sample_dfs[method_name] = pd.DataFrame(rows)
                oof_sample_records.extend(rows)

            df_zero_fold = fold_sample_dfs["Zero-change baseline"]
            df_all_fold = fold_sample_dfs["All features (161)"]

            for method_name in METHOD_ORDER:
                feat_cnt, pred_delta = fold_preds[method_name]
                pred_abs = base_test + pred_delta
                m = compute_bp_metrics(y_test_delta, pred_delta, y_test_abs, pred_abs)

                if method_name == "Zero-change baseline":
                    stat_zero = {
                        "Delta_MAE": 0.0,
                        "Delta_MAE_95CI": "Reference",
                        "Wilcoxon_p": np.nan,
                        "Sig": "",
                    }
                else:
                    stat_zero = subject_level_delta_mae(
                        df_ref=df_zero_fold,
                        df_method=fold_sample_dfs[method_name],
                        n_boot=args.n_boot,
                        seed=args.random_state,
                    )

                if method_name == "All features (161)":
                    stat_all = {
                        "Delta_MAE": 0.0,
                        "Delta_MAE_95CI": "Reference",
                        "Wilcoxon_p": np.nan,
                        "Sig": "",
                    }
                else:
                    stat_all = subject_level_delta_mae(
                        df_ref=df_all_fold,
                        df_method=fold_sample_dfs[method_name],
                        n_boot=args.n_boot,
                        seed=args.random_state,
                    )

                fold_metric_rows.append({
                    "Target_BP": target,
                    "Fold": fold_no,
                    "Method": method_name,
                    "Feature_Count": feat_cnt,
                    "MAE": round(m["MAE"], 4),
                    "RMSE": round(m["RMSE"], 4),
                    "SDE": round(m["SDE"], 4),
                    "Abs_Pearson_r": round(m["Abs_Pearson_r"], 4),
                    "Abs_R2": round(m["Abs_R2"], 4),
                    "Delta_Pearson_r": round(m["Delta_Pearson_r"], 4),
                    "Delta_R2": round(m["Delta_R2"], 4),
                    "Subject_Delta_MAE_vs_Zero": round(stat_zero["Delta_MAE"], 4),
                    "Subject_Delta_MAE_vs_Zero_95CI": stat_zero["Delta_MAE_95CI"],
                    "Wilcoxon_p_vs_Zero": round(stat_zero["Wilcoxon_p"], 6) if not pd.isna(stat_zero["Wilcoxon_p"]) else np.nan,
                    "Sig": stat_zero["Sig"],
                    "Subject_Delta_MAE_vs_All": round(stat_all["Delta_MAE"], 4),
                    "Subject_Delta_MAE_vs_All_95CI": stat_all["Delta_MAE_95CI"],
                    "Wilcoxon_p_vs_All": round(stat_all["Wilcoxon_p"], 6) if not pd.isna(stat_all["Wilcoxon_p"]) else np.nan,
                    "Sig_vs_All": stat_all["Sig"],
                })

        # 5-fold mean ± SD summary and 70-subject OOF subject-level Delta MAE comparisons
        df_oof_target = pd.DataFrame(oof_sample_records)
        df_folds_target = pd.DataFrame([r for r in fold_metric_rows if r["Target_BP"] == target])
        df_zero_oof = df_oof_target[df_oof_target["Method"] == "Zero-change baseline"]
        df_all_oof = df_oof_target[df_oof_target["Method"] == "All features (161)"]

        for method_name in METHOD_ORDER:
            grp = df_folds_target[df_folds_target["Method"] == method_name]
            df_meth_oof = df_oof_target[df_oof_target["Method"] == method_name]

            if method_name == "Zero-change baseline":
                stat_zero_oof = {
                    "Delta_MAE": 0.0,
                    "Delta_MAE_95CI": "Reference",
                    "Wilcoxon_p": np.nan,
                    "Sig": "",
                }
            else:
                stat_zero_oof = subject_level_delta_mae(
                    df_ref=df_zero_oof,
                    df_method=df_meth_oof,
                    n_boot=args.n_boot,
                    seed=args.random_state,
                )

            if method_name == "All features (161)":
                stat_all_oof = {
                    "Delta_MAE": 0.0,
                    "Delta_MAE_95CI": "Reference",
                    "Wilcoxon_p": np.nan,
                    "Sig": "",
                }
            else:
                stat_all_oof = subject_level_delta_mae(
                    df_ref=df_all_oof,
                    df_method=df_meth_oof,
                    n_boot=args.n_boot,
                    seed=args.random_state,
                )

            feat_mean = grp["Feature_Count"].mean()
            feat_std = grp["Feature_Count"].std(ddof=1)
            feat_str = f"{int(feat_mean)}" if np.isclose(feat_std, 0.0) else f"{feat_mean:.1f} ± {feat_std:.1f}"

            summary_rows.append({
                "Target_BP": target,
                "Method": method_name,
                "Feature_Count": feat_str,
                "MAE_Mean_SD": fmt_mean_sd(grp["MAE"]),
                "RMSE_Mean_SD": fmt_mean_sd(grp["RMSE"]),
                "SDE_Mean_SD": fmt_mean_sd(grp["SDE"]),
                "Abs_Pearson_r_Mean_SD": fmt_mean_sd(grp["Abs_Pearson_r"]),
                "Abs_R2_Mean_SD": fmt_mean_sd(grp["Abs_R2"]),
                "Delta_Pearson_r_Mean_SD": fmt_mean_sd(grp["Delta_Pearson_r"]),
                "Delta_R2_Mean_SD": fmt_mean_sd(grp["Delta_R2"]),
                "Subject_Delta_MAE_vs_Zero": round(stat_zero_oof["Delta_MAE"], 4),
                "Subject_Delta_MAE_vs_Zero_95CI": stat_zero_oof["Delta_MAE_95CI"],
                "Wilcoxon_p_vs_Zero": round(stat_zero_oof["Wilcoxon_p"], 6) if not pd.isna(stat_zero_oof["Wilcoxon_p"]) else np.nan,
                "Sig": stat_zero_oof["Sig"],
                "Subject_Delta_MAE_vs_All": round(stat_all_oof["Delta_MAE"], 4),
                "Subject_Delta_MAE_vs_All_95CI": stat_all_oof["Delta_MAE_95CI"],
                "Wilcoxon_p_vs_All": round(stat_all_oof["Wilcoxon_p"], 6) if not pd.isna(stat_all_oof["Wilcoxon_p"]) else np.nan,
                "Sig_vs_All": stat_all_oof["Sig"],
            })

    df_split_fs = pd.DataFrame(split_fs_rows)
    df_summary = pd.DataFrame(summary_rows)
    df_folds = pd.DataFrame(fold_metric_rows)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("# ==============================================================================\n")
        f.write("# SECTION 1: 5-FOLD SUMMARY PERFORMANCE & SUBJECT-LEVEL DELTA MAE COMPARISONS\n")
        f.write("# Note: Metrics computed on reconstructed absolute BP (base_BP + pred_delta_BP);\n")
        f.write("#       Delta_MAE = Subject_MAE(Ref) - Subject_MAE(Method); positive = lower MAE.\n")
        f.write("#       95% CIs from 2000-iteration subject-cluster bootstrap; Wilcoxon p-value.\n")
        f.write("# ==============================================================================\n")
        df_summary.to_csv(f, index=False)

        f.write("\n# ==============================================================================\n")
        f.write("# SECTION 2: OUTER 5-FOLD DATA PARTITION & NESTED TWO-STAGE FEATURE SELECTION\n")
        f.write("# ==============================================================================\n")
        df_split_fs.to_csv(f, index=False)

        f.write("\n# ==============================================================================\n")
        f.write("# SECTION 3: PER-FOLD PERFORMANCE & FOLD-LEVEL SUBJECT DELTA MAE COMPARISONS\n")
        f.write("# ==============================================================================\n")
        df_folds.to_csv(f, index=False)

    print(f"\nNested 5-fold CV results saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()