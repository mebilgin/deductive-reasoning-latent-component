#!/usr/bin/env python3
"""Behavior models for FA/pPCA factor scores.

This script tests whether trial-wise latent factor scores predict response time
and accuracy while controlling for task and trial-condition variables. It writes
tables and simple diagnostic plots only; final scientific interpretation stays
outside the script.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FACTOR_SCORES = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "latent_models"
    / "factor_scores_main_exclude_roi_outliers.csv"
)
DEFAULT_METADATA = (
    PROJECT_ROOT
    / "data"
    / "derivatives"
    / "roi_matrices"
    / "metadata_schaefer100_qc.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "tables"
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_RUN_NAME = "main_exclude_roi_outliers"
KNOWN_MISSING_RUN = "sub-1026/Syllogisms/run-01"
KEY_HELPERS = ("_subject_key", "_task_key", "_run_key", "_beta_key")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Fit RT and accuracy models using trial-wise latent factor scores."
    )
    parser.add_argument("--factor-scores", type=Path, default=DEFAULT_FACTOR_SCORES)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--model-type", default="factor_analysis")
    parser.add_argument("--n-factors", type=int, default=3)
    parser.add_argument("--include-k4-sensitivity", action="store_true")
    parser.add_argument("--exclude-low-accuracy-subject-task", action="store_true")
    parser.add_argument("--exclude-high-missing-rt-subject-task", action="store_true")
    parser.add_argument("--correct-only", action="store_true")
    parser.add_argument(
        "--cluster-se-subject",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use cluster-robust standard errors by subject when feasible. Default: true.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Parse booleans saved with mixed CSV representations."""

    if series.dtype == bool:
        return series.fillna(False)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def normalize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create robust keys for score/metadata merging."""

    out = df.copy()
    for column in ("subject", "task"):
        if column not in out.columns:
            out[column] = ""
    out["_subject_key"] = out["subject"].astype(str).str.strip()
    out["_task_key"] = out["task"].astype(str).str.strip()

    if "run" not in out.columns:
        out["run"] = ""
    run_numeric = pd.to_numeric(out["run"], errors="coerce")
    run_string = out["run"].astype(str).str.replace(r"^run-", "", regex=True).str.strip()
    out["_run_key"] = np.where(
        run_numeric.notna(),
        run_numeric.astype("Int64").astype(str).str.zfill(2),
        run_string.str.zfill(2),
    )

    beta_source = "beta_volume_index" if "beta_volume_index" in out.columns else "trial_index"
    beta_numeric = pd.to_numeric(out.get(beta_source, pd.Series(np.nan, index=out.index)), errors="coerce")
    out["_beta_key"] = beta_numeric.astype("Int64").astype(str)
    return out


def factor_columns(n_factors: int) -> list[str]:
    return [f"factor_{idx:02d}" for idx in range(1, n_factors + 1)]


def z_factor_columns(n_factors: int) -> list[str]:
    return [f"z_factor_{idx:02d}" for idx in range(1, n_factors + 1)]


def output_paths(out_dir: Path, fig_dir: Path, run_name: str) -> dict[str, Path]:
    """Return all run-specific output paths."""

    return {
        "rt_models": out_dir / f"behavior_rt_models_{run_name}.csv",
        "accuracy_models": out_dir / f"behavior_accuracy_models_{run_name}.csv",
        "summary": out_dir / f"behavior_model_summary_{run_name}.csv",
        "manifest": out_dir / f"behavior_model_manifest_{run_name}.csv",
        "rt_effects": fig_dir / f"rt_factor_effects_{run_name}.png",
        "accuracy_effects": fig_dir / f"accuracy_factor_effects_{run_name}.png",
        "scores_by_task": fig_dir / f"factor_scores_by_task_{run_name}.png",
        "factor2_scatter": fig_dir / f"factor2_rt_scatter_{run_name}.png",
    }


def ensure_outputs(paths: dict[str, Path], overwrite: bool) -> None:
    """Protect existing outputs unless --overwrite is passed."""

    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "ERROR: behavior model outputs already exist. Pass --overwrite to replace them.\n"
            + "\n".join(str(path) for path in existing)
        )


def load_and_prepare_scores(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    """Load scores/metadata, add QC flags, and apply requested row filters."""

    factor_scores_path = resolve_path(args.factor_scores)
    metadata_path = resolve_path(args.metadata)
    if not factor_scores_path.is_file():
        raise SystemExit(f"ERROR: factor scores not found: {factor_scores_path}")
    if not metadata_path.is_file():
        raise SystemExit(f"ERROR: metadata not found: {metadata_path}")

    scores = pd.read_csv(factor_scores_path)
    metadata = pd.read_csv(metadata_path)
    rows_before = len(scores)

    if "run_name" in scores.columns:
        scores = scores[scores["run_name"].astype(str).eq(args.run_name)].copy()
    if "model_type" in scores.columns:
        scores = scores[scores["model_type"].astype(str).eq(args.model_type)].copy()

    requested_k = [args.n_factors]
    if args.include_k4_sensitivity and 4 not in requested_k:
        requested_k.append(4)
    scores = scores[pd.to_numeric(scores["n_factors"], errors="coerce").isin(requested_k)].copy()
    if scores.empty:
        raise SystemExit("ERROR: no factor-score rows matched run/model/k filters.")

    scores = normalize_key_columns(scores)
    metadata = normalize_key_columns(metadata)

    qc_cols = [
        "roi_outlier",
        "has_missing_rt",
        "incorrect_or_missing",
        "behavior_low_accuracy_subject_task",
        "behavior_high_missing_rt_subject_task",
        "usable_main",
        "usable_behavior_rt",
        "usable_correct_only_sensitivity",
        "response_time_numeric",
        "accuracy_numeric",
    ]
    missing_from_scores = [
        column for column in qc_cols if column in metadata.columns and column not in scores.columns
    ]
    if missing_from_scores:
        qc = metadata.loc[:, list(KEY_HELPERS) + missing_from_scores].drop_duplicates(list(KEY_HELPERS))
        scores = scores.merge(qc, on=list(KEY_HELPERS), how="left")

    for column in [
        "roi_outlier",
        "has_missing_rt",
        "incorrect_or_missing",
        "behavior_low_accuracy_subject_task",
        "behavior_high_missing_rt_subject_task",
        "usable_main",
        "usable_behavior_rt",
        "usable_correct_only_sensitivity",
    ]:
        if column in scores.columns:
            scores[column] = parse_bool_series(scores[column])

    if "response_time_numeric" in scores.columns:
        scores["response_time"] = pd.to_numeric(scores["response_time"], errors="coerce").fillna(
            pd.to_numeric(scores["response_time_numeric"], errors="coerce")
        )
    else:
        scores["response_time"] = pd.to_numeric(scores.get("response_time", np.nan), errors="coerce")
    if "accuracy_numeric" in scores.columns:
        scores["accuracy"] = pd.to_numeric(scores["accuracy"], errors="coerce").fillna(
            pd.to_numeric(scores["accuracy_numeric"], errors="coerce")
        )
    else:
        scores["accuracy"] = pd.to_numeric(scores.get("accuracy", np.nan), errors="coerce")

    include = ~scores.get("roi_outlier", pd.Series(False, index=scores.index)).fillna(False)
    filters = ["roi_outlier == False"]
    if args.exclude_low_accuracy_subject_task and "behavior_low_accuracy_subject_task" in scores.columns:
        include &= ~scores["behavior_low_accuracy_subject_task"].fillna(False)
        filters.append("behavior_low_accuracy_subject_task == False")
    if args.exclude_high_missing_rt_subject_task and "behavior_high_missing_rt_subject_task" in scores.columns:
        include &= ~scores["behavior_high_missing_rt_subject_task"].fillna(False)
        filters.append("behavior_high_missing_rt_subject_task == False")
    if args.correct_only:
        include &= scores["accuracy"].eq(1)
        filters.append("accuracy == 1")

    scores = scores.loc[include].copy().reset_index(drop=True)
    counts = {
        "factor_scores": str(factor_scores_path),
        "metadata": str(metadata_path),
        "rows_before_filtering": int(rows_before),
        "rows_after_filtering": int(len(scores)),
        "requested_k": requested_k,
        "filters": filters,
    }
    return scores, metadata, counts, filters


def add_modeling_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Add clean categorical columns used in statsmodels formulas."""

    out = df.copy()
    out["subject"] = out["subject"].astype(str)
    out["task_cat"] = out["task"].astype(str)
    out["load_cat"] = "load_" + pd.to_numeric(out.get("load", np.nan), errors="coerce").astype("Int64").astype(str)
    valid = parse_bool_series(out.get("validity", pd.Series(False, index=out.index)))
    out["validity_cat"] = np.where(valid, "valid_true", "valid_false")
    out["polarity_cat"] = out.get("polarity", pd.Series("", index=out.index)).astype(str).str.lower()
    out.loc[~out["polarity_cat"].isin(["affirm", "negate"]), "polarity_cat"] = "unknown"
    return out


def standardize_factors(df: pd.DataFrame, n_factors: int) -> pd.DataFrame:
    """Z-score factor columns within the supplied modeling dataset."""

    out = df.copy()
    for factor_col, z_col in zip(factor_columns(n_factors), z_factor_columns(n_factors)):
        values = pd.to_numeric(out[factor_col], errors="coerce")
        mean = values.mean()
        sd = values.std(ddof=0)
        out[z_col] = 0.0 if not np.isfinite(sd) or sd <= 1e-12 else (values - mean) / sd
    return out


def prepare_rt_dataset(scores: pd.DataFrame, n_factors: int) -> pd.DataFrame:
    """Create RT modeling dataset for one k."""

    data = scores[pd.to_numeric(scores["n_factors"], errors="coerce").eq(n_factors)].copy()
    usable = data.get("usable_behavior_rt", pd.Series(True, index=data.index)).fillna(True)
    data = data.loc[usable & data["response_time"].notna() & data["response_time"].gt(0)].copy()
    data["log_rt"] = np.log(data["response_time"])
    data = add_modeling_categories(data)
    return standardize_factors(data, n_factors)


def prepare_accuracy_dataset(scores: pd.DataFrame, n_factors: int) -> pd.DataFrame:
    """Create accuracy modeling dataset for one k."""

    data = scores[pd.to_numeric(scores["n_factors"], errors="coerce").eq(n_factors)].copy()
    data = data.loc[data["accuracy"].isin([0, 1])].copy()
    data = add_modeling_categories(data)
    return standardize_factors(data, n_factors)


def base_terms() -> str:
    return "C(task_cat) + C(load_cat) + C(validity_cat) + C(polarity_cat)"


def single_factor_formula(outcome: str, z_factor: str) -> str:
    return f"{outcome} ~ {z_factor} + {base_terms()} + {z_factor}:C(task_cat)"


def combined_formula(outcome: str, n_factors: int) -> str:
    z_cols = z_factor_columns(n_factors)
    main = " + ".join(z_cols)
    interactions = " + ".join(f"{column}:C(task_cat)" for column in z_cols)
    return f"{outcome} ~ {main} + {base_terms()} + {interactions}"


def baseline_formula(outcome: str) -> str:
    return f"{outcome} ~ {base_terms()}"


def fit_rt_model(formula: str, data: pd.DataFrame, cluster: bool) -> tuple[Any, str, bool, str]:
    """Fit RT model, preferring MixedLM and falling back to OLS."""

    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = smf.mixedlm(formula, data=data, groups=data["subject"])
            result = model.fit(reml=False, method="lbfgs", maxiter=500, disp=False)
            if not np.isfinite(result.llf):
                raise RuntimeError("MixedLM returned non-finite log-likelihood.")
            notes.extend(str(item.message) for item in caught)
            return result, "MixedLM_random_intercept_subject", False, " | ".join(notes)
        except Exception as exc:
            notes.append(f"MixedLM failed: {exc}")

    ols_formula = formula + " + C(subject)"
    try:
        ols = smf.ols(ols_formula, data=data).fit()
        if cluster:
            ols = ols.get_robustcov_results(cov_type="cluster", groups=data["subject"])
        return ols, "OLS_subject_fixed_effects_clusterSE" if cluster else "OLS_subject_fixed_effects", True, " | ".join(notes)
    except Exception as exc:
        notes.append(f"OLS with subject fixed effects failed: {exc}")
        ols = smf.ols(formula, data=data).fit()
        if cluster:
            ols = ols.get_robustcov_results(cov_type="cluster", groups=data["subject"])
        return ols, "OLS_clusterSE" if cluster else "OLS", True, " | ".join(notes)


def fit_accuracy_model(formula: str, data: pd.DataFrame, cluster: bool) -> tuple[Any, str, bool, str]:
    """Fit binomial GLM, preferring subject fixed effects when feasible."""

    notes: list[str] = []
    fe_formula = formula + " + C(subject)"
    try:
        model = smf.glm(fe_formula, data=data, family=sm.families.Binomial())
        if cluster:
            result = model.fit(maxiter=200, cov_type="cluster", cov_kwds={"groups": data["subject"]})
        else:
            result = model.fit(maxiter=200)
        if not np.isfinite(result.llf):
            raise RuntimeError("GLM returned non-finite log-likelihood.")
        return (
            result,
            "GLM_binomial_subject_fixed_effects_clusterSE" if cluster else "GLM_binomial_subject_fixed_effects",
            False,
            "",
        )
    except Exception as exc:
        notes.append(f"GLM with subject fixed effects failed: {exc}")

    try:
        model = smf.glm(formula, data=data, family=sm.families.Binomial())
        if cluster:
            result = model.fit(maxiter=200, cov_type="cluster", cov_kwds={"groups": data["subject"]})
        else:
            result = model.fit(maxiter=200)
        return result, "GLM_binomial_clusterSE" if cluster else "GLM_binomial", True, " | ".join(notes)
    except Exception as exc:
        notes.append(f"GLM failed: {exc}")
        raise RuntimeError("Accuracy model failed: " + " | ".join(notes)) from exc


def result_series(result: Any, attr: str) -> pd.Series:
    """Return a statsmodels result attribute as a term-indexed Series."""

    values = getattr(result, attr)
    if isinstance(values, pd.Series):
        return values
    names = getattr(result.model, "exog_names", None)
    return pd.Series(np.asarray(values), index=names)


def result_conf_int(result: Any) -> pd.DataFrame:
    ci = result.conf_int()
    if isinstance(ci, pd.DataFrame):
        return ci
    names = getattr(result.model, "exog_names", None)
    return pd.DataFrame(ci, index=names, columns=[0, 1])


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return np.nan


def model_fit_stats(result: Any, data: pd.DataFrame, family: str) -> dict[str, float]:
    """Collect model-level fit statistics."""

    if hasattr(result, "bic_llf"):
        bic_value = getattr(result, "bic_llf")
    else:
        bic_value = getattr(result, "bic", np.nan)
    stats = {
        "aic": safe_float(getattr(result, "aic", np.nan)),
        "bic": safe_float(bic_value),
        "log_likelihood": safe_float(getattr(result, "llf", np.nan)),
        "r2": np.nan,
        "pseudo_r2": np.nan,
    }
    if family == "RT":
        stats["r2"] = safe_float(getattr(result, "rsquared", np.nan))
        if not np.isfinite(stats["r2"]):
            fitted = np.asarray(result.fittedvalues)
            y = np.asarray(data["log_rt"])
            sse = np.sum((y - fitted) ** 2)
            sst = np.sum((y - np.mean(y)) ** 2)
            stats["r2"] = np.nan if sst <= 1e-12 else float(1.0 - sse / sst)
    else:
        null_llf = safe_float(getattr(result, "llnull", np.nan))
        llf = stats["log_likelihood"]
        if np.isfinite(null_llf) and abs(null_llf) > 1e-12 and np.isfinite(llf):
            stats["pseudo_r2"] = float(1.0 - llf / null_llf)
    return stats


def extract_term_rows(
    result: Any,
    data: pd.DataFrame,
    run_name: str,
    family: str,
    model_name: str,
    model_type: str,
    n_factors: int,
    factor_label: str,
    formula: str,
    estimator: str,
    fallback_used: bool,
    delta_aic: float,
    notes: str,
) -> pd.DataFrame:
    """Convert one fitted model into a tidy term table."""

    params = result_series(result, "params")
    bse = result_series(result, "bse")
    pvalues = result_series(result, "pvalues")
    if hasattr(result, "tvalues"):
        statistic = result_series(result, "tvalues")
    else:
        statistic = result_series(result, "zvalues")
    ci = result_conf_int(result)
    stats = model_fit_stats(result, data, family)
    rows: list[dict[str, Any]] = []
    for term in params.index:
        rows.append(
            {
                "run_name": run_name,
                "model_family": family,
                "model_name": model_name,
                "model_type": model_type,
                "n_factors": n_factors,
                "factor": factor_label,
                "n_observations": int(getattr(result, "nobs", len(data))),
                "n_subjects": int(data["subject"].nunique()),
                "formula": formula,
                "estimator": estimator,
                "fallback_used": bool(fallback_used),
                "term": term,
                "estimate": safe_float(params.get(term, np.nan)),
                "std_error": safe_float(bse.get(term, np.nan)),
                "statistic": safe_float(statistic.get(term, np.nan)),
                "p_value": safe_float(pvalues.get(term, np.nan)),
                "conf_low": safe_float(ci.loc[term, 0]) if term in ci.index else np.nan,
                "conf_high": safe_float(ci.loc[term, 1]) if term in ci.index else np.nan,
                "aic": stats["aic"],
                "bic": stats["bic"],
                "delta_aic_vs_baseline": delta_aic,
                "log_likelihood": stats["log_likelihood"],
                "r2": stats["r2"],
                "pseudo_r2": stats["pseudo_r2"],
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def key_terms_for_model(model_name: str, factor_label: str, n_factors: int) -> tuple[str, str]:
    """Identify main and interaction terms for compact summaries."""

    if factor_label.startswith("factor_"):
        z = "z_" + factor_label
        return z, f"{z}:C(task_cat)"
    if model_name == "combined":
        key = "z_factor_02" if n_factors >= 2 else "z_factor_01"
        return key, f"{key}:C(task_cat)"
    return "", ""


def summarize_model_rows(rows: pd.DataFrame) -> dict[str, Any]:
    """Create one compact row for behavior_model_summary.csv."""

    first = rows.iloc[0]
    factor_label = str(first["factor"])
    key_term, interaction_prefix = key_terms_for_model(
        str(first["model_name"]),
        factor_label,
        int(first["n_factors"]),
    )
    key = rows[rows["term"].eq(key_term)] if key_term else pd.DataFrame()
    if key.empty and key_term:
        key = rows[rows["term"].astype(str).str.startswith(key_term + ":")]
    interaction = (
        rows[rows["term"].astype(str).str.startswith(interaction_prefix)]
        if interaction_prefix
        else pd.DataFrame()
    )
    return {
        "run_name": first["run_name"],
        "model_family": first["model_family"],
        "model_name": first["model_name"],
        "model_type": first["model_type"],
        "n_factors": first["n_factors"],
        "factor": first["factor"],
        "n_observations": first["n_observations"],
        "n_subjects": first["n_subjects"],
        "aic": first["aic"],
        "bic": first["bic"],
        "delta_aic_vs_baseline": first["delta_aic_vs_baseline"],
        "r2": first["r2"],
        "pseudo_r2": first["pseudo_r2"],
        "key_factor_term": key.iloc[0]["term"] if not key.empty else key_term,
        "key_factor_estimate": key.iloc[0]["estimate"] if not key.empty else np.nan,
        "key_factor_p": key.iloc[0]["p_value"] if not key.empty else np.nan,
        "interaction_with_task_estimate": interaction.iloc[0]["estimate"] if not interaction.empty else np.nan,
        "interaction_with_task_p": interaction.iloc[0]["p_value"] if not interaction.empty else np.nan,
        "estimator": first["estimator"],
        "fallback_used": first["fallback_used"],
        "notes": first["notes"],
    }


def fit_family_models(
    data: pd.DataFrame,
    family: str,
    n_factors: int,
    args: argparse.Namespace,
    fallback_messages: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit baseline, single-factor, and combined models for one family/k."""

    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    outcome = "log_rt" if family == "RT" else "accuracy"
    fit_func = fit_rt_model if family == "RT" else fit_accuracy_model
    model_specs: list[tuple[str, str, str]] = [
        ("baseline", "none", baseline_formula(outcome)),
    ]
    for idx, z_col in enumerate(z_factor_columns(n_factors), start=1):
        model_specs.append((f"single_factor_{idx:02d}", f"factor_{idx:02d}", single_factor_formula(outcome, z_col)))
    model_specs.append(("combined", "all", combined_formula(outcome, n_factors)))

    term_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    baseline_aic = np.nan

    for model_name, factor_label, formula in model_specs:
        try:
            result, estimator, fallback_used, notes = fit_func(formula, data, args.cluster_se_subject)
            if fallback_used or notes:
                fallback_messages.append(f"{family} {model_name} k={n_factors}: {notes or estimator}")
            if model_name == "baseline":
                baseline_aic = safe_float(getattr(result, "aic", np.nan))
            delta_aic = safe_float(getattr(result, "aic", np.nan)) - baseline_aic
            rows = extract_term_rows(
                result,
                data,
                args.run_name,
                family,
                model_name,
                args.model_type,
                n_factors,
                factor_label,
                formula,
                estimator,
                fallback_used,
                delta_aic,
                notes,
            )
            term_frames.append(rows)
            summary_rows.append(summarize_model_rows(rows))
        except Exception as exc:
            fallback_messages.append(f"{family} {model_name} k={n_factors} failed: {exc}")

    terms = pd.concat(term_frames, ignore_index=True) if term_frames else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    return terms, summary


def make_manifest(
    args: argparse.Namespace,
    paths: dict[str, Path],
    counts: dict[str, Any],
    fallback_messages: list[str],
) -> pd.DataFrame:
    """Create a run manifest for behavior models."""

    return pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "run_name": args.run_name,
                "factor_scores": str(resolve_path(args.factor_scores)),
                "metadata": str(resolve_path(args.metadata)),
                "out_dir": str(resolve_path(args.out_dir)),
                "fig_dir": str(resolve_path(args.fig_dir)),
                "model_type": args.model_type,
                "n_factors": args.n_factors,
                "include_k4_sensitivity": args.include_k4_sensitivity,
                "cluster_se_subject": args.cluster_se_subject,
                "filters_applied": json.dumps(counts["filters"]),
                "rows_before_filtering": counts["rows_before_filtering"],
                "rows_after_filtering": counts["rows_after_filtering"],
                "known_missing_run_note": KNOWN_MISSING_RUN,
                "fallback_warnings": " | ".join(fallback_messages),
                "outputs": json.dumps({key: str(value) for key, value in paths.items()}, sort_keys=True),
            }
        ]
    )


def plot_effects(summary: pd.DataFrame, family: str, path: Path) -> None:
    """Plot key factor estimates with 95% Wald intervals when available."""

    data = summary[
        summary["model_family"].eq(family)
        & summary["model_name"].astype(str).str.startswith("single_factor")
    ].copy()
    if data.empty:
        return
    data = data.sort_values(["n_factors", "factor"])
    labels = data["factor"] + "_k" + data["n_factors"].astype(str)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(np.arange(len(data)), data["key_factor_estimate"])
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.set_xticks(np.arange(len(data)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Standardized factor coefficient")
    ax.set_title(f"{family} factor effects")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_scores_by_task(scores: pd.DataFrame, n_factors: int, path: Path) -> None:
    """Boxplot factor scores by task for the primary k."""

    data = scores[pd.to_numeric(scores["n_factors"], errors="coerce").eq(n_factors)].copy()
    if data.empty:
        return
    fig, axes = plt.subplots(1, n_factors, figsize=(4 * n_factors, 4), sharey=False)
    if n_factors == 1:
        axes = [axes]
    tasks = list(data["task"].astype(str).dropna().unique())
    for idx, ax in enumerate(axes, start=1):
        factor_col = f"factor_{idx:02d}"
        values = [pd.to_numeric(data.loc[data["task"].astype(str).eq(task), factor_col], errors="coerce").dropna() for task in tasks]
        ax.boxplot(values, tick_labels=tasks, showfliers=False)
        ax.set_title(factor_col)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_factor2_rt_scatter(rt_data: pd.DataFrame, path: Path) -> None:
    """Scatterplot for the validation-highlighted Factor 2 RT signal."""

    if "z_factor_02" not in rt_data.columns or rt_data.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for task, group in rt_data.groupby("task", sort=False):
        ax.scatter(group["z_factor_02"], group["log_rt"], s=18, alpha=0.45, label=str(task))
    ax.set_xlabel("z_factor_02")
    ax.set_ylabel("log(response_time)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    out_dir = resolve_path(args.out_dir)
    fig_dir = resolve_path(args.fig_dir)
    paths = output_paths(out_dir, fig_dir, args.run_name)
    ensure_outputs(paths, args.overwrite)

    scores, metadata, counts, _filters = load_and_prepare_scores(args)
    k_values = [args.n_factors]
    if args.include_k4_sensitivity and 4 not in k_values:
        k_values.append(4)

    rt_frames: list[pd.DataFrame] = []
    accuracy_frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    fallback_messages: list[str] = []
    primary_rt_data = pd.DataFrame()

    for k in k_values:
        required = factor_columns(k)
        missing = [column for column in required if column not in scores.columns]
        if missing:
            fallback_messages.append(f"Skipping k={k}; missing factor score columns: {missing}")
            continue

        rt_data = prepare_rt_dataset(scores, k)
        accuracy_data = prepare_accuracy_dataset(scores, k)
        if k == args.n_factors:
            primary_rt_data = rt_data.copy()

        rt_terms, rt_summary = fit_family_models(rt_data, "RT", k, args, fallback_messages)
        acc_terms, acc_summary = fit_family_models(accuracy_data, "Accuracy", k, args, fallback_messages)
        if not rt_terms.empty:
            rt_frames.append(rt_terms)
        if not acc_terms.empty:
            accuracy_frames.append(acc_terms)
        if not rt_summary.empty:
            summary_frames.append(rt_summary)
        if not acc_summary.empty:
            summary_frames.append(acc_summary)

    rt_output = pd.concat(rt_frames, ignore_index=True) if rt_frames else pd.DataFrame()
    accuracy_output = pd.concat(accuracy_frames, ignore_index=True) if accuracy_frames else pd.DataFrame()
    summary_output = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()

    rt_output.to_csv(paths["rt_models"], index=False)
    accuracy_output.to_csv(paths["accuracy_models"], index=False)
    summary_output.to_csv(paths["summary"], index=False)
    manifest = make_manifest(args, paths, counts, fallback_messages)
    manifest.to_csv(paths["manifest"], index=False)

    plot_effects(summary_output, "RT", paths["rt_effects"])
    plot_effects(summary_output, "Accuracy", paths["accuracy_effects"])
    plot_scores_by_task(scores, args.n_factors, paths["scores_by_task"])
    plot_factor2_rt_scatter(primary_rt_data, paths["factor2_scatter"])

    print(f"Run name: {args.run_name}")
    print(f"Model type: {args.model_type}")
    print(f"k values modeled: {k_values}")
    print(f"Rows after main filters: {counts['rows_after_filtering']}")
    print(f"Wrote RT models to {paths['rt_models']}")
    print(f"Wrote accuracy models to {paths['accuracy_models']}")
    print(f"Wrote summary to {paths['summary']}")
    print(f"Wrote manifest to {paths['manifest']}")
    print(f"Warnings/fallbacks: {len(fallback_messages)}")
    for message in fallback_messages:
        print(f"WARNING: {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
