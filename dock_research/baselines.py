"""Piloto tabular em rótulos maduros; nenhuma avaliação do teste final."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import psutil
import joblib
from lightgbm import LGBMClassifier, record_evaluation
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .protocol import Protocol, file_digest
from .tracking import TrackedRun, TrackingConfig, write_json


MODELS = {"prevalence": ("dummy", "without_history"),
          "logistic_official": ("logistic", "official"),
          "logistic_without_history": ("logistic", "without_history"),
          "lgbm_official": ("lgbm", "official"),
          "lgbm_without_history": ("lgbm", "without_history"),
          "lgbm_strong_label_free": ("lgbm", "strong_label_free")}


def metrics(y, probability):
    return {"average_precision": float(average_precision_score(y, probability)),
            "roc_auc": float(roc_auc_score(y, probability)),
            "brier": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, probability, labels=[0, 1]))}


def nested_entity_subset(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise ValueError("Fração de rótulos fora de (0,1].")
    entities = np.sort(frame.entity_id.unique())
    order = np.random.default_rng(seed).permutation(entities)
    selected = order[:max(1, int(np.ceil(fraction * len(order))))]
    return frame.loc[frame.entity_id.isin(selected)].copy()


def run_baselines(root: Path, frame: pd.DataFrame, feature_sets: dict,
                  manifest: dict, protocol: Protocol, *, seeds=(0, 1, 2),
                  fractions=(.05, .10, .25, 1.), n_estimators=120,
                  tracking: TrackingConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Configuração fixa, sem tuning ou early stopping neste piloto de EDA.

    Subamostragem por entidade é independente do target. Quando faltam classes,
    o run é marcado como inviável; nunca escolhemos outra semente para melhorá-lo.
    """
    tracking = tracking or TrackingConfig.from_environment()
    if not set(frame.corte.unique()).issubset(protocol.mature_cuts):
        raise ValueError("O piloto recebe somente targets maduros.")
    validation_cut = max(protocol.mature_cuts)
    train = frame.loc[frame.corte < validation_cut].copy()
    validation = frame.loc[frame.corte == validation_cut].copy()
    if train.empty or validation.y.nunique() < 2:
        raise ValueError("Treino/validação insuficientes para o piloto.")
    source_hashes = {name: file_digest(root / "dock_research" / name)
                     for name in ("protocol.py", "eda.py", "baselines.py", "tracking.py")}
    version = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "wandb")}
    input_table_digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()
    batch_config = {"seeds": list(seeds), "fractions": list(fractions), "n_estimators": n_estimators,
                    "dataset": manifest, "feature_sets": feature_sets, "source_hashes": source_hashes,
                    "versions": version, "validation_cut": validation_cut,
                    "input_table_sha256": input_table_digest,
                    "tracking_mode": tracking.mode, "tracking_entity": tracking.entity,
                    "tracking_project": tracking.project,
                    "scope": "development pilot, not final test", "hyperparameter_search": False}
    fingerprint = hashlib.sha256(json.dumps(batch_config, sort_keys=True).encode()).hexdigest()[:16]
    directory = root / "artifacts/baselines" / fingerprint
    if (directory / "complete.json").exists():
        return pd.read_csv(directory / "results.csv"), pd.read_parquet(directory / "predictions.parquet"), directory
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "batch_config.json", batch_config)
    results, predictions = [], []
    for seed in seeds:
        selection_seed = 1000 + seed
        for fraction in fractions:
            subset = nested_entity_subset(train, fraction, selection_seed)
            for name, (algorithm, feature_set) in MODELS.items():
                columns = feature_sets[feature_set]
                estimator_parameters = {
                    "dummy": {"strategy": "prior"},
                    "logistic": {"C": 1., "max_iter": 2000, "random_state": seed},
                    "lgbm": {"n_estimators": n_estimators, "learning_rate": .04,
                             "num_leaves": 15, "max_depth": -1, "min_child_samples": 30,
                             "reg_lambda": 5., "subsample": .85, "subsample_freq": 1,
                             "colsample_bytree": .9, "random_state": seed, "n_jobs": 4,
                             "deterministic": True, "verbosity": -1},
                }[algorithm]
                config = {"model": name, "architecture": algorithm, "objective": "supervised_binary_classification",
                          "pretraining": "none", "encoder_status": "not_implemented",
                          "hypothesis_id": "EDA-B1-baseline-and-label-budget",
                          "seed": seed, "model_seed": seed, "label_selection_seed": selection_seed,
                          "generator_seed": manifest["generator_seed"], "label_fraction": fraction,
                          "feature_set": feature_set, "feature_columns": columns, "dimension": len(columns),
                          "estimator_parameters": estimator_parameters,
                          "input_table_sha256": input_table_digest,
                          "scaler": "StandardScaler fitted on selected training rows" if algorithm == "logistic" else "none",
                          "n_train_labels": len(subset), "n_train_entities": int(subset.entity_id.nunique()),
                          "n_validation_labels": len(validation),
                          "n_total_labels_used": len(subset) + len(validation),
                          "train_positives": int(subset.y.sum()), "validation_positives": int(validation.y.sum()),
                          "train_cuts": sorted(train.corte.unique().tolist()), "validation_cut": validation_cut,
                          "decision": protocol.decision, "target_window": protocol.horizon,
                          "label_maturity_delay": protocol.confirmation_delay,
                          "historical_confirmed_fraud_feature": "fraudes_confirmadas" in columns,
                          "dataset_hashes": manifest["files"], "source_hashes": source_hashes,
                          "versions": version, "n_estimators": n_estimators if algorithm == "lgbm" else None,
                          "class_weight": None, "early_stopping": False, "test_evaluated": False}
                if subset.y.nunique() < 2 or subset.y.value_counts().min() < 5:
                    results.append({**config, "status": "insufficient_class_support"})
                    continue
                history = {}
                with TrackedRun(root, name=f"{name}-seed{seed}-labels{fraction:g}",
                                group=f"eda-baselines-{fingerprint}", job_type="baseline-development",
                                config=config, tracking=tracking) as run:
                    run_compute_start = time.perf_counter()
                    if algorithm == "dummy":
                        model = DummyClassifier(**estimator_parameters)
                    elif algorithm == "logistic":
                        model = make_pipeline(StandardScaler(), LogisticRegression(**estimator_parameters))
                    else:
                        model = LGBMClassifier(**estimator_parameters)
                    if algorithm == "lgbm":
                        fit_start = time.perf_counter()
                        model.fit(subset[columns], subset.y,
                                  eval_set=[(subset[columns], subset.y), (validation[columns], validation.y)],
                                  eval_names=["train", "validation"], eval_metric="binary_logloss",
                                  callbacks=[record_evaluation(history)])
                        duration = time.perf_counter() - fit_start
                        for iteration, (a, b) in enumerate(zip(history["train"]["binary_logloss"],
                                                              history["validation"]["binary_logloss"]), 1):
                            run.log({"optimization/iteration": iteration,
                                     "optimization/train_log_loss": a, "optimization/validation_log_loss": b})
                    else:
                        fit_start = time.perf_counter()
                        model.fit(subset[columns], subset.y)
                        duration = time.perf_counter() - fit_start
                    compute_and_curve_logging = time.perf_counter() - run_compute_start
                    probability = model.predict_proba(validation[columns])[:, 1]
                    measured = metrics(validation.y, probability)
                    summary = {**{f"validation/{k}": v for k, v in measured.items()},
                               "resources/fit_seconds": duration,
                               "resources/model_setup_fit_and_curve_logging_seconds": compute_and_curve_logging,
                               "resources/process_rss_mb_after_fit": psutil.Process().memory_info().rss / 2**20,
                               "label_efficiency/n_train_labels": len(subset),
                               "label_efficiency/n_total_labels_used": len(subset) + len(validation),
                               "label_efficiency/average_precision": measured["average_precision"]}
                    if algorithm == "lgbm":
                        summary["model/n_trees"] = model.n_estimators_
                        summary["model/n_leaf_values"] = sum(t["num_leaves"] for t in model.booster_.dump_model()["tree_info"])
                    elif algorithm == "logistic":
                        summary["model/n_coefficients_including_intercept"] = int(model[-1].coef_.size + model[-1].intercept_.size)
                    run.log(summary)
                    run.summary(summary)
                    pred = validation[["entity_id", "corte", "y"]].copy()
                    pred["probability"], pred["model"], pred["seed"] = probability, name, seed
                    pred["label_fraction"], pred["run_id"] = fraction, run.run_id
                    pred["split"] = "validation"
                    path = run.directory / "predictions.parquet"
                    pred.to_parquet(path, index=False)
                    pr_p, pr_r, _ = precision_recall_curve(validation.y, probability)
                    roc_fpr, roc_tpr, _ = roc_curve(validation.y, probability)
                    run.table("curves/precision_recall", pd.DataFrame({"recall": pr_r, "precision": pr_p}))
                    run.table("curves/roc", pd.DataFrame({"false_positive_rate": roc_fpr, "true_positive_rate": roc_tpr}))
                    if fraction == 1.:
                        run.table("validation/predictions", pred.drop(columns="run_id"))
                    write_json(run.directory / "training_curves.json", history)
                    model_path = run.directory / "model.joblib"
                    joblib.dump(model, model_path)
                    run.artifact(f"model-{run.run_id}", [model_path], kind="model",
                                 metadata={"algorithm": algorithm, "feature_columns": columns,
                                           "training_scope": "mature development labels only"})
                    run.artifact(f"baseline-{run.run_id}", [path, run.directory / "config.json",
                                 run.directory / "summary.json", run.directory / "training_curves.json"],
                                 kind="evaluation", metadata={"split": "validation", "test_evaluated": False})
                    results.append({"model": name, "seed": seed, "label_selection_seed": selection_seed,
                                    "label_fraction": fraction, "feature_set": feature_set, "dimension": len(columns),
                                    "n_train_labels": len(subset), "n_validation_labels": len(validation),
                                    "n_total_labels_used": len(subset) + len(validation),
                                    "train_positives": int(subset.y.sum()), "validation_cut": validation_cut,
                                    "status": "completed", **measured, "fit_seconds": duration, "run_id": run.run_id})
                    predictions.append(pred)
    result = pd.DataFrame(results)
    predicted = pd.concat(predictions, ignore_index=True)
    result.to_csv(directory / "results.csv", index=False)
    predicted.to_parquet(directory / "predictions.parquet", index=False)
    write_json(directory / "complete.json", {"completed_at": datetime.now(timezone.utc).isoformat(),
                                             "n_runs": len(result), "scope": "validation_only"})
    return result, predicted, directory


def paired_entity_bootstrap(predictions: pd.DataFrame, *, candidate: str, reference: str,
                            repeats: int = 500, seed: int = 2026) -> dict:
    frame = predictions.loc[predictions.label_fraction == 1.]
    a, b = frame.loc[frame.model == candidate], frame.loc[frame.model == reference]
    joined = a.merge(b, on=["entity_id", "corte", "seed"], suffixes=("_a", "_b"), validate="one_to_one")
    if joined.empty or not (joined.y_a == joined.y_b).all():
        raise ValueError("Predições não pareáveis.")
    matrices = [part.sort_values("entity_id") for _, part in joined.groupby("seed")]
    ids = matrices[0].entity_id.to_numpy()
    if any(not np.array_equal(part.entity_id, ids) for part in matrices):
        raise ValueError("As sementes precisam compartilhar as mesmas entidades de validação.")
    y = matrices[0].y_a.to_numpy()
    def difference(index):
        return float(np.mean([average_precision_score(y[index], p.probability_a.to_numpy()[index]) -
                              average_precision_score(y[index], p.probability_b.to_numpy()[index]) for p in matrices]))
    rng = np.random.default_rng(seed)
    distribution = []
    for _ in range(repeats):
        index = rng.integers(0, len(ids), len(ids))
        if len(np.unique(y[index])) == 2:
            distribution.append(difference(index))
    return {"candidate": candidate, "reference": reference, "delta_ap": difference(np.arange(len(ids))),
            "ci_low": float(np.quantile(distribution, .025)), "ci_high": float(np.quantile(distribution, .975)),
            "bootstrap_repeats": len(distribution), "n_entities": len(ids), "n_seeds": len(matrices),
            "interpretation": "Intervalo pareado por entidade, condicional a este dataset, corte e sementes; não mede transferência de domínio."}
