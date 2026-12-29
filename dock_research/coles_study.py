"""CoLES + native PTLS supervised-head study on the frozen RS01 protocol.

Existing A--G artefacts are read-only. This study writes to artifacts/coles-ptls-v1
and reuses the original entity/cut sampling, target maturation, tabular features,
logistic probe, and paired-bootstrap definitions.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryAveragePrecision
from torchmetrics import Metric

from ptls.data_load.padded_batch import PaddedBatch
from ptls.data_load.utils import collate_feature_dict
from ptls.frames.coles import CoLESModule, ColesDataset
from ptls.frames.coles.split_strategy import SampleSlices
from ptls.frames.supervised import SeqToTargetDataset, SequenceToTarget
from ptls.nn.trx_encoder import TrxEncoder
from ptls.nn.seq_encoder.containers import RnnSeqEncoder

from .baselines import metrics, nested_entity_subset
from .operations import atomic_json, exclusive_lock, now
from .protocol import Protocol, file_digest, load_development, mature_targets, snapshot_keys
from .tracking import json_value
from .tabular_features import FEATURE_COLS, features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/coles-ptls-v1"
SEEDS = (0, 1, 2)
FRACTIONS = (.10, .50, 1.00)
INPUTS = ("encoder", "tabular", "tabular_no_fraud")
REGIMES = ("random_probe", "random_supervised", "coles_probe", "coles_finetune")
EPOCHS = int(os.environ.get("COLES_EPOCHS", "8"))
PATIENCE = int(os.environ.get("COLES_PATIENCE", "3"))
BATCH = int(os.environ.get("COLES_BATCH", "64"))
COLES_EPOCHS = int(os.environ.get("COLES_SSL_EPOCHS", "15"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LR_GRID = {
    "random_probe": [(None, 1e-2), (None, 1e-3)],
    "random_supervised": [(None, 1e-3), (None, 3e-4)],
    "coles_probe": [(None, 1e-2), (None, 1e-3)],
    "coles_finetune": [(1e-4, 1e-3), (1e-5, 1e-3), (1e-4, 3e-4), (1e-5, 3e-4)],
}
C_GRID = (.01, .1, 1., 10.)


class FloatTargetAveragePrecision(Metric):
    """TorchMetrics AP accepting the float targets required by BCEWithLogitsLoss."""
    def __init__(self):
        super().__init__()
        self.metric = BinaryAveragePrecision()

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        self.metric.update(preds, target.long())

    def compute(self):
        return self.metric.compute()

    def reset(self):
        self.metric.reset()
        super().reset()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def atomic_torch_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def digest_state(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def encoder_split(events: pd.DataFrame, split_seed: int = 2026):
    ids = np.sort(events.entity_id.unique())
    order = np.random.default_rng(split_seed).permutation(ids)
    val = set(map(int, order[:max(1, len(ids) // 5)]))
    return set(map(int, ids)) - val, val


def prepare_ptls_data(events: pd.DataFrame, train_ids: set[int]):
    """Fit field vocabularies/scales only on the unlabeled SSL train entities."""
    e = events.loc[events.ts <= 180].sort_values(
        ["entity_id", "ts", "event_id"], kind="stable").copy()
    gap = e.groupby("entity_id", sort=False).ts.diff().fillna(0).clip(lower=0)
    raw = np.column_stack([
        np.log1p(e.valor.clip(lower=0).to_numpy(np.float32)),
        np.log1p(gap.to_numpy(np.float32)),
        e.ts.to_numpy(np.float32) / 180.0,
    ]).astype(np.float32)
    fit_mask = e.entity_id.isin(train_ids).to_numpy()
    mean, std = raw[fit_mask].mean(0), raw[fit_mask].std(0)
    std[std < 1e-6] = 1.0
    numeric = np.clip((raw - mean) / std, -8, 8).astype(np.float32)

    maps = {}
    for field in ("mcc", "merchant", "canal"):
        counts = e.loc[fit_mask, field].value_counts()
        if field == "merchant":
            values = sorted(map(int, counts[counts >= 5].index))
        else:
            values = sorted(map(int, counts.index))
        maps[field] = {value: i + 2 for i, value in enumerate(values)}  # PAD=0, UNK=1
    cats = np.column_stack([
        e.mcc.map(maps["mcc"]).fillna(1).to_numpy(np.int64),
        e.merchant.map(maps["merchant"]).fillna(1).to_numpy(np.int64),
        e.canal.map(maps["canal"]).fillna(1).to_numpy(np.int64),
    ])

    groups = {}
    for entity, idx in e.groupby("entity_id", sort=False).indices.items():
        idx = np.asarray(idx, dtype=np.int64)
        groups[int(entity)] = {
            "mcc": torch.as_tensor(cats[idx, 0], dtype=torch.long),
            "merchant": torch.as_tensor(cats[idx, 1], dtype=torch.long),
            "canal": torch.as_tensor(cats[idx, 2], dtype=torch.long),
            "amount": torch.as_tensor(numeric[idx, 0], dtype=torch.float32),
            "gap": torch.as_tensor(numeric[idx, 1], dtype=torch.float32),
            "day": torch.as_tensor(numeric[idx, 2], dtype=torch.float32),
            "event_time": torch.as_tensor(e.ts.to_numpy(np.float32)[idx], dtype=torch.float32),
        }
    meta = {"vocab": {k: len(v) + 2 for k, v in maps.items()},
            "numeric_mean": mean.tolist(), "numeric_std": std.tolist(),
            "merchant_min_count": 5, "context": 128, "embedding_dim": 128,
            "split_seed": 2026, "ssl_train_entities": len(train_ids),
            "ssl_validation_entities": len(set(groups) - train_ids)}
    return groups, meta


def make_encoder(meta: dict) -> RnnSeqEncoder:
    trx = TrxEncoder(
        embeddings={"mcc": {"in": meta["vocab"]["mcc"], "out": 16},
                    "merchant": {"in": meta["vocab"]["merchant"], "out": 24},
                    "canal": {"in": meta["vocab"]["canal"], "out": 8}},
        numeric_values={"amount": "identity", "gap": "identity", "day": "identity"},
        use_batch_norm=False, linear_projection_size=128)
    return RnnSeqEncoder(trx_encoder=trx, hidden_size=128, type="gru", num_layers=1,
                         is_reduce_sequence=True, reducer="last_step")


def history_record(groups: dict, entity: int, cutoff: float | None = None) -> dict:
    src = groups[int(entity)]
    n = len(src["event_time"])
    if cutoff is not None:
        n = int(torch.searchsorted(src["event_time"], torch.tensor(float(cutoff))).item())
    start = max(0, n - 128)
    if n == 0:
        # The RS01 generator has an event by all eligible cutoffs; keep this guard explicit.
        n, start = 1, 0
    return {key: value[start:n] for key, value in src.items()}


def supervised_records(groups: dict, rows: pd.DataFrame, tab: np.ndarray | None = None):
    records = []
    for j, row in enumerate(rows.itertuples(index=False)):
        record = history_record(groups, int(row.entity_id), float(row.corte))
        if tab is not None:
            record["target_tabular"] = torch.as_tensor(tab[j], dtype=torch.float32)
        else:
            record["target_tabular"] = torch.empty(0, dtype=torch.float32)
        if hasattr(row, "y"):
            record["target_y"] = torch.tensor(float(row.y), dtype=torch.float32)
        records.append(record)
    return records


class FeatureAdapter(torch.nn.Module):
    """PTLS sequence encoder plus fixed train-fold standardization and optional tabular input."""
    def __init__(self, encoder, input_kind: str, z_mean, z_std, tab_mean, tab_std):
        super().__init__()
        self.encoder = encoder
        self.input_kind = input_kind
        self.register_buffer("z_mean", torch.as_tensor(z_mean, dtype=torch.float32))
        self.register_buffer("z_std", torch.as_tensor(z_std, dtype=torch.float32))
        self.register_buffer("tab_mean", torch.as_tensor(tab_mean, dtype=torch.float32))
        self.register_buffer("tab_std", torch.as_tensor(tab_std, dtype=torch.float32))

    def forward(self, batch: PaddedBatch):
        payload = batch.payload
        sequence_payload = {k: payload[k] for k in
                            ("mcc", "merchant", "canal", "amount", "gap", "day", "event_time")}
        z = self.encoder(PaddedBatch(sequence_payload, batch.seq_lens))
        z = (z - self.z_mean) / self.z_std
        if self.input_kind == "encoder":
            return z
        tab = (payload["target_tabular"] - self.tab_mean) / self.tab_std
        return torch.cat([z, tab], dim=-1)


def scaler_stats(array: np.ndarray):
    mean = array.mean(0).astype(np.float32)
    std = array.std(0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def records_loader(records, *, shuffle=False, seed=0):
    dataset = SeqToTargetDataset(records, target_col_name="target_y", target_dtype=torch.float32)
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=0,
                      collate_fn=dataset.collate_fn, generator=generator)


def no_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


class ProgressHook(Callback):
    def __init__(self, path: Path, job: str, stage: str, epochs: int):
        self.path, self.job, self.stage, self.epochs = path, job, stage, int(epochs)

    def _write(self, trainer, phase):
        state = {}
        if self.path.exists():
            try:
                state = json.loads(self.path.read_text())
            except (OSError, json.JSONDecodeError):
                state = {}
        metrics_now = {}
        for key, value in trainer.callback_metrics.items():
            try:
                metrics_now[key] = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
            except (TypeError, ValueError):
                continue
        state.update({"status": "running", "job": self.job, "stage": self.stage,
                      "phase": phase, "epoch": int(trainer.current_epoch) + 1,
                      "epochs": self.epochs, "metrics": metrics_now, "updated_at": now()})
        atomic_json(self.path, state)

    def on_train_epoch_end(self, trainer, module):
        self._write(trainer, "train")

    def on_validation_epoch_end(self, trainer, module):
        self._write(trainer, "validation")


def build_target_module(encoder, input_kind, z_stats, tab_stats, head_lr,
                        encoder_lr=None):
    adapter = FeatureAdapter(encoder, input_kind, *z_stats, *tab_stats)
    dim = 128 + (len(tab_stats[0]) if input_kind != "encoder" else 0)
    head = torch.nn.Sequential(torch.nn.Linear(dim, 1), torch.nn.Flatten(start_dim=0))
    pretrained_lr = "freeze" if encoder_lr == "freeze" else encoder_lr
    return SequenceToTarget(
        seq_encoder=adapter, head=head,
        loss=torch.nn.BCEWithLogitsLoss(),
        metric_list={"average_precision": FloatTargetAveragePrecision()},
        optimizer_partial=partial(torch.optim.AdamW, lr=float(head_lr), weight_decay=1e-4),
        lr_scheduler_partial=no_scheduler, pretrained_lr=pretrained_lr,
    )


def trainer_for(seed, max_epochs, callbacks, folder, *, validation=True):
    return pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=int(max_epochs), deterministic=True, logger=False,
        enable_checkpointing=bool(callbacks), enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0,
        check_val_every_n_epoch=1,
        callbacks=callbacks, default_root_dir=str(folder),
        log_every_n_steps=50,
    )


def fit_native(module, train_loader, val_loader, seed, folder, max_epochs, *, monitor=True,
               status_path: Path | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    callbacks = []
    checkpoint = None
    if monitor:
        checkpoint = ModelCheckpoint(dirpath=folder / "ckpt", filename="best-{epoch:02d}",
                                     auto_insert_metric_name=False,
                                     monitor="valid/average_precision", mode="max", save_top_k=1)
        callbacks = [checkpoint, EarlyStopping(monitor="valid/average_precision", mode="max",
                                               patience=PATIENCE, min_delta=1e-5)]
    if status_path is not None:
        callbacks.append(ProgressHook(status_path, folder.name,
                                      "supervised-tune" if monitor else "supervised-refit", max_epochs))
    trainer = trainer_for(seed, max_epochs, callbacks, folder, validation=monitor)
    if monitor:
        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
        if checkpoint.best_model_path:
            saved = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
            module.load_state_dict(saved["state_dict"])
        checkpoint_stem = Path(checkpoint.best_model_path).stem
        best_epoch = min(max(1, int(checkpoint_stem.rsplit("-", 1)[-1]) + 1), int(max_epochs))
        best_ap = float(checkpoint.best_model_score.detach().cpu()) if checkpoint.best_model_score is not None else np.nan
    else:
        trainer.fit(module, train_dataloaders=train_loader)
        best_epoch, best_ap = int(max_epochs), np.nan
    return trainer, best_epoch, best_ap


def predict_native(module, loader):
    module.eval()
    module.to(DEVICE)
    scores, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = module(x.to(DEVICE))
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def feature_frame(events, history, keys):
    return features(events, history, keys).sort_values(["entity_id", "corte"]).reset_index(drop=True)


def tabular_array(frame):
    return frame[FEATURE_COLS].to_numpy(np.float32), frame[[c for c in FEATURE_COLS if c != "fraudes_confirmadas"]].to_numpy(np.float32)


def create_encoder(base_state, meta, seed):
    seed_everything(seed)
    encoder = make_encoder(meta)
    encoder.load_state_dict(base_state)
    return encoder


def pretrain_coles(groups, meta, train_ids, val_ids, seed, output: Path):
    ssl_file = output / "checkpoints" / f"coles-s{seed}.pt"
    random_file = output / "checkpoints" / f"random-s{seed}.pt"
    if ssl_file.exists() and random_file.exists():
        return torch.load(ssl_file, map_location="cpu", weights_only=False), torch.load(
            random_file, map_location="cpu", weights_only=False)
    seed_everything(seed)
    random_encoder = make_encoder(meta)
    random_state = {k: v.detach().cpu().clone() for k, v in random_encoder.state_dict().items()}
    random_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(random_file, {"state_dict": random_state, "seed": seed, "metadata": meta})

    train_records = [history_record(groups, entity) for entity in sorted(train_ids)]
    val_records = [history_record(groups, entity) for entity in sorted(val_ids)]
    splitter_train = SampleSlices(split_count=5, cnt_min=2, cnt_max=128,
                                  short_seq_crop_rate=.8, is_sorted=True)
    splitter_val = SampleSlices(split_count=5, cnt_min=2, cnt_max=128,
                                short_seq_crop_rate=.8, is_sorted=True)
    train_ds = ColesDataset(train_records, splitter=splitter_train, col_time="event_time")
    val_ds = ColesDataset(val_records, splitter=splitter_val, col_time="event_time")
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          collate_fn=ColesDataset.collate_fn, num_workers=0,
                          generator=torch.Generator().manual_seed(seed))
    val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                        collate_fn=ColesDataset.collate_fn, num_workers=0)
    encoder = create_encoder(random_state, meta, seed)
    module = CoLESModule(
        seq_encoder=encoder,
        optimizer_partial=partial(torch.optim.AdamW, lr=1e-3, weight_decay=1e-5),
        lr_scheduler_partial=no_scheduler,
    )
    run_dir = output / "pretrain" / f"seed-{seed}"
    checkpoint = ModelCheckpoint(dirpath=run_dir / "ckpt", filename="best-{epoch:02d}",
                                 auto_insert_metric_name=False,
                                 monitor="valid/recall_top_k", mode="max", save_top_k=1)
    early = EarlyStopping(monitor="valid/recall_top_k", mode="max", patience=4, min_delta=1e-4)
    progress = ProgressHook(output / "progress.json", f"coles-ssl-s{seed}", "coles-pretrain", COLES_EPOCHS)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=COLES_EPOCHS, deterministic=True, logger=False,
        enable_checkpointing=True, enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, callbacks=[checkpoint, early, progress],
        default_root_dir=str(run_dir), log_every_n_steps=50,
    )
    started = time.perf_counter()
    trainer.fit(module, train_dataloaders=train_dl, val_dataloaders=val_dl)
    if checkpoint.best_model_path:
        best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
        module.load_state_dict(best["state_dict"])
    state = {k: v.detach().cpu().clone() for k, v in module.seq_encoder.state_dict().items()}
    payload = {"state_dict": state, "seed": seed, "metadata": meta,
               "ptls_version": "0.6.0", "objective": "official PTLS CoLESModule/ContrastiveLoss",
               "best_validation_recall_top_k": float(checkpoint.best_model_score.detach().cpu()),
               "best_epoch": int(Path(checkpoint.best_model_path).stem.rsplit("-", 1)[-1]) + 1,
               "fit_seconds": time.perf_counter() - started,
               "state_sha256": digest_state(state)}
    atomic_torch_save(ssl_file, payload)
    atomic_json(run_dir / "pretrain.json", {k: v for k, v in payload.items() if k != "state_dict"})
    del trainer, module, encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload, torch.load(random_file, map_location="cpu", weights_only=False)


def encode_all(groups, meta, state, keys, seed, name):
    cache = OUT / "embeddings" / f"{name}-s{seed}.npz"
    if cache.exists():
        data = np.load(cache)
        if np.array_equal(data["entity_id"], keys.entity_id) and np.array_equal(data["corte"], keys.corte):
            return data["Z"]
    encoder = create_encoder(state["state_dict"], meta, seed).to(DEVICE).eval()
    out = []
    for start in range(0, len(keys), BATCH):
        chunk = keys.iloc[start:start + BATCH]
        recs = [history_record(groups, int(row.entity_id), float(row.corte))
                for row in chunk.itertuples(index=False)]
        batch = collate_feature_dict(recs).to(DEVICE)
        with torch.no_grad():
            out.append(encoder(batch).detach().cpu().numpy().astype(np.float32))
    z = np.concatenate(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, Z=z, entity_id=keys.entity_id.to_numpy(), corte=keys.corte.to_numpy())
    os.replace(tmp, cache)
    return z


def train_id(seed, fraction, regime, input_kind):
    return f"{regime}-{input_kind}-s{seed}-f{fraction:g}"


def train_config(regime, input_kind):
    if regime.endswith("probe"):
        return "freeze"
    if regime == "coles_finetune":
        return "finetune"
    return "supervised"


def tune_and_refit(groups, meta, base_state, frame, tab_full, tab_nofraud,
                   fraction, seed, regime, input_kind, output, recipe=None):
    output = Path(output).resolve()
    started = time.perf_counter()
    jid = train_id(seed, fraction, regime, input_kind)
    folder = output / "supervised" / jid
    done = folder / "complete.json"
    if done.exists():
        return json.loads(done.read_text())
    train_frame = frame.loc[frame.corte.isin([60, 90])].copy()
    val_frame = frame.loc[frame.corte == 120].copy()
    train_subset = nested_entity_subset(train_frame, fraction, 1000 + seed)
    refit = nested_entity_subset(frame, fraction, 1000 + seed)
    feat = tab_full if input_kind == "tabular" else tab_nofraud if input_kind == "tabular_no_fraud" else None
    z_cache = encode_all(groups, meta, base_state, frame[["entity_id", "corte"]], seed,
                         "coles" if regime.startswith("coles") else "random")
    key_to_z = {(int(e), int(c)): z for (e, c), z in zip(
        zip(frame.entity_id, frame.corte), z_cache)}
    z_train = np.stack([key_to_z[(int(r.entity_id), int(r.corte))] for r in train_subset.itertuples()])
    z_refit = np.stack([key_to_z[(int(r.entity_id), int(r.corte))] for r in refit.itertuples()])
    tab_train = tab_refit = None
    if feat is not None:
        flookup = {(int(e), int(c)): x for (e, c), x in zip(zip(frame.entity_id, frame.corte), feat)}
        tab_train = np.stack([flookup[(int(r.entity_id), int(r.corte))] for r in train_subset.itertuples()])
        tab_refit = np.stack([flookup[(int(r.entity_id), int(r.corte))] for r in refit.itertuples()])
    z_stats = scaler_stats(z_train)
    tab_stats = scaler_stats(tab_train) if tab_train is not None else (np.zeros(0, np.float32), np.ones(0, np.float32))
    train_records = supervised_records(groups, train_subset, tab_train)
    val_tab = None
    if feat is not None:
        flookup = {(int(e), int(c)): x for (e, c), x in zip(zip(frame.entity_id, frame.corte), feat)}
        val_tab = np.stack([flookup[(int(r.entity_id), int(r.corte))] for r in val_frame.itertuples()])
    val_records = supervised_records(groups, val_frame, val_tab)
    val_loader = records_loader(val_records, shuffle=False)
    if recipe is None:
        candidates = []
        for trial_i, (enc_lr, head_lr) in enumerate(LR_GRID[regime]):
            seed_everything(seed + 10_000 * trial_i + int(fraction * 1000))
            encoder = create_encoder(base_state["state_dict"], meta, seed)
            model = build_target_module(encoder, input_kind, z_stats, tab_stats, head_lr,
                                        encoder_lr=enc_lr if enc_lr is not None else
                                        ("freeze" if regime.endswith("probe") else None))
            train_loader = records_loader(train_records, shuffle=True,
                                          seed=seed + trial_i + int(fraction * 10_000))
            trial_dir = folder / f"trial-{trial_i}"
            _, best_epoch, best_ap = fit_native(model, train_loader, val_loader, seed,
                                               trial_dir, EPOCHS, monitor=True,
                                               status_path=output / "progress.json")
            candidates.append({"encoder_lr": enc_lr, "head_lr": head_lr,
                               "best_epoch": best_epoch, "validation_ap": best_ap,
                               "trial": trial_i})
            del model, encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        chosen = max(candidates, key=lambda c: (c["validation_ap"], -(c["encoder_lr"] or 0), -c["head_lr"]))
    else:
        candidates = recipe["candidates"]
        chosen = recipe["selected"]
    z_stats_final = scaler_stats(z_refit)
    tab_stats_final = scaler_stats(tab_refit) if tab_refit is not None else tab_stats
    final_records = supervised_records(groups, refit, tab_refit)
    final_loader = records_loader(final_records, shuffle=True, seed=seed + 90_000 + int(fraction * 1000))
    encoder = create_encoder(base_state["state_dict"], meta, seed)
    initial_encoder_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    final_encoder_lr = chosen["encoder_lr"] if regime == "coles_finetune" else (
        None if regime == "random_supervised" else "freeze")
    final_model = build_target_module(encoder, input_kind, z_stats_final, tab_stats_final,
                                      chosen["head_lr"], encoder_lr=final_encoder_lr)
    final_head_initial = {k: v.detach().cpu().clone() for k, v in final_model.head.state_dict().items()}
    fit_native(final_model, final_loader, None, seed, folder / "refit",
               chosen["best_epoch"], monitor=False, status_path=output / "progress.json")
    final_encoder_state = {k: v.detach().cpu().clone() for k, v in final_model.seq_encoder.encoder.state_dict().items()}
    final_head_state = {k: v.detach().cpu().clone() for k, v in final_model.head.state_dict().items()}
    encoder_delta = sum(float((final_encoder_state[k] - initial_encoder_state[k]).norm())
                        for k in initial_encoder_state)
    head_delta = sum(float((final_head_state[k] - final_head_initial[k]).norm())
                     for k in final_head_state)
    frozen = regime.endswith("probe")
    frozen_ok = not frozen or all(torch.equal(final_encoder_state[k], initial_encoder_state[k])
                                  for k in initial_encoder_state)
    updated_ok = frozen or (encoder_delta > 0 and head_delta > 0)
    if not frozen_ok or not updated_ok:
        raise AssertionError(f"PTLS encoder-update contract failed for {jid}: "
                             f"frozen={frozen_ok}, encoder_delta={encoder_delta}, head_delta={head_delta}")
    checkpoint_path = folder / "refit.pt"
    atomic_torch_save(checkpoint_path, {
        "state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
        "seed": seed, "regime": regime, "input_kind": input_kind,
        "chosen": chosen, "z_mean": z_stats_final[0], "z_std": z_stats_final[1],
        "tab_mean": tab_stats_final[0], "tab_std": tab_stats_final[1],
        "base_encoder_sha256": digest_state(base_state["state_dict"]),
    })
    result = {"id": jid, "regime": regime, "input": input_kind,
              "seed": seed, "fraction": fraction, "status": "completed",
              "n_train_tune": len(train_subset), "n_refit": len(refit),
              "selected": chosen, "candidates": candidates,
              "encoder_frozen": frozen, "encoder_weight_delta_l2": encoder_delta,
              "head_weight_delta_l2": head_delta,
              "fit_seconds": time.perf_counter() - started,
              "encoder_update_verified": bool(frozen_ok and updated_ok),
              "base_encoder_sha256": digest_state(base_state["state_dict"]),
              "refit_checkpoint": str(checkpoint_path.relative_to(ROOT)),
              "ptls_version": "0.6.0"}
    atomic_json(folder / "candidates.json", candidates)
    atomic_json(done, result)
    del final_model, encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def native_test_score(groups, meta, result, base_state, frame, tab, fraction, seed, output):
    state = torch.load(ROOT / result["refit_checkpoint"], map_location="cpu", weights_only=False)
    test_records = supervised_records(groups, frame, tab)
    test_loader = records_loader(test_records, shuffle=False)
    encoder = create_encoder(base_state["state_dict"], meta, seed)
    model = build_target_module(encoder, result["input"],
                                (np.asarray(state["z_mean"]), np.asarray(state["z_std"])),
                                (np.asarray(state["tab_mean"]), np.asarray(state["tab_std"])),
                                result["selected"]["head_lr"],
                                encoder_lr=("freeze" if result["regime"].endswith("probe") else
                                            result["selected"]["encoder_lr"]))
    model.load_state_dict(state["state_dict"])
    y, p = predict_native(model, test_loader)
    path = output / "predictions" / f"{result['id']}-test.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, y=y, probability=p, entity_id=frame.entity_id.to_numpy(),
                        corte=frame.corte.to_numpy())
    return {**metrics(y, p), "split": "test", "prediction_path": str(path.relative_to(ROOT))}


def fit_logistic_reference(z, tab_full, tab_nofraud, frame, fraction, seed,
                           encoder_kind, input_kind, output):
    train_frame = frame.loc[frame.corte.isin([60, 90])]
    val_frame = frame.loc[frame.corte == 120]
    subset = nested_entity_subset(train_frame, fraction, 1000 + seed)
    refit = nested_entity_subset(frame, fraction, 1000 + seed)
    arrays = {"encoder": z, "tabular": np.c_[z, tab_full],
              "tabular_no_fraud": np.c_[z, tab_nofraud]}
    val_idx = val_frame.index.to_numpy()
    train_idx = subset.index.to_numpy()
    refit_idx = refit.index.to_numpy()
    candidates = []
    for c in C_GRID:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000,
                                                                     random_state=seed, solver="lbfgs"))
        model.fit(arrays[input_kind][train_idx], subset.y)
        p = model.predict_proba(arrays[input_kind][val_idx])[:, 1]
        candidates.append({"C": c, "validation_ap": float(metrics(val_frame.y, p)["average_precision"])})
    chosen = max(candidates, key=lambda r: (r["validation_ap"], -r["C"]))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=chosen["C"], max_iter=3000,
                                                                 random_state=seed, solver="lbfgs"))
    model.fit(arrays[input_kind][refit_idx], refit.y)
    jid = f"{encoder_kind}_logistic_probe-{input_kind}-s{seed}-f{fraction:g}"
    folder = output / "supervised" / jid
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "refit.joblib")
    return {"id": jid, "regime": f"{encoder_kind}_logistic_probe", "input": input_kind, "seed": seed,
            "fraction": fraction, "n_train_tune": len(subset), "n_refit": len(refit),
            "selected": chosen, "candidates": candidates, "status": "completed",
            "refit_checkpoint": str((folder / "refit.joblib").relative_to(ROOT))}


def paired_bootstrap(predictions, candidate, reference, *, repeats=500, seed=2026):
    a, b = predictions[candidate], predictions[reference]
    if not np.array_equal(a["entity_id"], b["entity_id"]) or not np.array_equal(a["y"], b["y"]):
        raise ValueError("Predições não pareadas por entidade.")
    seeds = sorted(a["seed"].unique())
    per_seed = []
    for s in seeds:
        pa = a.loc[a.seed == s].sort_values("entity_id")
        pb = b.loc[b.seed == s].sort_values("entity_id")
        per_seed.append(float(average_precision_fast(pa.y.to_numpy(), pa.probability.to_numpy()) -
                               average_precision_fast(pb.y.to_numpy(), pb.probability.to_numpy())))
    y = a.loc[a.seed == seeds[0]].sort_values("entity_id").y.to_numpy()
    p_a = [a.loc[a.seed == s].sort_values("entity_id").probability.to_numpy() for s in seeds]
    p_b = [b.loc[b.seed == s].sort_values("entity_id").probability.to_numpy() for s in seeds]
    rng = np.random.default_rng(seed)
    dist = []
    for _ in range(repeats):
        ix = rng.integers(0, len(y), len(y))
        dist.append(float(np.mean([average_precision_fast(y[ix], x[ix]) -
                                   average_precision_fast(y[ix], z[ix])
                                   for x, z in zip(p_a, p_b)])))
    return {"candidate": candidate, "reference": reference,
            "delta_ap": float(np.mean(per_seed)), "seed_deltas": per_seed,
            "ci95": [float(np.quantile(dist, .025)), float(np.quantile(dist, .975))],
            "bootstrap_replicates": repeats}


def average_precision_fast(y: np.ndarray, probability: np.ndarray) -> float:
    """Exact non-interpolated AP, using only NumPy (bootstrap hot path)."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    sorted_p, sorted_y = p[order], y[order]
    # AP integrates precision at each distinct score threshold; ties form one group.
    ends = np.r_[np.flatnonzero(np.diff(sorted_p)), len(sorted_p) - 1]
    cumulative_tp = np.cumsum(sorted_y, dtype=np.int64)[ends]
    cumulative_n = ends + 1
    precision = cumulative_tp / cumulative_n
    recall_increment = np.diff(np.r_[0, cumulative_tp]) / positives
    return float(np.sum(precision * recall_increment))


def publish_summary(results: list[dict], output: Path, extra: dict):
    rows = []
    preds = {}
    for result in results:
        path = result.get("test", {}).get("prediction_path") or result.get("test", {}).get("probability_path")
        if not path:
            continue
        pred = np.load(ROOT / path)
        group = (result["regime"], result["input"], float(result["fraction"]))
        frame = pd.DataFrame({"entity_id": pred["entity_id"], "corte": pred["corte"],
                              "y": pred["y"], "probability": pred["probability"],
                              "seed": result["seed"], "regime": result["regime"],
                              "input": result["input"], "fraction": result["fraction"]})
        rows.append(frame)
        preds.setdefault(group, []).append(frame)
    all_preds = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not all_preds.empty:
        all_preds.to_parquet(output / "predictions.parquet", index=False)
        all_preds.to_csv(output / "predictions.csv", index=False)
    groups = []
    for (regime, input_kind, fraction), g in all_preds.groupby(["regime", "input", "fraction"]):
        seed_metrics = []
        for seed, part in g.groupby("seed"):
            seed_metrics.append({"seed": int(seed), **metrics(part.y.to_numpy(), part.probability.to_numpy())})
        matching = [r for r in results if r["regime"] == regime and r["input"] == input_kind
                    and float(r["fraction"]) == float(fraction)]
        groups.append({"regime": regime, "input": input_kind, "fraction": float(fraction),
                       "n_seeds": len(seed_metrics), "n_test": int(g.loc[g.seed == min(g.seed), "entity_id"].nunique()),
                       "average_precision": {"mean": float(np.mean([r["average_precision"] for r in seed_metrics])),
                                                   "sd": float(np.std([r["average_precision"] for r in seed_metrics], ddof=1)),
                                                   "seed_values": [r["average_precision"] for r in seed_metrics]},
                       "validation_ap_mean": float(np.nanmean([r["selected"].get("validation_ap", np.nan) for r in matching])),
                       "selected_epochs_mean": float(np.nanmean([r["selected"].get("best_epoch", np.nan) for r in matching])),
                       "encoder_update_verified": all(bool(r.get("encoder_update_verified", True)) for r in matching),
                       "encoder_weight_delta_l2_mean": float(np.mean([r.get("encoder_weight_delta_l2", 0.) for r in matching])),
                       "fit_seconds_mean": float(np.mean([r.get("fit_seconds", 0.) for r in matching])),
                       "seeds": seed_metrics})
    comparisons = []
    for fraction in FRACTIONS:
        for input_kind in INPUTS:
            pairs = [
                ("coles_probe", "random_probe", "pretraining_gain"),
                ("coles_finetune", "coles_probe", "finetuning_gain"),
                ("random_supervised", "random_probe", "label_training_gain"),
            ]
            for cand, ref, kind in pairs:
                a = all_preds.loc[(all_preds.regime == cand) & (all_preds.input == input_kind) & (all_preds.fraction == fraction)]
                b = all_preds.loc[(all_preds.regime == ref) & (all_preds.input == input_kind) & (all_preds.fraction == fraction)]
                if not a.empty and not b.empty:
                    comparisons.append({"fraction": fraction, "input": input_kind, "kind": kind,
                                        **paired_bootstrap({"a": a, "b": b}, "a", "b",
                                                           seed=2026 + int(fraction * 1000))})
        for regime in REGIMES:
            base = all_preds.loc[(all_preds.regime == regime) & (all_preds.input == "encoder") & (all_preds.fraction == fraction)]
            for input_kind in ("tabular", "tabular_no_fraud"):
                cand = all_preds.loc[(all_preds.regime == regime) & (all_preds.input == input_kind) & (all_preds.fraction == fraction)]
                if not base.empty and not cand.empty:
                    comparisons.append({"fraction": fraction, "input": input_kind,
                                        "kind": "tabular_addition_gain", "regime": regime,
                                        **paired_bootstrap({"a": cand, "b": base}, "a", "b",
                                                           seed=3026 + int(fraction * 1000))})
        # Compare every hybrid against the matching existing A/F tabular arm on identical test rows.
        for regime in (*REGIMES, "random_logistic_probe", "coles_logistic_probe"):
            for input_kind, baseline_model in (("tabular", "A_tabular"), ("tabular_no_fraud", "F_no_history")):
                candidate = all_preds.loc[(all_preds.regime == regime) &
                                          (all_preds.input == input_kind) &
                                          (all_preds.fraction == fraction)].copy()
                baseline_parts = []
                for seed_value in SEEDS:
                    baseline_path = ROOT / "artifacts/experiments/probes" / \
                        f"probe-{baseline_model}-s{seed_value}-f{fraction:g}" / "test_predictions.parquet"
                    if not baseline_path.exists():
                        baseline_parts = []
                        break
                    bp = pd.read_parquet(baseline_path)
                    baseline_parts.append(pd.DataFrame({
                        "entity_id": bp.entity_id.to_numpy(), "corte": bp.corte.to_numpy(),
                        "y": bp.y.to_numpy(), "probability": bp.probability.to_numpy(),
                        "seed": seed_value,
                    }))
                if not candidate.empty and len(baseline_parts) == len(SEEDS):
                    baseline = pd.concat(baseline_parts, ignore_index=True)
                    comparisons.append({"fraction": fraction, "input": input_kind,
                                        "kind": "incremental_representation_over_tabular",
                                        "regime": regime, "reference_model": baseline_model,
                                        **paired_bootstrap({"a": candidate, "b": baseline}, "a", "b",
                                                           seed=4026 + int(fraction * 1000))})
        for input_kind in INPUTS:
            for coles_mode, logit_mode in (("coles_probe", "coles_logistic_probe"),
                                           ("random_probe", "random_logistic_probe")):
                candidate = all_preds.loc[(all_preds.regime == coles_mode) &
                                          (all_preds.input == input_kind) &
                                          (all_preds.fraction == fraction)]
                reference = all_preds.loc[(all_preds.regime == logit_mode) &
                                          (all_preds.input == input_kind) &
                                          (all_preds.fraction == fraction)]
                if not candidate.empty and not reference.empty:
                    comparisons.append({"fraction": fraction, "input": input_kind,
                                        "kind": "linear_head_implementation", "regime": coles_mode,
                                        **paired_bootstrap({"a": candidate, "b": reference}, "a", "b",
                                                           seed=5026 + int(fraction * 1000))})
    payload = {"ready": True, "study_id": "coles-ptls-v1", "updated_at": now(),
               "ptls_version": "0.6.0", "torch_version": torch.__version__,
               "device": DEVICE, "protocol": {"seeds": list(SEEDS), "fractions": list(FRACTIONS),
                   "train_cuts": [60, 90], "validation_cut": 120, "refit_cuts": [60, 90, 120],
                   "test_cut": 180, "target_horizon": 30, "confirmation_delay": 21,
                   "test_previously_opened": True, "context": 128, "embedding_dim": 128,
                   "pretrain_labels_used": False, "head": "nn.Linear + BCEWithLogitsLoss",
                   "linear_logistic_reference": "existing StandardScaler+LogisticRegression, C tuned at c120"},
               "groups": groups, "comparisons": comparisons,
               "training": results, "metadata": extra}
    atomic_json(output / "summary.json", json_value(payload))
    return payload


def run():
    output = OUT
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / "run.lock"):
        atomic_json(output / "progress.json", {"status": "running", "stage": "load-data-and-pretrain",
                                                "completed": 0, "total": 162, "updated_at": now()})
        data = load_development(ROOT, Protocol())
        train_ids, val_ids = encoder_split(data.events)
        groups, meta = prepare_ptls_data(data.events, train_ids)
        meta["source_sha256"] = {"pytorch-lifestream": "pytorch-lifestream==0.6.0",
                                 "colestudy": file_digest(Path(__file__))}
        meta["events_sha256"] = file_digest(ROOT / "dados/eventos.csv")
        meta["generator_seed"] = data.manifest.get("generator_seed")
        atomic_json(output / "metadata.json", meta)
        state_pairs = {}
        for seed in SEEDS:
            state_pairs[seed] = pretrain_coles(groups, meta, train_ids, val_ids, seed, output)
        # Fit point-in-time tabular matrices only from allowed labels. c=180 target is unopened here.
        frame = data.targets.sort_values(["entity_id", "corte"]).reset_index(drop=True)
        dev_features = feature_frame(data.events, data.confirmed_history,
                                     frame[["entity_id", "corte"]])
        tab_full, tab_nofraud = tabular_array(dev_features)
        results = []
        state_for = {}
        for seed in SEEDS:
            ssl_state, random_state = state_pairs[seed]
            state_for[seed] = {"coles": ssl_state, "random": random_state}
        atomic_json(output / "progress.json", {"status": "running", "stage": "hyperparameter-selection",
                    "completed": 0, "total": len(SEEDS) * len(FRACTIONS) * (len(REGIMES) + 2) * len(INPUTS),
                    "updated_at": now()})
        recipes = {}
        # Tune once per regime/input on seed 0 with the full mature train budget; freeze these
        # validation-selected recipes for all seeds and label budgets to avoid retuning noise.
        for regime in REGIMES:
            for input_kind in INPUTS:
                base = state_for[0]["random"] if regime.startswith("random") else state_for[0]["coles"]
                result = tune_and_refit(groups, meta, base, frame, tab_full, tab_nofraud,
                                        1.0, 0, regime, input_kind, output)
                recipes[regime, input_kind] = {"selected": result["selected"],
                                               "candidates": result["candidates"]}
                results.append(result)
                atomic_json(output / "progress.json", {"status": "running", "stage": "tuning-and-refit",
                           "completed": len(results), "total": len(SEEDS) * len(FRACTIONS) *
                           (len(REGIMES) + 2) * len(INPUTS), "current": result["id"], "updated_at": now()})
        # Refit same recipes at every seed/fraction. These heads/encoders receive identical entity subsets.
        completed_ids = {r["id"] for r in results}
        for seed in SEEDS:
            z_random = encode_all(groups, meta, state_for[seed]["random"],
                                  frame[["entity_id", "corte"]], seed, "random")
            z_coles = encode_all(groups, meta, state_for[seed]["coles"],
                                 frame[["entity_id", "corte"]], seed, "coles")
            for fraction in FRACTIONS:
                for regime in REGIMES:
                    base = state_for[seed]["random"] if regime.startswith("random") else state_for[seed]["coles"]
                    for input_kind in INPUTS:
                        jid = train_id(seed, fraction, regime, input_kind)
                        if jid not in completed_ids:
                            result = tune_and_refit(groups, meta, base, frame, tab_full, tab_nofraud,
                                                    fraction, seed, regime, input_kind, output,
                                                    recipe=recipes[regime, input_kind])
                            results.append(result)
                            completed_ids.add(jid)
                        atomic_json(output / "progress.json", {"status": "running", "stage": "supervised-refit",
                                   "completed": len(completed_ids), "total": len(SEEDS) * len(FRACTIONS) *
                                   (len(REGIMES) + 2) * len(INPUTS), "current": jid, "updated_at": now()})
                for input_kind in INPUTS:
                    for encoder_kind, z in (("random", z_random), ("coles", z_coles)):
                        logistic = fit_logistic_reference(z, tab_full, tab_nofraud, frame,
                            fraction, seed, encoder_kind, input_kind, output)
                        results.append(logistic)
                        atomic_json(output / "progress.json", {"status": "running", "stage": "logistic-reference",
                                   "completed": len(results), "total": len(SEEDS) * len(FRACTIONS) *
                                   (len(REGIMES) + 2) * len(INPUTS), "current": logistic["id"], "updated_at": now()})
        # Test targets are opened only after all hyperparameters and refit models are fixed.
        raw_events = pd.read_csv(ROOT / "dados/eventos.csv")
        raw_labels = pd.read_csv(ROOT / "dados/rotulos_eventos.csv")
        test_keys = snapshot_keys(data.events, (180,))
        test_targets = mature_targets(raw_events, raw_labels, Protocol(decision=231), cuts=(180,))
        test_frame = test_keys.merge(test_targets, on=["entity_id", "corte"], validate="one_to_one")
        test_frame = test_frame.sort_values(["entity_id", "corte"]).reset_index(drop=True)
        test_history = raw_labels.loc[(raw_labels.is_fraud == 1) & (raw_labels.ts_confirmacao <= 180)].copy()
        test_features = feature_frame(data.events, test_history, test_frame[["entity_id", "corte"]])
        test_full, test_nofraud = tabular_array(test_features)
        test_predictions = []
        for result in results:
            if result["regime"].endswith("_logistic_probe"):
                # Final logistic prediction based on its already refit model and frozen embeddings.
                seed = int(result["seed"])
                name = result["input"]
                encoder_kind = "random" if result["regime"].startswith("random") else "coles"
                enc_state = state_for[seed][encoder_kind]
                z_test = encode_all(groups, meta, enc_state,
                                    test_frame[["entity_id", "corte"]], seed, f"{encoder_kind}-test")
                train_z = np.load(output / "embeddings" / f"{encoder_kind}-s{seed}.npz")["Z"]
                tab = {"encoder": (train_z, z_test),
                       "tabular": (np.c_[train_z, tab_full], np.c_[z_test, test_full]),
                       "tabular_no_fraud": (np.c_[train_z, tab_nofraud], np.c_[z_test, test_nofraud])}[name]
                train = nested_entity_subset(frame, float(result["fraction"]), 1000 + seed)
                # Re-select C already recorded, then refit using exact 100% train rows.
                model = joblib.load(ROOT / result["refit_checkpoint"])
                probability = model.predict_proba(tab[1])[:, 1]
                path = output / "predictions" / f"{result['id']}-test.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, y=test_frame.y.to_numpy(), probability=probability,
                                    entity_id=test_frame.entity_id.to_numpy(), corte=test_frame.corte.to_numpy())
                result["test"] = {**metrics(test_frame.y, probability), "split": "test",
                                  "prediction_path": str(path.relative_to(ROOT))}
            else:
                seed = int(result["seed"])
                base = state_for[seed]["random"] if result["regime"].startswith("random") else state_for[seed]["coles"]
                tab = test_full if result["input"] == "tabular" else test_nofraud if result["input"] == "tabular_no_fraud" else None
                result["test"] = native_test_score(groups, meta, result, base, test_frame, tab,
                                                   result["fraction"], seed, output)
                # Attach true labels for the published prediction file only now, after final scoring.
                p = np.load(ROOT / result["test"]["prediction_path"])
                np.savez_compressed(ROOT / result["test"]["prediction_path"], y=test_frame.y.to_numpy(),
                                    probability=p["probability"], entity_id=p["entity_id"], corte=p["corte"])
            pred = np.load(ROOT / result["test"]["prediction_path"])
            test_predictions.append({**result, "test": {**result["test"], "prediction_path": result["test"]["prediction_path"]}})
        # Expand predictions across all completed records and create paired uncertainty contrasts.
        payload = publish_summary(test_predictions, output, {"ptls_version": "0.6.0",
                                      "seed_split": "fixed entity split_seed=2026",
                                      "generator_seed": data.manifest.get("generator_seed"),
                                      "generator_seed_known": data.manifest.get("generator_seed") is not None,
                                      "run_completed_at": now()})
        atomic_json(output / "progress.json", {"status": "completed", "completed": len(results),
                    "total": len(results), "updated_at": now(), "groups": len(payload["groups"])})
        return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        summary = run()
        print(json.dumps({"status": "completed", "groups": len(summary["groups"]),
                          "comparisons": len(summary["comparisons"]), "path": str(OUT / "summary.json")}, indent=2))
    except BaseException as exc:
        atomic_json(OUT / "progress.json", {"status": "failed", "error": repr(exc),
                                            "traceback": traceback.format_exc(), "updated_at": now()})
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
