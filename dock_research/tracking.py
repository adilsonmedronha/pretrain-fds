"""W&B + arquivos locais: métricas, curvas, tabelas e representações auditáveis."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class TrackingConfig:
    mode: str = "offline"
    project: str = "dock-case-rs01"
    entity: str | None = None

    @classmethod
    def from_environment(cls):
        return cls(mode=os.environ.get("WANDB_MODE", "offline"),
                   project=os.environ.get("WANDB_PROJECT", "dock-case-rs01"),
                   entity=os.environ.get("WANDB_ENTITY"))


class TrackedRun:
    """Cada contexto termina o run, inclusive em falha. Offline é o padrão real."""

    def __init__(self, root: Path, *, name: str, group: str, job_type: str,
                 config: dict, tracking: TrackingConfig | None = None):
        self.root = Path(root).resolve()
        self.tracking = tracking or TrackingConfig.from_environment()
        if self.tracking.mode not in {"offline", "online", "disabled"}:
            raise ValueError("WANDB_MODE deve ser offline, online ou disabled.")
        if self.tracking.mode == "online" and not self.tracking.entity:
            raise ValueError("Configure WANDB_ENTITY e um projeto privado antes do modo online.")
        self.name, self.group, self.job_type = name, group, job_type
        self.config = json_value(config)
        self.run_id = uuid.uuid4().hex[:12]
        self.directory = self.root / "artifacts/runs" / self.run_id
        self.run = None

    def __enter__(self):
        import wandb
        local = self.root / "artifacts/tracking"
        for variable, relative in [("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data"),
                                    ("WANDB_CONFIG_DIR", "config")]:
            path = local / relative
            path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(variable, str(path))
        os.environ.setdefault("WANDB_DISABLE_CODE", "true")
        os.environ.setdefault("WANDB_DISABLE_GIT", "true")
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(self.directory / "config.json", self.config)
        self.run = wandb.init(id=self.run_id, name=self.name, project=self.tracking.project,
                              entity=self.tracking.entity, mode=self.tracking.mode,
                              group=self.group, job_type=self.job_type, config=self.config,
                              dir=str(local), settings=wandb.Settings(quiet=True, console="off", save_code=False))
        self.run.define_metric("optimization/iteration")
        self.run.define_metric("optimization/*", step_metric="optimization/iteration")
        self.run.define_metric("label_efficiency/n_train_labels")
        self.run.define_metric("label_efficiency/*", step_metric="label_efficiency/n_train_labels")
        self._index("running")
        return self

    def _index(self, status: str):
        record = {"run_id": self.run_id, "name": self.name, "group": self.group,
                  "job_type": self.job_type, "mode": self.tracking.mode, "status": status,
                  "local_directory": str(self.directory.relative_to(self.root)),
                  "wandb_directory": self.run.dir if self.run else None,
                  "url": self.run.url if self.run and self.tracking.mode == "online" else None,
                  "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        with (self.root / "artifacts/tracking/run_index.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    def log(self, values: dict):
        values = json_value(values)
        self.run.log(values)
        with (self.directory / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(values, allow_nan=False) + "\n")

    def summary(self, values: dict):
        values = json_value(values)
        self.run.summary.update(values)
        write_json(self.directory / "summary.json", values)

    def table(self, name: str, frame: pd.DataFrame):
        import wandb
        self.run.log({name: wandb.Table(dataframe=frame.reset_index(drop=True))})

    def figure(self, name: str, figure):
        import wandb
        self.run.log({name: wandb.Image(figure)})

    def artifact(self, name: str, paths: list[Path], *, kind: str, metadata: dict | None = None):
        import wandb
        artifact = wandb.Artifact(name, type=kind, metadata=json_value(metadata or {}))
        for path in paths:
            path = Path(path).resolve()
            if not path.is_relative_to(self.root / "artifacts"):
                raise ValueError("Só artefatos derivados explícitos podem ser enviados; dados brutos e fontes ficam locais.")
            artifact.add_file(str(path), name=str(path.relative_to(self.root / "artifacts")))
        self.run.log_artifact(artifact)

    def representation(self, vectors: np.ndarray, keys: pd.DataFrame,
                       coordinates: np.ndarray, *, name: str, kind: str,
                       projection_protocol: dict, max_table_rows: int = 1500):
        """Serve a features tabulares agora e a embeddings reais nos futuros runs.

        Recebe uma projeção já ajustada no conjunto de desenvolvimento declarado.
        Não recalcula UMAP/PCA por checkpoint nem inventa vetores ausentes.
        """
        z = np.asarray(vectors, dtype=np.float32)
        if z.ndim != 2 or len(z) != len(keys) or not np.isfinite(z).all():
            raise ValueError("Matriz de representações inválida ou desalinhada.")
        if coordinates.shape != (len(keys), 2):
            raise ValueError("As coordenadas devem ter duas dimensões e as mesmas linhas.")
        if keys.duplicated(["entity_id", "corte"]).any():
            raise ValueError("Chaves duplicadas nas representações.")
        path = self.directory / f"{name}.npz"
        np.savez_compressed(path, Z=z, entity_id=keys.entity_id.to_numpy(),
                            corte=keys.corte.to_numpy(), projection=coordinates)
        indices = np.linspace(0, len(keys) - 1, min(max_table_rows, len(keys)), dtype=int)
        table = keys.iloc[indices].reset_index(drop=True).copy()
        table["pc1"], table["pc2"] = coordinates[indices, 0], coordinates[indices, 1]
        table["vector"] = [row.tolist() for row in z[indices]]
        self.table(f"representations/{name}", table)
        self.artifact(f"{name}-{self.run_id}", [path], kind="representation",
                      metadata={"representation_kind": kind, "shape": list(z.shape),
                                "projection_protocol": projection_protocol,
                                "table_sampling": "deterministic evenly spaced rows; full matrix in artifact"})
        return path

    def __exit__(self, exc_type, exc_value, traceback):
        self._index("failed" if exc_type else "finished")
        self.run.finish(exit_code=1 if exc_type else 0)
        return False
