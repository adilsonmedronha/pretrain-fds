"""Dados e contrato temporal. Rótulos imaturos nunca saem deste módulo."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import amostras
from .tabular_features import FEATURE_COLS, features


EVENT_COLUMNS = ["entity_id", "event_id", "ts", "mcc", "merchant", "valor", "canal"]
KEYS = ["entity_id", "corte"]


@dataclass(frozen=True)
class Protocol:
    decision: int = 180
    horizon: int = 30
    confirmation_delay: int = 21
    cuts: tuple[int, ...] = (60, 90, 120, 150, 180)

    @property
    def mature_cuts(self) -> tuple[int, ...]:
        return tuple(c for c in self.cuts if c + self.horizon + self.confirmation_delay <= self.decision)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"corte": c, "historico_ate": c, "target_inicio_exclusivo": c,
             "target_fim_inclusivo": c + self.horizon,
             "rotulo_disponivel_em": c + self.horizon + self.confirmation_delay,
             "rotulo_elegivel": c in self.mature_cuts,
             "papel": ("validacao" if c == max(self.mature_cuts) else "treino")
             if c in self.mature_cuts else ("teste_final_bloqueado" if c == self.decision else "excluido")}
            for c in self.cuts
        ])


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_original_data(root: Path, seed: int = 0) -> dict:
    """Gera os CSVs originais sem imprimir prevalência de rótulos futuros.

    Arquivos existentes são preservados. Não atribuímos uma semente desconhecida
    a arquivos fornecidos externamente. O vetor latente devolvido pelo gerador
    é descartado e nunca participa de estatísticas ou artefatos.
    """
    folder = root / "dados"
    event_path, label_path = folder / "eventos.csv", folder / "rotulos_eventos.csv"
    manifest_path = folder / "generation_manifest.json"
    if event_path.exists() != label_path.exists():
        raise ValueError("Dataset incompleto: ambos os CSVs originais devem existir juntos.")
    if not event_path.exists():
        from .generate_data import gerar
        folder.mkdir(parents=True, exist_ok=True)
        events, labels, latent = gerar(seed=seed)
        del latent
        events.to_csv(event_path, index=False)
        labels.to_csv(label_path, index=False)
        metadata = {"generator_seed": seed, "generator_sha256": file_digest(root / "dock_research" / "generate_data.py")}
        metadata["files"] = {p.name: file_digest(p) for p in (event_path, label_path)}
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")
        del events, labels
    metadata = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"generator_seed": None}
    if metadata.get("generator_seed") is not None and metadata["generator_seed"] != seed:
        raise ValueError(f"Dataset existente tem seed={metadata['generator_seed']}, mas foi solicitado seed={seed}. "
                         "Use um dataset com proveniência correspondente; os arquivos não serão sobrescritos.")
    actual = {p.name: file_digest(p) for p in (event_path, label_path)}
    if "files" in metadata and metadata["files"] != actual:
        raise ValueError("Os dados mudaram desde a geração. Preserve a proveniência antes de continuar.")
    metadata["files"] = actual
    return metadata


def visible_events(events: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Allowlist de campos: uma tabela de eventos jamais recebe colunas de rótulos."""
    if not set(EVENT_COLUMNS).issubset(events.columns):
        raise ValueError("Faltam campos no contrato de eventos.")
    return events.loc[events.ts <= cutoff, EVENT_COLUMNS].sort_values(
        ["entity_id", "ts", "event_id"], kind="stable"
    ).reset_index(drop=True)


def mature_targets(events: pd.DataFrame, labels: pd.DataFrame,
                   protocol: Protocol, cuts: tuple[int, ...] | None = None) -> pd.DataFrame:
    cuts = protocol.mature_cuts if cuts is None else tuple(cuts)
    if not cuts or any(c + protocol.horizon + protocol.confirmation_delay > protocol.decision for c in cuts):
        raise ValueError("Target imaturo: o EDA não aceita cortes indisponíveis na data de decisão.")
    # O contrato original tem janela=30 e atraso=21; não alteramos sua semântica.
    if (protocol.horizon, protocol.confirmation_delay) != (30, 21):
        raise ValueError("Esta implementação preserva o contrato original: horizonte 30, atraso 21.")
    target_events = visible_events(events, max(cuts) + protocol.horizon)
    target_labels = labels.loc[labels.event_id.isin(target_events.event_id),
                               ["event_id", "entity_id", "is_fraud"]]
    result = amostras(target_events, target_labels, cortes=list(cuts))
    if not (result.rotulo_disponivel_em <= protocol.decision).all():
        raise AssertionError("Violação da maturação dos targets.")
    if result.duplicated(KEYS).any():
        raise AssertionError("A chave entidade–corte não é única.")
    return result


@dataclass
class DevelopmentData:
    events: pd.DataFrame
    targets: pd.DataFrame
    confirmed_history: pd.DataFrame
    manifest: dict


def load_development(root: Path, protocol: Protocol, generator_seed: int = 0) -> DevelopmentData:
    generation = prepare_original_data(root, generator_seed)
    raw_events = pd.read_csv(root / "dados/eventos.csv")
    raw_labels = pd.read_csv(root / "dados/rotulos_eventos.csv")
    if raw_events.event_id.duplicated().any() or raw_labels.event_id.duplicated().any():
        raise ValueError("event_id duplicado; interrompido antes de qualquer join.")
    if raw_events.ts.isna().any() or not np.isfinite(raw_events.ts).all():
        raise ValueError("Timestamp inválido; não é seguro definir disponibilidade.")
    events = visible_events(raw_events, protocol.decision)
    targets = mature_targets(events, raw_labels, protocol)
    # Histórico operacional, exclusivamente para o baseline autorizado.
    history = raw_labels.loc[
        (raw_labels.is_fraud == 1) & (raw_labels.ts_confirmacao <= max(protocol.mature_cuts)),
        ["event_id", "entity_id", "is_fraud", "ts_confirmacao"],
    ].copy()
    manifest = {"schema_version": "1.0", "dataset": "dock_case_rs01", **generation,
                "protocol": asdict(protocol), "observed_events": len(events),
                "observed_entities": int(events.entity_id.nunique()),
                "development_samples": len(targets), "test_targets_accessed": False,
                "pretrain_columns": EVENT_COLUMNS,
                "note": "Rótulos futuros existem nos CSVs originais, mas são filtrados antes de qualquer análise."}
    del raw_events, raw_labels
    return DevelopmentData(events, targets, history, manifest)


def snapshot_keys(events: pd.DataFrame, cuts: tuple[int, ...]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"entity_id": events.loc[events.ts <= c, "entity_id"].unique(),
                                   "corte": c}) for c in cuts], ignore_index=True)


def feature_table(data: DevelopmentData) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Features originais intactas + extensões label-free por entidade e corte."""
    keys = data.targets[KEYS].copy()
    base = features(data.events, data.confirmed_history, keys)
    extras = []
    mcc_vocab = sorted(data.events.mcc.dropna().unique())
    for cutoff, sample in keys.groupby("corte", sort=False):
        events = visible_events(data.events, cutoff).assign(lv=lambda x: np.log(x.valor))
        groups = events.groupby("entity_id", sort=False)
        frame = pd.DataFrame(index=pd.Index(sample.entity_id, name="entity_id"))
        frame["recencia"] = cutoff - groups.ts.max()
        frame["idade_observada"] = cutoff - groups.ts.min()
        frame["lv_std"] = groups.lv.std(ddof=0)
        frame["lv_q10"] = groups.lv.quantile(.1)
        frame["lv_q50"] = groups.lv.quantile(.5)
        frame["lv_q90"] = groups.lv.quantile(.9)
        for window in (7, 14):
            frame[f"n_{window}"] = events.loc[events.ts > cutoff - window].groupby("entity_id").size()
        for field in ("mcc", "merchant"):
            counts = events.groupby(["entity_id", field]).size().rename("n")
            probabilities = counts / counts.groupby(level=0).transform("sum")
            frame[f"{field}_entropia"] = (-probabilities * np.log(probabilities)).groupby(level=0).sum()
            if field == "merchant":
                frame[f"{field}_nunique"] = groups[field].nunique()
        merchant_counts = events.groupby(["entity_id", "merchant"]).size()
        frame["merchant_singleton_share"] = merchant_counts.eq(1).groupby(level=0).sum() / groups.size()
        events["gap"] = groups.ts.diff()
        frame["gap_mean"] = events.groupby("entity_id").gap.mean()
        frame["gap_std"] = events.groupby("entity_id").gap.std(ddof=0)
        frame["gap_disponivel"] = groups.size().gt(1).astype(float)
        mcc_counts = pd.crosstab(events.entity_id, events.mcc).reindex(columns=mcc_vocab, fill_value=0)
        mcc_frequency = mcc_counts.div(mcc_counts.sum(axis=1), axis=0)
        mcc_frequency.columns = [f"mcc_freq_{value}" for value in mcc_frequency.columns]
        frame = frame.join(mcc_frequency).fillna(0).reset_index()
        frame["corte"] = cutoff
        extras.append(frame)
    extra = pd.concat(extras, ignore_index=True)
    result = base.merge(extra, on=KEYS, how="left", validate="one_to_one", sort=False)
    result = result.merge(data.targets, on=KEYS, how="left", validate="one_to_one", sort=False)
    if not result[KEYS].equals(keys.reset_index(drop=True)):
        raise AssertionError("A construção de features alterou a ordem das amostras.")
    label_free = [c for c in FEATURE_COLS if c != "fraudes_confirmadas"]
    feature_sets = {"official": list(FEATURE_COLS), "without_history": label_free,
                    "strong_label_free": label_free + [c for c in extra if c not in KEYS]}
    if not np.isfinite(result[feature_sets["strong_label_free"]].to_numpy()).all():
        raise AssertionError("Features não finitas: nenhuma remoção silenciosa é permitida.")
    return result, feature_sets
