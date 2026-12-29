"""Estatísticas exploratórias explícitas, sem acessar o mecanismo latente."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from .protocol import Protocol, visible_events


def audit_schema(events: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {"campo": name, "dtype": str(events[name].dtype), "n_linhas": len(events),
         "n_ausentes": int(events[name].isna().sum()),
         "fracao_ausente": float(events[name].isna().mean()),
         "n_distintos": int(events[name].nunique(dropna=True)),
         "papel": "chave, não feature" if name.endswith("_id") else "atributo observado"}
        for name in events
    ])


def sequence_lengths(events: pd.DataFrame, protocol: Protocol) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    for cutoff in protocol.cuts:
        count = events.loc[events.ts <= cutoff].groupby("entity_id").size().rename("n_eventos")
        parts.append(count.reset_index().assign(corte=cutoff))
    lengths = pd.concat(parts, ignore_index=True)
    summary = lengths.groupby("corte").n_eventos.describe(percentiles=[.1, .5, .9, .95, .99]).reset_index()
    return lengths, summary


def context_coverage(lengths: pd.DataFrame, limits=(32, 64, 128, 256)) -> pd.DataFrame:
    rows = []
    for cutoff, group in lengths.groupby("corte"):
        n = group.n_eventos.to_numpy()
        for limit in limits:
            rows.append({"corte": cutoff, "limite_eventos": limit,
                         "fracao_historicos_completos": float(np.mean(n <= limit)),
                         "fracao_eventos_retidos": float(np.minimum(n, limit).sum() / n.sum()),
                         "fracao_entidades_truncadas": float(np.mean(n > limit))})
    return pd.DataFrame(rows)


def interval_statistics(events: pd.DataFrame, cutoff: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = visible_events(events, cutoff)
    events["gap"] = events.groupby("entity_id").ts.diff()
    intervals = events.loc[events.gap.notna(), ["entity_id", "ts", "gap"]].copy()
    groups = events.groupby("entity_id")
    per_entity = groups.ts.agg(n_eventos="size", primeiro="min", ultimo="max")
    gaps = intervals.groupby("entity_id").gap.agg(gap_mean="mean", gap_std="std", n_gaps="size")
    per_entity = per_entity.join(gaps)
    per_entity["recencia_censurada"] = cutoff - per_entity.ultimo
    per_entity["cv_gaps"] = per_entity.gap_std / per_entity.gap_mean
    per_entity["burstiness"] = (per_entity.gap_std - per_entity.gap_mean) / (per_entity.gap_std + per_entity.gap_mean)
    return intervals, per_entity.reset_index()


def channel_transition_control(events: pd.DataFrame) -> pd.DataFrame:
    """Expectativa exata de embaralhamento uniforme dentro de cada entidade.

    Para uma sequência com n eventos e contagens n_a e n_b, o número esperado
    de transições a→b é n_a*(n_b - 1[a=b])/n. Não usamos uma independência
    global que confundiria heterogeneidade das entidades com ordem temporal.
    """
    events = events.sort_values(["entity_id", "ts", "event_id"], kind="stable")
    channels = sorted(events.canal.dropna().unique())
    previous = events.groupby("entity_id").canal.shift()
    observed = pd.crosstab(previous, events.canal).reindex(index=channels, columns=channels, fill_value=0)
    counts = pd.crosstab(events.entity_id, events.canal).reindex(columns=channels, fill_value=0)
    n = counts.sum(axis=1)
    rows = []
    for source in channels:
        expected_row = {dest: float((counts[source] * (counts[dest] - int(source == dest)) / n).sum())
                        for dest in channels}
        for dest in channels:
            actual = float(observed.loc[source, dest])
            observed_total = float(observed.loc[source].sum())
            expected_total = sum(expected_row.values())
            rows.append({"origem": source, "destino": dest, "n_observado": actual,
                         "n_esperado_shuffle_entidade": expected_row[dest],
                         "p_observado": actual / observed_total if observed_total else np.nan,
                         "p_esperado": expected_row[dest] / expected_total if expected_total else np.nan})
    result = pd.DataFrame(rows)
    result["diferenca_pp"] = 100 * (result.p_observado - result.p_esperado)
    return result


def categorical_tail(events: pd.DataFrame, field: str) -> tuple[pd.DataFrame, dict]:
    counts = events[field].value_counts().rename_axis(field).reset_index(name="n_eventos")
    counts["rank"] = np.arange(1, len(counts) + 1)
    counts["frequencia"] = counts.n_eventos / counts.n_eventos.sum()
    counts["massa_acumulada"] = counts.frequencia.cumsum()
    summary = {"campo": field, "cardinalidade_observada": len(counts),
               "categorias_ate_5_eventos": int(counts.n_eventos.le(5).sum()),
               "fracao_categorias_ate_5": float(counts.n_eventos.le(5).mean()),
               "fracao_eventos_em_categorias_ate_5": float(counts.loc[counts.n_eventos.le(5), "frequencia"].sum()),
               "massa_top_10": float(counts.head(10).frequencia.sum()),
               "massa_top_100": float(counts.head(100).frequencia.sum()),
               "categorias_para_90pct_eventos": int(np.searchsorted(counts.massa_acumulada, .9) + 1)}
    return counts, summary


def temporal_drift(events: pd.DataFrame, width: int = 30) -> pd.DataFrame:
    events = events.copy()
    events["periodo_fim"] = np.maximum(1, np.ceil(events.ts / width)).astype(int) * width
    rows, previous = [], None
    for end, window in events.groupby("periodo_fim", sort=True):
        row = {"periodo_fim": int(end), "n_eventos": len(window),
               "n_entidades_ativas": int(window.entity_id.nunique()),
               "valor_mediana": float(window.valor.median()), "valor_p95": float(window.valor.quantile(.95)),
               "media_log_valor": float(np.log(window.valor).mean()),
               "fracao_canal_1": float(window.canal.eq(1).mean())}
        earlier = events.loc[events.ts <= end - width]
        row["fracao_eventos_merchant_novo"] = float((~window.merchant.isin(earlier.merchant)).mean()) if len(earlier) else np.nan
        for field in ("mcc", "merchant"):
            if previous is None:
                row[f"js_distance_{field}"] = np.nan
            else:
                index = pd.Index(sorted(set(previous[field]) | set(window[field])))
                p = previous[field].value_counts().reindex(index, fill_value=0).to_numpy(dtype=float)
                q = window[field].value_counts().reindex(index, fill_value=0).to_numpy(dtype=float)
                row[f"js_distance_{field}"] = float(jensenshannon(p / p.sum(), q / q.sum(), base=2))
        rows.append(row)
        previous = window
    return pd.DataFrame(rows)


def target_prevalence(targets: pd.DataFrame) -> pd.DataFrame:
    result = targets.groupby("corte").y.agg(n_amostras="size", positivos="sum", prevalencia="mean").reset_index()
    # Wilson por corte: uma observação por entidade, não pooling de cortes.
    n, p, z = result.n_amostras.to_numpy(), result.prevalencia.to_numpy(), 1.95996398454
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    result["wilson_low"], result["wilson_high"] = center - half, center + half
    return result


def representation_diagnostics(z: np.ndarray, seed: int = 2026) -> dict:
    z = np.asarray(z, dtype=np.float64)
    centered = z - z.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    variance = singular ** 2
    p = variance / variance.sum() if variance.sum() else np.zeros_like(variance)
    nonzero = p[p > 0]
    effective_rank = float(np.exp(-(nonzero * np.log(nonzero)).sum())) if len(nonzero) else 0.0
    rng = np.random.default_rng(seed)
    a = rng.integers(0, len(z), 5000)
    b = (a + rng.integers(1, len(z), 5000)) % len(z)
    norm = np.linalg.norm(z, axis=1)
    denominator = norm[a] * norm[b]
    cosine = np.divide(np.einsum("ij,ij->i", z[a], z[b]), denominator,
                       out=np.full(len(a), np.nan), where=denominator > 0)
    return {"n_samples": len(z), "dimension": z.shape[1], "effective_rank_variance_entropy": effective_rank,
            "zero_variance_dimensions": int(np.isclose(centered.var(axis=0), 0).sum()),
            "mean_pair_cosine": float(np.nanmean(cosine)), "std_pair_cosine": float(np.nanstd(cosine)),
            "note": "Geometria não demonstra utilidade preditiva; avaliar com probes fora da amostra."}
