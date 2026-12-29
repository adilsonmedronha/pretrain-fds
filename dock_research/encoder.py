"""Encoder causal point-in-time. Rótulos nunca participam do tokenizer ou SSL."""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EVENT_FIELDS = ['entity_id', 'event_id', 'ts', 'mcc', 'merchant', 'valor', 'canal']

@dataclass
class EncoderConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    context: int = 192
    dropout: float = .1
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = .0003
    weight_decay: float = .01
    variant: str = 'full'
    min_merchant_count: int = 5
    split_seed: int = 2026

def clean_events(events, cutoff):
    if not set(EVENT_FIELDS).issubset(events.columns):
        raise ValueError('Contrato de eventos incompleto')
    out = events.loc[events.ts <= cutoff, EVENT_FIELDS].copy()
    if out.empty or not np.isfinite(out[['ts', 'valor']]).all().all() or (out.valor <= 0).any():
        raise ValueError('Eventos vazios, não finitos ou valor não positivo')
    return out.sort_values(['entity_id', 'ts', 'event_id'], kind='stable').reset_index(drop=True)

class Tokenizer:
    """PAD=0, UNK=1; categorias nominais, não magnitudes numéricas."""
    def fit(self, events, min_count=5):
        self.maps = {}
        for key in ('mcc', 'merchant', 'canal'):
            counts = events[key].value_counts()
            vals = sorted(counts[counts >= (min_count if key == 'merchant' else 1)].index.tolist())
            self.maps[key] = {value: i + 2 for i, value in enumerate(vals)}
        numeric = self.numeric(events)
        self.mean = numeric.mean(0).astype(np.float32)
        self.std = np.maximum(numeric.std(0), 1e-6).astype(np.float32)
        return self

    @staticmethod
    def numeric(events):
        gap = events.groupby('entity_id', sort=False).ts.diff().fillna(0).to_numpy()
        return np.stack([np.log(events.valor.to_numpy()), np.log1p(gap), events.ts.to_numpy() / 180], axis=1)

    def encode(self, events):
        numeric = ((self.numeric(events) - self.mean) / self.std).astype(np.float32)
        categorical = np.stack([events[k].map(self.maps[k]).fillna(1).to_numpy(np.int64)
                                for k in ('mcc', 'merchant', 'canal')], axis=1)
        return numeric, categorical

class EventTransformer(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.config = config
        self.numeric = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 32))
        self.mcc = nn.Embedding(len(tokenizer.maps['mcc']) + 2, 16, padding_idx=0)
        self.merchant = nn.Embedding(len(tokenizer.maps['merchant']) + 2, 24, padding_idx=0)
        self.channel = nn.Embedding(len(tokenizer.maps['canal']) + 2, 8, padding_idx=0)
        self.event_projection = nn.Linear(80, config.d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(config.d_model, config.n_heads, config.d_model * 4,
                                       config.dropout, batch_first=True, norm_first=True, activation='gelu')
            for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.mcc_head = nn.Linear(config.d_model, self.mcc.num_embeddings)
        self.channel_head = nn.Linear(config.d_model, self.channel.num_embeddings)
        self.continuous_head = nn.Linear(config.d_model, 2)
        position = torch.arange(config.context, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, config.d_model, 2) * (-math.log(10000) / config.d_model))
        pe = torch.zeros(config.context, config.d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)
        self.register_buffer('position', pe)

    def forward(self, numeric, categorical, valid):
        if self.config.variant == 'no_time':
            numeric = torch.cat([numeric[..., :1], torch.zeros_like(numeric[..., 1:])], -1)
        merchant = self.merchant(categorical[..., 1])
        if self.config.variant == 'no_merchant':
            merchant = torch.zeros_like(merchant)
        x = self.event_projection(torch.cat([
            self.numeric(numeric), self.mcc(categorical[..., 0]), merchant,
            self.channel(categorical[..., 2])], -1))
        x = x + self.position[:x.shape[1]]
        causal = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=causal, src_key_padding_mask=~valid)
        return self.norm(x)

    def objective(self, numeric, categorical, valid):
        h = self(numeric[:, :-1], categorical[:, :-1], valid[:, :-1])
        mask = valid[:, 1:]
        state, target_cat, target_num = h[mask], categorical[:, 1:][mask], numeric[:, 1:][mask]
        continuous = self.continuous_head(state)
        losses = torch.stack([
            F.cross_entropy(self.mcc_head(state), target_cat[:, 0]),
            F.cross_entropy(self.channel_head(state), target_cat[:, 2]),
            F.smooth_l1_loss(continuous[:, 0], target_num[:, 0]),
            F.smooth_l1_loss(continuous[:, 1], target_num[:, 1])])
        return losses.sum(), losses, int(mask.sum())

    def pool(self, numeric, categorical, valid):
        h = self(numeric, categorical, valid)
        mean = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        last = h[torch.arange(len(h), device=h.device), valid.sum(1) - 1]
        return torch.cat([mean, last], -1)

def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)

class Encoder:
    """Fit uma vez por seed/config; embed usa só a própria entidade até o corte."""
    def __init__(self, seed=0, **options):
        self.seed = int(seed)
        self.device = options.pop('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.config = EncoderConfig(**options)
        if self.config.variant not in {'full', 'no_time', 'no_merchant'}:
            raise ValueError('Variante desconhecida')
        self.tokenizer, self.model, self.history = None, None, []

    def initialize(self, events, ate_ts=180):
        torch.set_num_threads(4)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        events = clean_events(events, ate_ts)
        ids = np.sort(events.entity_id.unique())
        order = np.random.default_rng(self.config.split_seed).permutation(ids)
        self.validation_entities = order[:max(1, len(ids) // 5)]
        self.tokenizer = Tokenizer().fit(events.loc[~events.entity_id.isin(self.validation_entities)],
                                         self.config.min_merchant_count)
        self.model = EventTransformer(self.config, self.tokenizer).to(self.device)
        self.pretrain_until = ate_ts
        return self

    def initialize_all_unlabeled(self, events, ate_ts=180):
        """Initialize tokenizer/model on every allowed unlabeled event through cutoff."""
        torch.set_num_threads(4)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        observed = clean_events(events, ate_ts)
        self.tokenizer = Tokenizer().fit(observed, self.config.min_merchant_count)
        self.model = EventTransformer(self.config, self.tokenizer).to(self.device)
        self.validation_entities = np.array([], dtype=np.int64)
        self.pretrain_until = ate_ts
        self.refit_history = []
        return self

    def sequences(self, events):
        numeric, categorical = self.tokenizer.encode(events)
        return {entity: (numeric[idx][-self.config.context:], categorical[idx][-self.config.context:])
                for entity, idx in events.groupby('entity_id', sort=False).indices.items()}

    def batch(self, sequences):
        size = max(2, max(len(x[0]) for x in sequences))
        numeric = np.zeros((len(sequences), size, 3), np.float32)
        categorical = np.zeros((len(sequences), size, 3), np.int64)
        valid = np.zeros((len(sequences), size), bool)
        for row, (num, cat) in enumerate(sequences):
            n = len(num)
            numeric[row, :n], categorical[row, :n], valid[row, :n] = num, cat, True
        return tuple(torch.from_numpy(a).to(self.device) for a in (numeric, categorical, valid))

    def fit(self, eventos, ate_ts=180, *, directory=None, callback=None):
        events = clean_events(eventos, ate_ts)
        if self.model is None:
            self.initialize(events, ate_ts)
        directory = Path(directory) if directory else None
        checkpoint = directory / 'checkpoint.pt' if directory else None
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate,
                                     weight_decay=self.config.weight_decay)
        start, best = 0, float('inf')
        best_state = copy.deepcopy(self.model.state_dict())
        if checkpoint and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
            if saved['config'] != asdict(self.config) or saved['seed'] != self.seed:
                raise ValueError('Checkpoint incompatível')
            self.model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            start, best, best_state, self.history = saved['epoch'], saved['best'], saved['best_state'], saved['history']
            torch.set_rng_state(saved['rng'].cpu())
            if self.device.startswith('cuda'):
                torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        sequences = self.sequences(events)
        val_set = set(self.validation_entities)
        train_ids = [e for e in sequences if e not in val_set and len(sequences[e][0]) > 1]
        val_ids = [e for e in self.validation_entities if e in sequences and len(sequences[e][0]) > 1]
        for epoch in range(start, self.config.epochs):
            tick = time.perf_counter()
            order = np.random.default_rng(self.seed * 10000 + epoch).permutation(train_ids)
            measured = {}
            for phase, ids in [('train', order), ('validation', val_ids)]:
                self.model.train(phase == 'train')
                total, tokens = np.zeros(4), 0
                with torch.set_grad_enabled(phase == 'train'):
                    for index in range(0, len(ids), self.config.batch_size):
                        batch = self.batch([sequences[e] for e in ids[index:index + self.config.batch_size]])
                        loss, components, count = self.model.objective(*batch)
                        if not torch.isfinite(loss):
                            raise RuntimeError('Loss SSL não finita')
                        if phase == 'train':
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
                            optimizer.step()
                        total += components.detach().cpu().numpy() * count
                        tokens += count
                measured[f'{phase}_loss'] = float(total.sum() / tokens)
                for name, value in zip(['mcc', 'channel', 'value', 'gap'], total / tokens):
                    measured[f'{phase}_{name}'] = float(value)
            if measured['validation_loss'] < best:
                best, best_state = measured['validation_loss'], copy.deepcopy(self.model.state_dict())
            measured.update(epoch=epoch + 1, epoch_seconds=time.perf_counter() - tick)
            self.history.append(measured)
            if checkpoint:
                atomic_torch_save({'config': asdict(self.config), 'seed': self.seed, 'epoch': epoch + 1,
                                   'model': self.model.state_dict(), 'optimizer': optimizer.state_dict(),
                                   'best': best, 'best_state': best_state, 'history': self.history,
                                   'rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, checkpoint)
            if callback:
                callback(measured)
        self.model.load_state_dict(best_state)
        self.model.eval()
        if directory:
            self.save(directory / 'encoder.pt')
        return self

    def fit_all_unlabeled(self, eventos, epochs, ate_ts=180, *, directory=None, callback=None):
        """Fixed-epoch SSL refit on all entity histories; no labels or SSL holdout."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError('Chame initialize_all_unlabeled antes do refit SSL.')
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError('O refit exige ao menos uma época inteira selecionada na validação.')
        events = clean_events(eventos, ate_ts)
        sequence_map = self.sequences(events)
        train_ids = [entity for entity, seq in sequence_map.items() if len(seq[0]) > 1]
        if len(train_ids) != events.entity_id.nunique() - sum(
                len(sequence_map[e][0]) <= 1 for e in sequence_map):
            raise AssertionError('Contagem inesperada de entidades elegíveis no refit SSL.')
        directory = Path(directory) if directory else None
        checkpoint = directory / 'all-entities-checkpoint.pt' if directory else None
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate,
                                      weight_decay=self.config.weight_decay)
        start, history = 0, []
        if checkpoint and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
            if saved.get('config') != asdict(self.config) or saved.get('seed') != self.seed or saved.get('epochs') != epochs:
                raise ValueError('Checkpoint de refit incompatível com configuração, seed ou épocas selecionadas.')
            self.model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            start, history = saved['next_epoch'], saved['history']
            torch.set_rng_state(saved['rng'].cpu())
            if self.device.startswith('cuda') and saved.get('cuda_rng'):
                torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        for epoch in range(start, epochs):
            torch.manual_seed(self.seed * 10000 + epoch)
            if self.device.startswith('cuda'):
                torch.cuda.manual_seed_all(self.seed * 10000 + epoch)
            tick = time.perf_counter()
            order = np.random.default_rng(self.seed * 10000 + epoch).permutation(train_ids)
            totals, tokens = np.zeros(4), 0
            self.model.train()
            for index in range(0, len(order), self.config.batch_size):
                batch_ids = order[index:index + self.config.batch_size]
                batch = self.batch([sequence_map[entity] for entity in batch_ids])
                loss, components, count = self.model.objective(*batch)
                if not torch.isfinite(loss):
                    raise RuntimeError('Loss não finita durante refit SSL em todas as entidades.')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
                optimizer.step()
                totals += components.detach().cpu().numpy() * count
                tokens += count
            measured = {'epoch': epoch + 1, 'train_loss': float(totals.sum() / tokens),
                        'train_mcc': float(totals[0] / tokens),
                        'train_channel': float(totals[1] / tokens),
                        'train_value': float(totals[2] / tokens),
                        'train_gap': float(totals[3] / tokens),
                        'epoch_seconds': time.perf_counter() - tick,
                        'gradient_entities': len(train_ids), 'validation_loss': None}
            history.append(measured)
            if checkpoint:
                atomic_torch_save({'config': asdict(self.config), 'seed': self.seed, 'epochs': epochs,
                                   'next_epoch': epoch + 1, 'model': self.model.state_dict(),
                                   'optimizer': optimizer.state_dict(), 'history': history,
                                   'rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state_all() if self.device.startswith('cuda') else []},
                                  checkpoint)
            if callback:
                callback(measured)
        self.model.eval()
        self.refit_history = history
        if directory:
            self.save(directory / 'encoder.pt')
        return self

    def embed(self, eventos, amostras):
        if self.model is None:
            raise RuntimeError('Inicialize ou carregue o encoder antes de embed')
        if not {'entity_id', 'corte'}.issubset(amostras.columns):
            raise ValueError('Chaves de amostra ausentes')
        if amostras.empty:
            return np.empty((0, self.config.d_model * 2), np.float32)
        events = clean_events(eventos, float(amostras.corte.max()))
        grouped = {key: group for key, group in events.groupby('entity_id', sort=False)}
        rows, nonempty = [], []
        for i, key in enumerate(amostras[['entity_id', 'corte']].itertuples(index=False)):
            history = grouped.get(key.entity_id)
            if history is None:
                continue
            history = history.loc[history.ts <= key.corte]
            if history.empty:
                continue
            num, cat = self.tokenizer.encode(history)
            rows.append((num[-self.config.context:], cat[-self.config.context:]))
            nonempty.append(i)
        output = np.zeros((len(amostras), self.config.d_model * 2), np.float32)
        self.model.eval()
        with torch.no_grad():
            for index in range(0, len(rows), self.config.batch_size):
                z = self.model.pool(*self.batch(rows[index:index + self.config.batch_size]))
                output[nonempty[index:index + self.config.batch_size]] = z.cpu().numpy()
        if not np.isfinite(output).all():
            raise RuntimeError('Embedding não finito')
        return output

    def save(self, path):
        atomic_torch_save({'seed': self.seed, 'config': asdict(self.config), 'tokenizer': self.tokenizer,
                           'model': self.model.state_dict(), 'history': self.history,
                           'refit_history': getattr(self, 'refit_history', []),
                           'validation_entities': self.validation_entities,
                           'pretrain_until': self.pretrain_until}, path)

    @classmethod
    def load(cls, path, device=None):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        enc = cls(saved['seed'], **saved['config'], **({'device': device} if device else {}))
        enc.tokenizer = saved['tokenizer']
        enc.model = EventTransformer(enc.config, enc.tokenizer).to(enc.device)
        enc.model.load_state_dict(saved['model'])
        enc.model.eval()
        enc.history, enc.validation_entities = saved['history'], saved['validation_entities']
        enc.refit_history = saved.get('refit_history', [])
        enc.pretrain_until = saved['pretrain_until']
        return enc
