"""Multi-Amplicon & Reading-Phase-Invariant Contrastive LoRA for BarcodeBERT.

Addresses RQ1 & RQ2 in RESEARCH_PLAN.md:
  - Attaches lightweight LoRA adapters (`r=16, alpha=32`) to `bioscan-ml/BarcodeBERT` attention
    (`query, key, value`) + an L2-normalized 256-d projection head (< 2.5% trainable params).
  - Enforces fixed batch shapes (`drop_last=True`) and per-epoch MPS cache hygiene + checkpointing
    for fast, stall-free Apple Silicon M1 Metal training.
  - Trains with Hierarchical Multi-View Supervised Contrastive Loss (`SupCon`) pairing full-length
    `658 bp` Folmer barcodes against raw unaligned `418 bp` (BF3/BR2), raw unaligned `313 bp`
    (Leray, `345 mod 4 = 1` phase-shifted!), and random `260-540 bp` phase-jittered sub-crops.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel


class AmpliconInvariantBarcodeBERT(nn.Module):
    """BarcodeBERT backbone with attention LoRA adapters and L2-normalized contrastive projection head."""

    def __init__(
        self,
        model_id: str = "bioscan-ml/BarcodeBERT",
        proj_dim: int = 256,
        proj_mid: int = 384,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: list[str] | None = None,
    ) -> None:
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_id)
        base = AutoModel.from_pretrained(model_id, config=cfg)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules or ["query", "key", "value"],
            bias="none",
        )
        self.encoder = get_peft_model(base, lora_cfg)
        hidden = cfg.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(hidden, proj_mid),
            nn.GELU(),
            nn.LayerNorm(proj_mid),
            nn.Linear(proj_mid, proj_dim),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        z = self.projector(pooled)
        return F.normalize(z, p=2, dim=-1)


class FastKmerBatchTokenizer:
    """Vectorized k=4, stride=4 non-overlapping tokenizer matching BarcodeBERT vocabulary."""

    def __init__(self, k: int = 4, stride: int = 4, max_len: int = 660) -> None:
        self.k = k
        self.stride = stride
        self.max_len = max_len
        kmers = ["".join(p) for p in product("ACGT", repeat=k)]
        vocab = ["[MASK]", "[UNK]"] + kmers
        self.vocab_dict = {tok: idx for idx, tok in enumerate(vocab)}
        self.unk_id = self.vocab_dict["[UNK]"]

    def __call__(self, sequences: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids: list[list[int]] = []
        all_masks: list[list[int]] = []
        for s in sequences:
            s = s.upper()[: self.max_len]
            if len(s) < self.max_len:
                s = s + "N" * (self.max_len - len(s))
            toks = [s[i : i + self.k] for i in range(0, self.max_len - self.k + 1, self.stride)]
            ids = [self.vocab_dict.get(t, self.unk_id) for t in toks]
            mask = [1 if tid != self.unk_id else 0 for tid in ids]
            all_ids.append(ids)
            all_masks.append(mask)
        return (
            torch.tensor(all_ids, dtype=torch.long, device=device),
            torch.tensor(all_masks, dtype=torch.long, device=device),
        )


def hierarchical_supcon_loss(
    z: torch.Tensor,
    species_ids: torch.Tensor,
    genus_ids: torch.Tensor,
    temperature: float = 0.07,
    genus_weight: float = 0.20,
) -> torch.Tensor:
    """Hierarchical Supervised Contrastive Loss combining Species positives and Genus soft-positives."""
    n = z.size(0)
    sim = (z @ z.T) / temperature
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e4)

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    sp_pos = (species_ids.unsqueeze(0) == species_ids.unsqueeze(1)) & (~self_mask)
    gen_pos = (genus_ids.unsqueeze(0) == genus_ids.unsqueeze(1)) & (~sp_pos) & (~self_mask)

    sp_denom = sp_pos.float().sum(dim=1).clamp(min=1.0)
    loss_sp = -(log_prob * sp_pos.float()).sum(dim=1) / sp_denom

    has_gen = gen_pos.any(dim=1)
    if has_gen.any():
        gen_denom = gen_pos.float().sum(dim=1).clamp(min=1.0)
        loss_gen = -(log_prob * gen_pos.float()).sum(dim=1) / gen_denom
        loss = (1.0 - genus_weight) * loss_sp.mean() + genus_weight * loss_gen[has_gen].mean()
    else:
        loss = loss_sp.mean()
    return loss


def sample_amplicon_view(seq_658: str, rng: np.random.Generator, mode: str) -> str:
    """Generates realistic multi-length & arbitrary 4-mer-phase views from a 658 bp Folmer sequence."""
    if mode == "anchor_full":
        trim = int(rng.integers(0, 5))
        return seq_658[trim:]
    draw = rng.random()
    if draw < 0.38:
        jitter = int(rng.integers(-2, 3))
        start = max(0, 345 + jitter)
        return seq_658[start:658]
    if draw < 0.76:
        jitter = int(rng.integers(-2, 3))
        start = max(0, 240 + jitter)
        return seq_658[start:658]
    crop_len = int(rng.integers(260, 540))
    start = int(rng.integers(0, 658 - crop_len + 1))
    return seq_658[start : start + crop_len]


@dataclass
class TrainConfig:
    epochs: int = 6
    batch_species: int = 64  # Constant (128, 165) tensor shape -> zero Metal MPS recompilation
    lr: float = 4e-4
    weight_decay: float = 1e-2
    seed: int = 2026


def load_amplicon_lora_checkpoint(ckpt_path: Path, device: torch.device | None = None) -> AmpliconInvariantBarcodeBERT:
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location="cpu")
    proj_mid = int(state["projector"]["0.weight"].shape[0])
    has_dense = any(".dense.lora_" in k for k in state["peft_state"].keys())
    t_mods = ["query", "key", "value", "dense"] if has_dense else ["query", "key", "value"]
    model = AmpliconInvariantBarcodeBERT(proj_mid=proj_mid, target_modules=t_mods).to(device)
    model.projector.load_state_dict(state["projector"])
    enc_sd = model.encoder.state_dict()
    for k, v in state["peft_state"].items():
        if k in enc_sd:
            enc_sd[k] = v.to(device)
    model.encoder.load_state_dict(enc_sd)
    model.eval()
    return model


def train_amplicon_invariant_lora(
    ref_df: pd.DataFrame,
    out_dir: Path,
    cfg: TrainConfig | None = None,
) -> AmpliconInvariantBarcodeBERT:
    """Trains Multi-Amplicon Contrastive LoRA with resumable per-epoch checkpointing."""
    cfg = cfg if cfg is not None else TrainConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / "amplicon_lora_checkpoint.pt"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    start_epoch = 1
    model = AmpliconInvariantBarcodeBERT().to(device)
    if ckpt_file.exists():
        saved = torch.load(ckpt_file, map_location="cpu")
        done_ep = int(saved.get("epoch", 0))
        model.projector.load_state_dict(saved["projector"])
        enc_sd = model.encoder.state_dict()
        for k, v in saved["peft_state"].items():
            if k in enc_sd:
                enc_sd[k] = v.to(device)
        model.encoder.load_state_dict(enc_sd)
        if done_ep >= cfg.epochs:
            print(f"[LoRA Trainer] Loaded completed {done_ep}-epoch checkpoint from {ckpt_file}", flush=True)
            model.eval()
            return model
        start_epoch = done_ep + 1
        print(f"[LoRA Trainer] Resuming from epoch {start_epoch}/{cfg.epochs}...", flush=True)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + start_epoch)
    tokenizer = FastKmerBatchTokenizer()

    sp_codes, _ = pd.factorize(ref_df["species"])
    gen_codes, _ = pd.factorize(ref_df["genus"])
    df_work = ref_df.copy()
    df_work["sp_id"] = sp_codes
    df_work["gen_id"] = gen_codes
    df_work = df_work.sort_values(["family", "genus", "species"]).reset_index(drop=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in trainable)
    print(
        f"[LoRA Trainer] Device={device} | Trainable={train_params:,} / {total_params:,} params "
        f"({100.0 * train_params / total_params:.2f}%) | Ref sequences={len(df_work):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_rows = len(df_work)
    usable = (n_rows // cfg.batch_species) * cfg.batch_species
    steps_per_epoch = max(1, usable // cfg.batch_species)
    rem_epochs = cfg.epochs - start_epoch + 1
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rem_epochs * steps_per_epoch)

    model.train()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()
        blocks = [np.arange(i, min(i + 8, n_rows)) for i in range(0, n_rows, 8)]
        rng.shuffle(blocks)
        perm = np.concatenate(blocks)[:usable]

        running_loss = 0.0
        n_steps = 0
        for start in range(0, usable, cfg.batch_species):
            batch_idx = perm[start : start + cfg.batch_species]
            sub = df_work.iloc[batch_idx]
            seqs_658 = sub["folmer_658"].tolist()

            views_a = [sample_amplicon_view(s, rng, "anchor_full") for s in seqs_658]
            views_b = [sample_amplicon_view(s, rng, "short_crop") for s in seqs_658]
            all_views = views_a + views_b

            sp_t = torch.tensor(np.concatenate([sub["sp_id"].to_numpy(), sub["sp_id"].to_numpy()]), device=device)
            gen_t = torch.tensor(np.concatenate([sub["gen_id"].to_numpy(), sub["gen_id"].to_numpy()]), device=device)

            input_ids, attn_mask = tokenizer(all_views, device=device)
            optimizer.zero_grad(set_to_none=True)
            z = model(input_ids, attn_mask)
            loss = hierarchical_supcon_loss(z, sp_t, gen_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_steps += 1

        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        dt = time.perf_counter() - t0
        print(f"  Epoch {epoch}/{cfg.epochs} | SupCon Loss={running_loss / max(1, n_steps):.4f} | {dt:.1f}s", flush=True)
        torch.save(
            {
                "epoch": epoch,
                "projector": {k: v.detach().cpu() for k, v in model.projector.state_dict().items()},
                "peft_state": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items() if "lora_" in k},
            },
            ckpt_file,
        )

    model.eval()
    return model


@torch.no_grad()
def embed_with_lora_model(
    model: AmpliconInvariantBarcodeBERT,
    sequences: list[str],
    batch_size: int = 128,
) -> np.ndarray:
    device = next(model.parameters()).device
    tokenizer = FastKmerBatchTokenizer()
    model.eval()
    vecs: list[np.ndarray] = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        n_b = len(batch)
        if n_b < batch_size:
            batch = batch + [batch[-1]] * (batch_size - n_b)
        ids, mask = tokenizer(batch, device=device)
        z = model(ids, mask)
        vecs.append(z.cpu().numpy()[:n_b])
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return np.vstack(vecs)
