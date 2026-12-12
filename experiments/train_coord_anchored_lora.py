"""Trains Coordinate-Anchored & Noise-Robust Multi-Amplicon Contrastive LoRA (Protocol A & Protocol B).

Unlike naive unaligned cropping (which shifts non-overlapping 4-mer token IDs when `offset mod 4 != 0`),
each training view (`658 bp` Folmer, `418 bp` BF3/BR2, `313 bp` Leray, or arbitrary `260-560 bp` window
with ±6 bp primer-trimming jitter and 0.5% sequencing substitution noise) is anchored onto the 658-bp
Folmer coordinate frame (`'N'*start + subseq + 'N'*(658-end)`).

This preserves exact 4-mer vocabulary phase and positional correspondence while adapting BarcodeBERT's
self-attention and projection head to partial 5'-masked mini-barcodes and realistic sequencing noise.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.lib.models.lora_contrastive import (  # noqa: E402
    AmpliconInvariantBarcodeBERT,
    FastKmerBatchTokenizer,
    hierarchical_supcon_loss,
)

_BASES = ("A", "C", "G", "T")


def sample_coord_anchored_noisy_view(seq_658: str, rng: np.random.Generator, mode: str) -> str:
    """Samples a coordinate-anchored Folmer view with realistic primer-trimming jitter & 0.5% base noise."""
    if mode == "full_anchor":
        start = int(rng.integers(0, 7))
        end = 658 - int(rng.integers(0, 4))
    else:
        u = rng.random()
        if u < 0.40:
            # Leray ~313 bp with ±6 bp primer-trimming jitter
            start = max(0, min(400, 345 + int(rng.integers(-6, 7))))
            end = 658 - int(rng.integers(0, 5))
        elif u < 0.78:
            # BF3/BR2 ~418 bp with ±6 bp primer-trimming jitter
            start = max(0, min(300, 240 + int(rng.integers(-6, 7))))
            end = 658 - int(rng.integers(0, 5))
        else:
            crop_len = int(rng.integers(250, 560))
            start = int(rng.integers(0, 658 - crop_len + 1))
            end = start + crop_len

    sub = list(seq_658[start:end])
    # Inject 0.4% random sequencing error on 50% of augmented views for error robustness
    if rng.random() < 0.50 and len(sub) > 0:
        err_idx = np.where(rng.random(len(sub)) < 0.004)[0]
        for idx in err_idx:
            sub[idx] = _BASES[int(rng.integers(0, 4))]

    anchored = ("N" * start) + "".join(sub) + ("N" * max(0, 658 - end))
    return anchored[:658]


def train_coord_lora(ref_df: pd.DataFrame, out_ckpt: Path, epochs: int = 3, batch_species: int = 64, lr: float = 4e-4) -> None:
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    start_ep = 1
    model = AmpliconInvariantBarcodeBERT(proj_mid=384, target_modules=["query", "key", "value"]).to(device)
    if out_ckpt.exists():
        saved = torch.load(out_ckpt, map_location="cpu")
        done = int(saved.get("epoch", 0))
        model.projector.load_state_dict(saved["projector"])
        sd = model.encoder.state_dict()
        for k, v in saved["peft_state"].items():
            if k in sd:
                sd[k] = v.to(device)
        model.encoder.load_state_dict(sd)
        if done >= epochs:
            print(f"[Coord-LoRA] Loaded completed {done}-epoch checkpoint: {out_ckpt}", flush=True)
            return
        start_ep = done + 1

    torch.manual_seed(2026)
    rng = np.random.default_rng(2026 + start_ep)
    tok = FastKmerBatchTokenizer()

    df_w = ref_df.copy()
    df_w["sp_id"], _ = pd.factorize(df_w["species"])
    df_w["gen_id"], _ = pd.factorize(df_w["genus"])
    df_w = df_w.sort_values(["family", "genus", "species"]).reset_index(drop=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_rows = len(df_w)
    usable = (n_rows // batch_species) * batch_species
    steps = max(1, usable // batch_species)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(epochs - start_ep + 1) * steps)

    print(f"[Coord-LoRA] Training {out_ckpt.parent.name} on {device} ({len(df_w):,} seqs, {epochs} epochs)...", flush=True)
    model.train()
    for ep in range(start_ep, epochs + 1):
        t0 = time.perf_counter()
        blocks = [np.arange(i, min(i + 8, n_rows)) for i in range(0, n_rows, 8)]
        rng.shuffle(blocks)
        perm = np.concatenate(blocks)[:usable]

        loss_sum, n_st = 0.0, 0
        for s in range(0, usable, batch_species):
            sub = df_w.iloc[perm[s : s + batch_species]]
            seqs = sub["folmer_658"].tolist()
            va = [sample_coord_anchored_noisy_view(x, rng, "full_anchor") for x in seqs]
            vb = [sample_coord_anchored_noisy_view(x, rng, "short_crop") for x in seqs]
            ids, mask = tok(va + vb, device=device)
            sp_t = torch.tensor(np.concatenate([sub["sp_id"].to_numpy(), sub["sp_id"].to_numpy()]), device=device)
            gen_t = torch.tensor(np.concatenate([sub["gen_id"].to_numpy(), sub["gen_id"].to_numpy()]), device=device)

            opt.zero_grad(set_to_none=True)
            z = model(ids, mask)
            loss = hierarchical_supcon_loss(z, sp_t, gen_t, temperature=0.07, genus_weight=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_st += 1

        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        print(f"  Epoch {ep}/{epochs} | Coord-SupCon Loss={loss_sum / max(1, n_st):.4f} | {time.perf_counter() - t0:.1f}s", flush=True)
        torch.save(
            {
                "epoch": ep,
                "projector": {k: v.detach().cpu() for k, v in model.projector.state_dict().items()},
                "peft_state": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items() if "lora_" in k},
            },
            out_ckpt,
        )


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    train_coord_lora(ref_a, ROOT / "checkpoints/protocol_a_coord_lora/coord_lora.pt", epochs=3)

    ref_b = df[df["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    train_coord_lora(ref_b, ROOT / "checkpoints/protocol_b_coord_lora/coord_lora.pt", epochs=3)


if __name__ == "__main__":
    main()
