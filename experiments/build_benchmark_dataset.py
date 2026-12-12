"""Master Milestone 2 Pipeline: Full Public Data Harvest, RefSeq NUMT Mining, and Frozen Benchmark Splits.

Executes end-to-end with incremental Parquet checkpoints and < 1.5 GB total disk footprint:
  Stage 1: Harvest all 702 RefSeq Coleoptera mitogenomes + stratified GenBank complete mitogenomes,
           complete Tropical Megadiverse Coleoptera COI (24 countries across SE Asia, Neotropics,
           Afrotropics/Madagascar), and multi-era stratified Holarctic/Global COI across 12 major families.
  Stage 2: Stream all 27 NCBI RefSeq Coleoptera nuclear genome assemblies one-by-one to extract
           authentic nuclear-embedded cryptic & obvious NUMTs (0 temp disk bloat).
  Stage 3: Construct strict zero-leakage hierarchical & biogeographic benchmark splits + intra-family
           PCR chimeras + SHA-256 dataset manifest & Table 1 summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from experiments.lib.data import ncbi_eutils  # noqa: E402
from experiments.lib.data.build_benchmark_splits import build_splits_and_table1  # noqa: E402
from experiments.lib.data.fetch_ncbi_coleoptera import harvest_uid_batches  # noqa: E402
from experiments.lib.data.mine_refseq_numts import mine_numts_from_assemblies  # noqa: E402

COI_BASE = (
    '(COX1[Gene Name] OR COI[Gene Name] OR CO1[Gene Name] OR "cytochrome c oxidase subunit I"[Title] '
    'OR "cytochrome oxidase subunit 1"[Title]) AND mitochondrion[Filter] AND 645:1650[SLEN] '
    'NOT "sp."[Title] NOT "unidentified"[Title] NOT "environmental"[Title]'
)


def run_stage1_coi_harvest(cfg: dict, interim_dir: Path) -> Path:
    merged_pq = interim_dir / "all_harvested_coleoptera_coi.parquet"
    seen_uids: set[str] = set()
    tier_dfs: list[pd.DataFrame] = []

    # 1A. All RefSeq Mitogenomes (702 records) + up to 900 additional GenBank Complete Mitogenomes
    t1_pq = interim_dir / "tier1_mitogenomes.parquet"
    if t1_pq.exists():
        df_t1 = pd.read_parquet(t1_pq)
        print(f"[Stage 1A] Loaded cached Tier 1 mitogenomes: {len(df_t1):,} records.", flush=True)
    else:
        uids_refseq, _ = ncbi_eutils.esearch(
            "nuccore",
            "Coleoptera[Organism] AND mitochondrion[Filter] AND refseq[Filter] AND 12000:25000[SLEN]",
            retmax=1000,
        )
        uids_gb_mt, _ = ncbi_eutils.esearch(
            "nuccore",
            "Coleoptera[Organism] AND mitochondrion[Filter] NOT refseq[Filter] AND 12000:25000[SLEN]",
            retmax=900,
        )
        mt_uids = list(dict.fromkeys(uids_refseq + uids_gb_mt))
        seen_uids.update(mt_uids)
        print(f"[Stage 1A] Harvesting {len(mt_uids):,} complete Coleoptera mitogenomes...", flush=True)
        df_t1 = harvest_uid_batches(mt_uids, source_tier="tier1_mitogenome", batch_size=40, checkpoint_parquet=t1_pq)
    tier_dfs.append(df_t1)

    # 1B. Complete Tropical Megadiverse Coleoptera COI across all 24 Tropical countries
    t2a_pq = interim_dir / "tier2a_tropical_coi.parquet"
    if t2a_pq.exists():
        df_t2a = pd.read_parquet(t2a_pq)
        print(f"[Stage 1B] Loaded cached Tier 2A tropical COI: {len(df_t2a):,} records.", flush=True)
    else:
        trop_cfg = cfg["biogeography"]["tropical_megadiverse_holdout"]
        trop_countries = (
            trop_cfg["oriental_se_asia"] + trop_cfg["neotropical"] + trop_cfg["afrotropical_malagasy"]
        )
        trop_uids: list[str] = []
        for country in trop_countries:
            q = f'Coleoptera[Organism] AND {COI_BASE} AND "{country}"[All Fields]'
            ids, total = ncbi_eutils.esearch("nuccore", q, retmax=1200)
            new_ids = [u for u in ids if u not in seen_uids]
            seen_uids.update(new_ids)
            trop_uids.extend(new_ids)
            print(f"  [Tropical Search] {country}: {total:,} matched, +{len(new_ids):,} queued", flush=True)
        print(f"[Stage 1B] Harvesting {len(trop_uids):,} Tropical Coleoptera COI records...", flush=True)
        df_t2a = harvest_uid_batches(
            trop_uids, source_tier="tier2a_tropical_coi", batch_size=120, checkpoint_parquet=t2a_pq
        )
    tier_dfs.append(df_t2a)

    # 1C. Stratified Multi-Era Holarctic & Global Reference across 12 Major Families
    t2b_pq = interim_dir / "tier2b_stratified_families_coi.parquet"
    if t2b_pq.exists():
        df_t2b = pd.read_parquet(t2b_pq)
        print(f"[Stage 1C] Loaded cached Tier 2B family-stratified COI: {len(df_t2b):,} records.", flush=True)
    else:
        eras = ["2000:2013[PDAT]", "2014:2017[PDAT]", "2018:2021[PDAT]", "2022:2026[PDAT]"]
        fam_uids: list[str] = []
        for fam in cfg["taxonomy"]["major_families"]:
            fam_added = 0
            for era in eras:
                q = f"{fam}[Organism] AND {COI_BASE} AND {era}"
                ids, _ = ncbi_eutils.esearch("nuccore", q, retmax=300)
                new_ids = [u for u in ids if u not in seen_uids]
                seen_uids.update(new_ids)
                fam_uids.extend(new_ids)
                fam_added += len(new_ids)
            print(f"  [Family Search] {fam}: +{fam_added:,} multi-era UIDs queued", flush=True)
        print(f"[Stage 1C] Harvesting {len(fam_uids):,} stratified 12-family COI records...", flush=True)
        df_t2b = harvest_uid_batches(
            fam_uids, source_tier="tier2b_family_coi", batch_size=180, checkpoint_parquet=t2b_pq
        )
    tier_dfs.append(df_t2b)

    df_all = pd.concat(tier_dfs, ignore_index=True).drop_duplicates(subset=["accession"])
    merged_pq.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(merged_pq, index=False)
    print(
        f"[Stage 1 Complete] Total verified COI records merged: {len(df_all):,} "
        f"({df_all['species'].nunique():,} species, {df_all['genus'].nunique():,} genera, {df_all['family'].nunique():,} families).",
        flush=True,
    )
    return merged_pq


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--max-assemblies", type=int, default=30)
    args = parser.parse_args()

    cfg_path = ROOT / "configs/experiment_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    interim_dir = ROOT / "data/interim"
    processed_dir = ROOT / "data/processed"
    merged_coi_pq = interim_dir / "all_harvested_coleoptera_coi.parquet"
    numts_pq = processed_dir / "coleoptera_refseq_nuclear_numts_v1.parquet"

    if args.stage in ("1", "all"):
        merged_coi_pq = run_stage1_coi_harvest(cfg, interim_dir)

    if args.stage in ("2", "all"):
        mine_numts_from_assemblies(merged_coi_pq, numts_pq, max_assemblies=args.max_assemblies)

    if args.stage in ("3", "all"):
        summary = build_splits_and_table1(merged_coi_pq, numts_pq, cfg_path, processed_dir)
        print("\n=== MILESTONE 2 COMPLETE ===", flush=True)
        for k, v in summary.items():
            print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
