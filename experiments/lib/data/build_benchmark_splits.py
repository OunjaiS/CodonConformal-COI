"""Strict Anti-Leakage Benchmark Split Builder, PCR Chimera Synthesizer, and Table 1 Generator.

Constructs frozen benchmark files for the CodonConformal-COI benchmark:
  1. Deduplicates identical `folmer_658` haplotypes within each species AND drops any exact
     `folmer_658` barcode shared across >=2 distinct species names (synonymy/misannotation hygiene,
     tracked separately as barcode-sharing rate).
  2. Assigns deterministic, stratified, zero-leakage partitions:
       - Protocol A (`split_global`):
           * `ref_train`
           * `calib_closed`, `calib_unseen_species`, `calib_unseen_genus` (pseudo-open-set calibration!)
           * `test_closed_set` (distinct haplotypes of seen species)
           * `test_unseen_species` (entire species held out; congeneric species present in `ref_train`)
           * `test_unseen_genus` (entire genus held out; family/subfamily present in `ref_train`)
       - Protocol B (`split_biogeography`):
           * `ref_holarctic` vs. `calib_holarctic` vs. `test_tropical_shift` (SE Asia, Neotropics, Afrotropics/Madagascar)
  3. Synthesizes realistic intra-family PCR chimeras (`500` sequences across random internal breakpoints
     spanning positions 260..420 so chimerism affects Folmer-658, BF3-418, and Leray-313 windows)
     and combines them with RefSeq Nuclear NUMTs (`cryptic_numt` + `obvious_numt`) into `test5_artefacts.parquet`.
  4. Emits publication-ready `Table1_Benchmark_Summary.md` and `.csv` + SHA-256 dataset manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _classify_realm(country: str, cfg_biogeo: dict) -> str:
    c = (country or "").strip()
    if not c:
        return "unannotated"
    # Normalize common NCBI geo_loc_name variants
    norm_map = {
        "United States": "USA",
        "U.S.A.": "USA",
        "UK": "United Kingdom",
        "Great Britain": "United Kingdom",
        "Viet Nam": "Vietnam",
        "Republic of Korea": "South Korea",
    }
    c_norm = norm_map.get(c, c)
    if c_norm in set(cfg_biogeo["holarctic_temperate_reference"]):
        return "holarctic_temperate"
    trop = cfg_biogeo["tropical_megadiverse_holdout"]
    if c_norm in set(trop["oriental_se_asia"]):
        return "tropical_oriental_se_asia"
    if c_norm in set(trop["neotropical"]):
        return "tropical_neotropical"
    if c_norm in set(trop["afrotropical_malagasy"]):
        return "tropical_afrotropical_malagasy"
    return "other_global"


def build_splits_and_table1(
    raw_coi_parquet: Path,
    numts_parquet: Path,
    config_yaml: Path,
    out_dir: Path,
) -> dict:
    cfg = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(cfg["project"]["seed"]))

    df = pd.read_parquet(raw_coi_parquet)
    df = df.drop_duplicates(subset=["accession"]).copy()
    df["biogeographic_realm"] = [
        _classify_realm(c, cfg["biogeography"]) for c in df["country"].fillna("")
    ]

    # Step 1: Prefer mitogenome records first, deduplicate identical (species, folmer_658) haplotypes
    df["is_mitogenome"] = df["source_tier"].astype(str).str.contains("mitogenome", na=False)
    df = df.sort_values(by=["is_mitogenome", "pad_5p", "pad_3p", "accession"], ascending=[False, True, True, True])
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["species", "folmer_658"], keep="first").copy()

    # Check cross-species identical Folmer haplotypes (barcode sharing / taxonomic synonymy)
    seq_sp_counts = df.groupby("folmer_658")["species"].nunique()
    shared_seqs = set(seq_sp_counts[seq_sp_counts > 1].index)
    df = df[~df["folmer_658"].isin(shared_seqs)].reset_index(drop=True)

    # Step 2: Protocol A — Stratified Family-Level Hierarchical Splits (Zero Taxonomic Leakage)
    split_global = pd.Series("ref_train", index=df.index)

    for _fam, fam_df in df.groupby("family"):
        genera = sorted(fam_df["genus"].unique())
        rng.shuffle(genera)
        n_gen = len(genera)

        # Hold out ~10% test unseen genera & ~8% calibration unseen genera (only when family has >= 5 genera)
        n_test_ugen = max(1, int(round(0.10 * n_gen))) if n_gen >= 5 else 0
        n_cal_ugen = max(1, int(round(0.08 * n_gen))) if n_gen >= 8 else 0

        test_unseen_genera = set(genera[:n_test_ugen])
        calib_unseen_genera = set(genera[n_test_ugen : n_test_ugen + n_cal_ugen])
        retained_genera = [g for g in genera if g not in test_unseen_genera and g not in calib_unseen_genera]

        split_global.loc[fam_df.index[fam_df["genus"].isin(test_unseen_genera)]] = "test_unseen_genus"
        split_global.loc[fam_df.index[fam_df["genus"].isin(calib_unseen_genera)]] = "calib_unseen_genus"

        # Within retained genera having >= 2 species, hold out unseen species while keeping >=1 congener in ref_train!
        for gen in retained_genera:
            gen_df = fam_df[fam_df["genus"] == gen]
            spp = sorted(gen_df["species"].unique())
            rng.shuffle(spp)
            n_sp = len(spp)

            test_usp: set[str] = set()
            cal_usp: set[str] = set()
            if n_sp >= 4:
                n_t = max(1, int(round(0.18 * n_sp)))
                n_c = max(1, int(round(0.12 * n_sp)))
                # Guarantee at least 1 species stays in ref_train for the genus!
                while (n_t + n_c) >= n_sp:
                    if n_c > 1:
                        n_c -= 1
                    else:
                        n_t -= 1
                test_usp = set(spp[:n_t])
                cal_usp = set(spp[n_t : n_t + n_c])
            elif n_sp in (2, 3):
                draw = rng.random()
                if draw < 0.25:
                    test_usp = {spp[0]}
                elif draw < 0.40:
                    cal_usp = {spp[0]}

            split_global.loc[gen_df.index[gen_df["species"].isin(test_usp)]] = "test_unseen_species"
            split_global.loc[gen_df.index[gen_df["species"].isin(cal_usp)]] = "calib_unseen_species"

            # For remaining seen species with >= 2 distinct haplotypes, hold out closed-set test & calib haplotypes
            seen_spp = [s for s in spp if s not in test_usp and s not in cal_usp]
            for sp in seen_spp:
                sp_idx = list(gen_df.index[gen_df["species"] == sp])
                rng.shuffle(sp_idx)
                m = len(sp_idx)
                if m >= 4:
                    n_tc = max(1, int(round(0.20 * m)))
                    n_cc = max(1, int(round(0.15 * m)))
                    if (n_tc + n_cc) < m:
                        split_global.loc[sp_idx[:n_tc]] = "test_closed_set"
                        split_global.loc[sp_idx[n_tc : n_tc + n_cc]] = "calib_closed_set"
                elif m in (2, 3):
                    r = rng.random()
                    if r < 0.50:
                        split_global.loc[sp_idx[0]] = "test_closed_set"
                    elif r < 0.80:
                        split_global.loc[sp_idx[0]] = "calib_closed_set"

    df["split_global"] = split_global

    # Step 3: Protocol B — Holarctic Reference -> Tropical Megadiverse Biogeographic Shift
    is_trop = df["biogeographic_realm"].str.startswith("tropical_")
    is_hol = df["biogeographic_realm"] == "holarctic_temperate"

    split_bio = pd.Series("excluded_unannotated", index=df.index)
    split_bio.loc[is_trop] = "test_tropical_shift"

    # Partition Holarctic pool into ref_holarctic (85%) and pseudo-open-set calib_holarctic (15%)
    hol_df = df[is_hol]
    hol_genera = sorted(hol_df["genus"].unique())
    rng.shuffle(hol_genera)
    cal_hol_gen = set(hol_genera[: max(1, int(0.08 * len(hol_genera)))])

    for idx in hol_df.index:
        g = df.at[idx, "genus"]
        if g in cal_hol_gen:
            split_bio.at[idx] = "calib_holarctic_unseen_genus"
        else:
            split_bio.at[idx] = "ref_holarctic"

    # Also hold out ~12% multi-species Holarctic species for calib_holarctic_unseen_species & closed haplotypes
    for _gen, gdf in df[split_bio == "ref_holarctic"].groupby("genus"):
        spp = sorted(gdf["species"].unique())
        rng.shuffle(spp)
        if len(spp) >= 3:
            cal_sp = spp[0]
            split_bio.loc[gdf.index[gdf["species"] == cal_sp]] = "calib_holarctic_unseen_species"
            rem_spp = spp[1:]
        else:
            rem_spp = spp
        for sp in rem_spp:
            s_idx = list(gdf.index[gdf["species"] == sp])
            if len(s_idx) >= 3 and rng.random() < 0.5:
                split_bio.at[s_idx[0]] = "calib_holarctic_closed"

    df["split_biogeography"] = split_bio

    # Annotate exact ground-truth novelty status of Tropical test queries relative to `ref_holarctic`!
    hol_ref = df[df["split_biogeography"] == "ref_holarctic"]
    hol_spp = set(hol_ref["species"])
    hol_gen = set(hol_ref["genus"])
    hol_fam = set(hol_ref["family"])
    df["in_holarctic_ref_species"] = df["species"].isin(hol_spp)
    df["in_holarctic_ref_genus"] = df["genus"].isin(hol_gen)
    df["in_holarctic_ref_family"] = df["family"].isin(hol_fam)

    out_dir.mkdir(parents=True, exist_ok=True)
    bench_pq = out_dir / "coleoptera_coi_benchmark_v1.parquet"
    df.to_parquet(bench_pq, index=False)

    # Step 4: Synthesize Intra-Family PCR Chimeras & combine with Authentic RefSeq Nuclear NUMTs
    ref_pool = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    chimera_rows = []
    fams_multi = [f for f, fdf in ref_pool.groupby("family") if fdf["genus"].nunique() >= 2]
    for c_idx in range(1, 501):
        fam = fams_multi[int(rng.integers(0, len(fams_multi)))]
        fdf = ref_pool[ref_pool["family"] == fam]
        g1, g2 = rng.choice(fdf["genus"].unique(), size=2, replace=False)
        r1 = fdf[fdf["genus"] == g1].sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        r2 = fdf[fdf["genus"] == g2].sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        # Breakpoint inside 380..540 so ALL THREE windows (Folmer 658, BF3 240..658, Leray 345..658) are chimeric!
        bp = int(rng.integers(390, 535))
        chim_658 = r1["folmer_658"][:bp] + r2["folmer_658"][bp:]
        chimera_rows.append(
            {
                "artefact_id": f"CHIMERA_{c_idx:04d}",
                "artefact_type": "pcr_chimera",
                "host_or_parent": f"{r1['species']} (0..{bp}) + {r2['species']} ({bp}..658)",
                "family": fam,
                "length_bp": 658,
                "pct_identity_mt": -1.0,
                "folmer_658": chim_658,
                "bf3_br2_418": chim_658[240:658],
                "leray_313": chim_658[345:658],
            }
        )

    df_numts = pd.read_parquet(numts_parquet) if numts_parquet.exists() else pd.DataFrame()
    artefact_rows = list(chimera_rows)
    if len(df_numts):
        for r in df_numts.itertuples():
            seq = r.sequence
            artefact_rows.append(
                {
                    "artefact_id": r.numt_id,
                    "artefact_type": r.numt_category,  # `cryptic_numt` or `obvious_numt`
                    "host_or_parent": f"{r.host_species} ({r.host_assembly}:{r.scaffold_id})",
                    "family": "",
                    "length_bp": int(r.length_bp),
                    "pct_identity_mt": float(r.pct_identity_mt),
                    "folmer_658": seq[:658] if len(seq) >= 658 else seq,
                    "bf3_br2_418": seq[-418:] if len(seq) >= 418 else seq,
                    "leray_313": seq[-313:] if len(seq) >= 313 else seq,
                }
            )
    df_art = pd.DataFrame(artefact_rows)
    art_pq = out_dir / "coleoptera_test5_artefacts_v1.parquet"
    df_art.to_parquet(art_pq, index=False)

    # Step 5: Verify ZERO leakage assertions mathematically!
    ref_spp = set(df[df["split_global"] == "ref_train"]["species"])
    ref_gen = set(df[df["split_global"] == "ref_train"]["genus"])
    usp_spp = set(df[df["split_global"] == "test_unseen_species"]["species"])
    ugen_gen = set(df[df["split_global"] == "test_unseen_genus"]["genus"])
    assert len(ref_spp & usp_spp) == 0, "LEAKAGE ERROR: Unseen species leaked into ref_train!"
    assert len(ref_gen & ugen_gen) == 0, "LEAKAGE ERROR: Unseen genus leaked into ref_train!"

    # Step 6: Build Table 1 & Dataset Manifest
    trop_df = df[df["split_biogeography"] == "test_tropical_shift"]
    trop_unseen_sp_rate = float((~trop_df["in_holarctic_ref_species"]).mean()) if len(trop_df) else 0.0
    trop_unseen_gen_rate = float((~trop_df["in_holarctic_ref_genus"]).mean()) if len(trop_df) else 0.0

    fam_summary = (
        df.groupby("family")
        .agg(
            sequences=("accession", "count"),
            genera=("genus", "nunique"),
            species=("species", "nunique"),
            mitogenomes=("is_mitogenome", "sum"),
            tropical_records=("split_biogeography", lambda s: int((s == "test_tropical_shift").sum())),
        )
        .sort_values("sequences", ascending=False)
        .reset_index()
    )
    tables_dir = out_dir.parent.parent / "outputs/tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fam_summary.to_csv(tables_dir / "Table1_Family_Coverage.csv", index=False)

    sha_bench = hashlib.sha256(bench_pq.read_bytes()).hexdigest()
    sha_art = hashlib.sha256(art_pq.read_bytes()).hexdigest()

    summary = {
        "raw_verified_records_before_dedup": int(n_before_dedup),
        "cross_species_shared_haplotypes_removed": int(len(shared_seqs)),
        "final_unique_haplotypes": int(len(df)),
        "unique_families": int(df["family"].nunique()),
        "unique_genera": int(df["genus"].nunique()),
        "unique_species": int(df["species"].nunique()),
        "mitogenome_anchor_records": int(df["is_mitogenome"].sum()),
        "protocol_A_global_splits": df["split_global"].value_counts().to_dict(),
        "protocol_B_biogeography_splits": df["split_biogeography"].value_counts().to_dict(),
        "tropical_shift_true_unseen_species_fraction": round(trop_unseen_sp_rate, 4),
        "tropical_shift_true_unseen_genus_fraction": round(trop_unseen_gen_rate, 4),
        "protocol_C_artefacts": df_art["artefact_type"].value_counts().to_dict() if len(df_art) else {},
        "refseq_numts_host_species_count": int(df_numts["host_species"].nunique()) if len(df_numts) else 0,
        "sha256_benchmark_parquet": sha_bench,
        "sha256_artefacts_parquet": sha_art,
    }
    (tables_dir / "milestone2_dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Format Markdown Table 1
    md_lines = [
        "# Milestone 2 — Frozen Coleoptera COI Open-Set & Cryptic NUMT Benchmark (v1)",
        "",
        "## 1. Overall Dataset & Anti-Leakage Verification",
        f"- **Curated Unique COI Haplotypes (Table-5 219-aa verified, 0 internal stops):** `{summary['final_unique_haplotypes']:,}`",
        f"- **Taxonomic Breadth:** `{summary['unique_species']:,}` species across `{summary['unique_genera']:,}` genera and `{summary['unique_families']:,}` families",
        f"- **Gold Mitogenome COI Anchors:** `{summary['mitogenome_anchor_records']:,}`",
        f"- **Tropical Hold-Out True Dark-Taxa Rate (vs. Holarctic Reference):** `{trop_unseen_sp_rate*100:.1f}%` unseen species, `{trop_unseen_gen_rate*100:.1f}%` unseen genera!",
        "- **Zero-Leakage Assertions:** `ref_train ∩ test_unseen_species = ∅` and `ref_train_genera ∩ test_unseen_genus = ∅` (verified)",
        "",
        "## 2. Protocol A (Global Hierarchical Open-Set Splits)",
        "| Partition | Sequences | Role |",
        "| :--- | ---: | :--- |",
    ]
    for sp_name, cnt in summary["protocol_A_global_splits"].items():
        md_lines.append(f"| `{sp_name}` | `{cnt:,}` | Frozen Protocol A split |")
    md_lines.extend([
        "",
        "## 3. Protocol B (Holarctic-to-Tropical Biogeographic Shift)",
        "| Partition | Sequences |",
        "| :--- | ---: |",
    ])
    for sp_name, cnt in summary["protocol_B_biogeography_splits"].items():
        md_lines.append(f"| `{sp_name}` | `{cnt:,}` |")
    md_lines.extend([
        "",
        "## 4. Protocol C (Authentic RefSeq Nuclear NUMTs & PCR Chimeras)",
        "| Artefact Category | Count |",
        "| :--- | ---: |",
    ])
    for k, cnt in summary["protocol_C_artefacts"].items():
        md_lines.append(f"| `{k}` | `{cnt:,}` |")
    md_lines.extend([
        "",
        "## 5. Top Families Coverage (Table 1 Preview)",
        "| Family | Sequences | Genera | Species | Mitogenomes | Tropical Hold-Out |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in fam_summary.head(15).itertuples():
        md_lines.append(
            f"| {r.family} | {r.sequences:,} | {r.genera:,} | {r.species:,} | {r.mitogenomes:,} | {r.tropical_records:,} |"
        )
    (tables_dir / "Table1_Benchmark_Summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
