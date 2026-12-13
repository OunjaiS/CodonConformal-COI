"""End-to-end CodonConformal-COI classifier: artefact gate, anchoring, features, calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .anchoring import ReferenceProfile, anchor_batch, fit_reference_profile
from .calibration import DEFAULT_ALPHA, DEFAULT_CONF_LEVEL, calibrate_and_assign
from .features import RANKS, rank_candidates_and_features
from .gate import GC_WEIGHT, STATUS_PASS, calibrate_numt_threshold, gate_status, numt_score, run_uchime_ref
from .kmer import UNASSIGNED, NaiveBayes8mer
from .translation import translate_table5

#: Query-window calibration profiles: name -> benchmark column.
AMPLICON_PROFILES = ("leray_313", "bf3_br2_418", "folmer_658")
FILTERED = "FILTERED_ARTEFACT"
REFERENCE_SPLIT = "ref_train"
CALIBRATION_PREFIX = "calib_"
#: Calibration splits holding only mitochondrial haplotypes of taxa absent from the reference set.
NUMT_CALIBRATION_SPLITS = ("calib_unseen_species", "calib_unseen_genus")
KMER_BOOTSTRAPS = 100
KMER_SEED = 2026


def choose_profile(seqs: list[str]) -> str:
    """Pick the calibration window from the median query length."""
    med = int(np.median([len(s) for s in seqs]))
    if med < 365:
        return "leray_313"
    if med < 520:
        return "bf3_br2_418"
    return "folmer_658"


@dataclass
class ClassifierSettings:
    alpha: float = DEFAULT_ALPHA
    conf_level: float = DEFAULT_CONF_LEVEL
    label_shift: bool = False
    profile: str = "auto"
    #: Weight of the GC1/GC2 term of the NUMT score; 0 keeps only the amino-acid term.
    numt_gc_weight: float = GC_WEIGHT
    #: Set thresholds on genus-grouped out-of-fold calibration probabilities instead of in-sample ones.
    cross_fit: bool = False


@dataclass
class ReferenceData:
    """Reference (``ref_train``) and calibration (``calib_*``) records of the benchmark table."""

    reference: pd.DataFrame
    calibration: pd.DataFrame
    profile: ReferenceProfile = field(init=False)

    def __post_init__(self) -> None:
        self.profile = fit_reference_profile(self.reference)

    @classmethod
    def from_parquet(cls, path: Path) -> ReferenceData:
        df = pd.read_parquet(path)
        ref = df[df["split_global"] == REFERENCE_SPLIT].reset_index(drop=True)
        cal = df[df["split_global"].str.startswith(CALIBRATION_PREFIX)].reset_index(drop=True)
        if ref.empty or cal.empty:
            raise ValueError(
                f"{path} has no '{REFERENCE_SPLIT}' or '{CALIBRATION_PREFIX}*' records in column 'split_global'"
            )
        return cls(ref, cal)


def classify(
    query_ids: list[str], query_seqs: list[str], data: ReferenceData, settings: ClassifierSettings
) -> tuple[pd.DataFrame, str]:
    """Run the full pipeline on query reads; returns the result table and the calibration profile used."""
    if len(query_ids) != len(query_seqs):
        raise ValueError("query_ids and query_seqs differ in length")
    profile_col = choose_profile(query_seqs) if settings.profile == "auto" else settings.profile
    if profile_col not in AMPLICON_PROFILES:
        raise ValueError(f"unknown amplicon profile {profile_col!r}; choose from {AMPLICON_PROFILES}")

    ref_df, cal_df, prof = data.reference, data.calibration, data.profile
    cal_in_ref = {r: cal_df[r].isin(set(ref_df[r])).to_numpy() for r in RANKS}
    ref_nt = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in ref_df["folmer_658"]], dtype=np.uint8)
    ref_aa = np.array(
        [np.frombuffer(translate_table5(s, frame=1)[0].encode("ascii"), dtype=np.uint8) for s in ref_df["folmer_658"]],
        dtype=np.uint8,
    )

    # Stage 1: artefact gate.
    numt_cal = cal_df[cal_df["split_global"].isin(NUMT_CALIBRATION_SPLITS)][profile_col].tolist()
    tau_numt = calibrate_numt_threshold(numt_cal, prof, gc_weight=settings.numt_gc_weight)
    stage1 = [numt_score(s, prof, settings.numt_gc_weight) for s in query_seqs]
    chimera = run_uchime_ref(ref_df, query_seqs)["uchime_flag"].to_numpy(dtype=bool)
    status = [gate_status(ff, bool(chimera[i]), sc, tau_numt) for i, (ff, sc, _) in enumerate(stage1)]

    # Stage 2: anchoring, codon features, 8-mer profile and calibrated assignment.
    cal_nt, cal_aa, _ = anchor_batch(cal_df[profile_col].tolist(), prof.log_pssm)
    q_nt, q_aa, _ = anchor_batch(query_seqs, prof.log_pssm)
    cal_preds, cal_feats = rank_candidates_and_features(ref_df, ref_nt, ref_aa, cal_nt, cal_aa)
    q_preds, q_feats = rank_candidates_and_features(ref_df, ref_nt, ref_aa, q_nt, q_aa)

    kmer = NaiveBayes8mer().fit(ref_df, seq_col="folmer_658")
    cal_kmer = kmer.predict(cal_df[profile_col].tolist(), n_boot=KMER_BOOTSTRAPS, cutoff=None, seed=KMER_SEED)
    q_kmer = kmer.predict(query_seqs, n_boot=KMER_BOOTSTRAPS, cutoff=None, seed=KMER_SEED)

    result = calibrate_and_assign(
        cal_preds,
        cal_feats,
        q_preds,
        q_feats,
        cal_df,
        cal_in_ref,
        cal_kmer,
        q_kmer,
        alpha=settings.alpha,
        conf_level=settings.conf_level,
        label_shift=settings.label_shift,
        cross_fit_groups=cal_df["genus"].to_numpy() if settings.cross_fit else None,
    )

    rows = []
    for i, qid in enumerate(query_ids):
        passed = status[i] == STATUS_PASS
        info = stage1[i][2]
        row = {
            "query_id": qid,
            "length_bp": len(query_seqs[i]),
            "inferred_folmer_offset": int(info["inferred_nt_offset"]),
            "span_codons": int(info["span_aa"]),
            "stage1_status": status[i],
            "s_numt_score": round(stage1[i][1], 4),
            "tau_numt_threshold": round(tau_numt, 4),
        }
        for r in RANKS:
            row[f"pred_{r}"] = result.assignments.loc[i, r] if passed else FILTERED
            row[f"prob_{r}"] = round(float(result.probabilities[r][i]), 4)
        rows.append(row)
    return pd.DataFrame(rows), profile_col


def dark_taxa_by_family(results: pd.DataFrame, query_seqs: list[str]) -> dict[str, list[tuple[str, str, str]]]:
    """Reads that passed the gate, were assigned a family but no species: family -> [(id, genus, sequence)]."""
    groups: dict[str, list[tuple[str, str, str]]] = {}
    for i, row in results.iterrows():
        if (
            row["stage1_status"] == STATUS_PASS
            and row["pred_species"] == UNASSIGNED
            and row["pred_family"] not in (UNASSIGNED, FILTERED)
        ):
            groups.setdefault(row["pred_family"], []).append((row["query_id"], row["pred_genus"], query_seqs[i]))
    return dict(sorted(groups.items()))
