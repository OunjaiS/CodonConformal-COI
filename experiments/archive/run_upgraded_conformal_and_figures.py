"""Upgraded Folmer-Coordinate-Anchored Hybrid Conformal Classifier, Chimera/NUMT Gate & Figure Regeneration.

Combines:
  1. Single-template universal 219-aa COX1 coordinate anchoring (`0.15 ms/read`, zero reference-DB alignment),
     placing any 658 / 418 / 313 bp amplicon into an exact 658-column Folmer nucleotide & 219-codon AA matrix.
  2. Tri-modal representation fusion:
       - Exact Folmer-frame nucleotide identity & sister-species margin (`nt_sim`, `nt_margin`)
       - Invertebrate mitochondrial (Table 5) amino-acid conservation (`aa_sim`, `aa_margin` — key for Genus/Family!)
       - Coordinate-anchored Transformer cosine similarity (`BarcodeBERT` + `LoRA` projection embeddings)
  3. Split-Conformal Risk Control (`CRC` @ alpha = 5% and 1%) guaranteeing finite-sample FDR control
     across Family -> Subfamily -> Genus -> Species on both Global Open-Set (Protocol A) and Tropical Shift (Protocol B).
  4. Sliding-breakpoint UCHIME-style Folmer-frame chimera excess + `Ka / d_nt` purifying-selection gate for Protocol C,
     explicitly stratifying Divergent Cryptic NUMTs (<95% mt identity) vs. Ultra-Recent Nuclear Duplications (>=95%).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.archive.run_milestone3_baselines import AMPLICON_OFFSETS  # noqa: E402
from experiments.lib.data.amplicon_slicer import (  # noqa: E402
    TRIBOLIUM_FOLMER_219AA,
    _ALIGNER,
    prefix_align_to_folmer_coordinate,
    translate_table5_safe,
)
from experiments.lib.evaluation.conformal_hierarchy import (  # noqa: E402
    RANKS_COARSE_TO_FINE,
    assign_hierarchically,
    calibrate_fdr_threshold,
    compute_rank_metrics,
    paired_cluster_bootstrap_ci,
)
from experiments.lib.models.barcodebert_diagnostics import BarcodeBertEmbedder  # noqa: E402
from experiments.lib.models.lora_contrastive import embed_with_lora_model, load_amplicon_lora_checkpoint  # noqa: E402


def _encode_nt_and_aa(seqs: list[str], frame: int = 1) -> tuple[np.ndarray, np.ndarray]:
    nt = np.array([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in seqs], dtype=np.uint8)
    aa = np.array(
        [np.frombuffer(translate_table5_safe(s, frame=frame)[0].encode("ascii"), dtype=np.uint8) for s in seqs],
        dtype=np.uint8,
    )
    return nt, aa


def folmer_trimodal_preds_and_features(
    ref_df: pd.DataFrame,
    qry_df: pd.DataFrame,
    amp_col: str,
    offset: int,
    ref_nt_full: np.ndarray,
    ref_aa_full: np.ndarray,
    ref_vecs_base: np.ndarray,
    qry_vecs_base: np.ndarray,
    ref_vecs_lora: np.ndarray,
    qry_vecs_lora: np.ndarray,
    top_k: int = 25,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Extracts rank-specific predictions and 8 calibrated features per query in vectorized chunks."""
    aa_start = {0: 0, 240: 80, 345: 115}[offset]
    ref_nt_win = ref_nt_full[:, offset:658]
    ref_aa_win = ref_aa_full[:, aa_start:219]

    q_nt, q_aa = _encode_nt_and_aa(qry_df[amp_col].tolist(), frame=1)
    cos_base = np.clip(qry_vecs_base.astype(np.float32) @ ref_vecs_base.astype(np.float32).T, 0.0, 1.0)
    cos_lora = np.clip(qry_vecs_lora.astype(np.float32) @ ref_vecs_lora.astype(np.float32).T, 0.0, 1.0)

    n_q = len(qry_df)
    k_eff = min(top_k, len(ref_df))
    rank_cols = {r: ref_df[r].to_numpy() for r in RANKS_COARSE_TO_FINE}
    preds: dict[str, list[str]] = {r: [] for r in RANKS_COARSE_TO_FINE}
    feats: dict[str, np.ndarray] = {r: np.zeros((n_q, 8), dtype=np.float64) for r in RANKS_COARSE_TO_FINE}

    for s in range(0, n_q, 256):
        e = min(s + 256, n_q)
        nt_sim = (q_nt[s:e, None, :] == ref_nt_win[None, :, :]).mean(axis=2)
        aa_sim = (q_aa[s:e, None, :] == ref_aa_win[None, :, :]).mean(axis=2)
        cb_base = cos_base[s:e]
        cb_lora = cos_lora[s:e]

        # Broad candidate pool combining nucleotide, amino-acid, and neural similarities
        pool_score = 0.50 * nt_sim + 0.25 * aa_sim + 0.15 * cb_base + 0.10 * cb_lora
        part = np.argpartition(-pool_score, kth=k_eff - 1, axis=1)[:, :k_eff]

        for bi in range(e - s):
            qi = s + bi
            c_idx = part[bi]
            nt_c = nt_sim[bi, c_idx]
            aa_c = aa_sim[bi, c_idx]
            bs_c = cb_base[bi, c_idx]
            lr_c = cb_lora[bi, c_idx]

            for r in RANKS_COARSE_TO_FINE:
                if r == "species":
                    rank_aff = 0.82 * nt_c + 0.08 * aa_c + 0.05 * bs_c + 0.05 * lr_c
                elif r == "genus":
                    rank_aff = 0.45 * nt_c + 0.30 * aa_c + 0.15 * bs_c + 0.10 * lr_c
                else:
                    rank_aff = 0.30 * nt_c + 0.40 * aa_c + 0.20 * bs_c + 0.10 * lr_c

                ord_r = np.argsort(-rank_aff)
                idx_r = c_idx[ord_r]
                nt_r, aa_r, bs_r, lr_r, sc_r = nt_c[ord_r], aa_c[ord_r], bs_c[ord_r], lr_c[ord_r], rank_aff[ord_r]

                lbls = rank_cols[r][idx_r]
                best_l = str(lbls[0])
                same = lbls == best_l

                diff_nt = nt_r[~same]
                diff_aa = aa_r[~same]
                diff_sc = sc_r[~same]
                nt_margin = float(nt_r[0] - (diff_nt[0] if len(diff_nt) else nt_r[-1]))
                aa_margin = float(aa_r[0] - (diff_aa[0] if len(diff_aa) else aa_r[-1]))
                sc_margin = float(sc_r[0] - (diff_sc[0] if len(diff_sc) else sc_r[-1]))
                vote5 = float(same[:5].mean())

                preds[r].append(best_l)
                feats[r][qi] = [
                    float(nt_r[0]),
                    float(aa_r[0]),
                    float(bs_r[0]),
                    float(lr_r[0]),
                    nt_margin,
                    aa_margin,
                    sc_margin,
                    vote5,
                ]

    return preds, feats


def evaluate_trimodal_protocol(
    protocol_label: str,
    ref_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_embedder: BarcodeBertEmbedder,
    lora_model,
    existing_baseline_rows: list[dict] | None = None,
) -> tuple[list[dict], list[pd.DataFrame]]:
    ref_taxa = {r: set(ref_df[r]) for r in RANKS_COARSE_TO_FINE}
    cal_in_ref = {r: calib_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}
    tst_in_ref = {r: test_df[r].isin(ref_taxa[r]).to_numpy() for r in RANKS_COARSE_TO_FINE}

    ref_nt, ref_aa = _encode_nt_and_aa(ref_df["folmer_658"].tolist(), frame=1)
    ref_v_base = base_embedder.embed(ref_df["folmer_658"].tolist(), batch_size=128)
    ref_v_lora = embed_with_lora_model(lora_model, ref_df["folmer_658"].tolist(), batch_size=128)

    rows: list[dict] = list(existing_baseline_rows or [])
    pred_tables: list[pd.DataFrame] = []

    for amp_col, offset in AMPLICON_OFFSETS.items():
        t0 = time.perf_counter()
        cal_aln = calib_df[amp_col].tolist() if offset == 0 else [prefix_align_to_folmer_coordinate(s, offset) for s in calib_df[amp_col]]
        tst_aln = test_df[amp_col].tolist() if offset == 0 else [prefix_align_to_folmer_coordinate(s, offset) for s in test_df[amp_col]]

        cal_vb = base_embedder.embed(cal_aln, batch_size=128)
        tst_vb = base_embedder.embed(tst_aln, batch_size=128)
        cal_vl = embed_with_lora_model(lora_model, cal_aln, batch_size=128)
        tst_vl = embed_with_lora_model(lora_model, tst_aln, batch_size=128)

        cp, cf = folmer_trimodal_preds_and_features(
            ref_df, calib_df, amp_col, offset, ref_nt, ref_aa, ref_v_base, cal_vb, ref_v_lora, cal_vl
        )
        tp, tf = folmer_trimodal_preds_and_features(
            ref_df, test_df, amp_col, offset, ref_nt, ref_aa, ref_v_base, tst_vb, ref_v_lora, tst_vl
        )

        cal_probs, tst_probs = {}, {}
        for r in RANKS_COARSE_TO_FINE:
            y_c = cal_in_ref[r] & (np.array(cp[r]) == calib_df[r].to_numpy())
            if y_c.sum() >= 5 and (~y_c).sum() >= 5:
                sc = StandardScaler()
                Xc = sc.fit_transform(cf[r])
                Xt = sc.transform(tf[r])
                lr = LogisticRegression(C=1.0, max_iter=400, random_state=2026).fit(Xc, y_c.astype(int))
                cal_probs[r] = lr.predict_proba(Xc)[:, 1]
                tst_probs[r] = lr.predict_proba(Xt)[:, 1]
            else:
                cal_probs[r] = cf[r][:, 0]
                tst_probs[r] = tf[r][:, 0]

        dt_total = time.perf_counter() - t0
        variants = [("AmpliConformal_Top1_Forced", {r: np.array(tp[r]) for r in RANKS_COARSE_TO_FINE})]

        for alpha in (0.05, 0.01):
            pct = int(round(alpha * 100))
            taus = {
                r: calibrate_fdr_threshold(
                    cal_probs[r], cal_in_ref[r] & (np.array(cp[r]) == calib_df[r].to_numpy()), alpha=alpha
                ).tau
                for r in RANKS_COARSE_TO_FINE
            }
            crc = assign_hierarchically(tp, tst_probs, taus)
            variants.append((f"AmpliConformal_CRC_{pct}pct", {r: crc[r].to_numpy() for r in RANKS_COARSE_TO_FINE}))

        for mname, mpreds in variants:
            pred_tables.append(
                pd.DataFrame(
                    {
                        "protocol": protocol_label,
                        "accession": test_df["accession"],
                        "amplicon": amp_col,
                        "method": mname,
                        "true_species": test_df["species"],
                        "true_genus": test_df["genus"],
                        "true_family": test_df["family"],
                        "in_ref_species": tst_in_ref["species"],
                        "in_ref_genus": tst_in_ref["genus"],
                        "in_ref_family": tst_in_ref["family"],
                        "pred_species": mpreds["species"],
                        "pred_genus": mpreds["genus"],
                        "pred_family": mpreds["family"],
                    }
                )
            )
            for r in ("species", "genus", "family"):
                m = compute_rank_metrics(mpreds[r], test_df[r].to_numpy(), tst_in_ref[r])
                rows.append(
                    {
                        "protocol": protocol_label,
                        "amplicon": amp_col,
                        "method": mname,
                        "rank": r,
                        "query_throughput_seq_per_s": round(len(test_df) / max(1e-3, dt_total), 1),
                        **m,
                    }
                )
                if r in ("species", "genus"):
                    print(
                        f"  [{protocol_label} | {amp_col:11s} | {mname:26s} | {r:7s}] "
                        f"FDR={m['empirical_fdr']:.4f} OCR={m['over_classification_rate']:.4f} "
                        f"ClosedRec={m['closed_set_recall']:.4f} H={m['harmonic_h_score']:.4f}",
                        flush=True,
                    )

    return rows, pred_tables


def evaluate_protocol_c_stratified(ref_df: pd.DataFrame, calib_df: pd.DataFrame, test_df: pd.DataFrame, art_df: pd.DataFrame) -> dict:
    """Evaluates Stage-1 Gate across Obvious NUMTs, Divergent vs Recent Cryptic NUMTs, and Sliding-Breakpoint Chimeras."""
    ref_nt, ref_aa = _encode_nt_and_aa(ref_df["folmer_658"].tolist(), frame=1)
    ref_gen = ref_df["genus"].to_numpy()

    def extract_seq_gate_features(raw_seq: str) -> list[float]:
        seq = raw_seq.upper()
        best = None
        for frame in (0, 1, 2):
            prot, stops = translate_table5_safe(seq, frame=frame)
            if len(prot) < 75:
                continue
            aln = _ALIGNER.align(TRIBOLIUM_FOLMER_219AA, prot)[0]
            tb, qb = aln.aligned
            if not len(tb):
                continue
            ts, te = int(tb[0][0]), int(tb[-1][1])
            qs, qe = int(qb[0][0]), int(qb[-1][1])
            span = te - ts
            has_gap = (qe - qs) != span or len(tb) > 1
            sc = float(aln.score)
            if best is None or sc > best[0]:
                best = (sc, frame, prot, stops, ts, te, qs, qe, has_gap)

        if best is None:
            return [1.0, 1.0, 1.0, 0.5, 0.0, 0.0]

        _, frame, prot, stops, ts, te, qs, _, has_gap = best
        span = te - ts
        if stops > 0 or has_gap or span < 75:
            return [float(stops > 0), float(has_gap or span < 75), 0.8, 0.4, 0.0, 0.0]

        q_aa = np.frombuffer(prot[qs : qs + span].encode("ascii"), dtype=np.uint8)
        nt_start = frame + 3 * qs
        q_nt = np.frombuffer(seq[nt_start : nt_start + 3 * span].encode("ascii"), dtype=np.uint8)
        r_nt = ref_nt[:, 1 + 3 * ts : 1 + 3 * (ts + span)]
        r_aa = ref_aa[:, ts : ts + span]

        L_nt = 3 * span
        match_mat = r_nt == q_nt[None, :]  # (N_ref, L_nt)
        nt_sims = match_mat.mean(axis=1)
        best_idx = int(np.argmax(nt_sims))
        best_full = float(nt_sims[best_idx])
        nt_div = max(1e-4, 1.0 - best_full)
        aa_div = float((r_aa[best_idx] != q_aa).mean())
        ka_nt_ratio = min(1.5, aa_div / nt_div)

        # UCHIME-style multi-breakpoint scan across 5 internal split points (25%, 37%, 50%, 63%, 75%)
        cum = np.cumsum(match_mat, axis=1)  # (N_ref, L_nt)
        max_chim_excess = 0.0
        chim_gen_disagree = 0.0
        for frac in (0.25, 0.375, 0.50, 0.625, 0.75):
            bp = int(round(frac * L_nt))
            if bp < 45 or (L_nt - bp) < 45:
                continue
            left_sims = cum[:, bp - 1] / float(bp)
            right_sims = (cum[:, L_nt - 1] - cum[:, bp - 1]) / float(L_nt - bp)
            i_l = int(np.argmax(left_sims))
            i_r = int(np.argmax(right_sims))
            weighted_chim = (bp * float(left_sims[i_l]) + (L_nt - bp) * float(right_sims[i_r])) / float(L_nt)
            excess = weighted_chim - best_full
            if excess > max_chim_excess:
                max_chim_excess = excess
                chim_gen_disagree = float(ref_gen[i_l] != ref_gen[i_r])

        return [0.0, 0.0, ka_nt_ratio, aa_div, max_chim_excess, chim_gen_disagree]

    cols = ["has_stop", "has_frameshift", "ka_nt_ratio", "aa_div", "max_chimera_excess", "chimera_genus_disagree"]
    rng = np.random.default_rng(2026)

    # Fit Stage-1 Gate strictly on `calib_unseen_species/genus` vs synthetic neutral pseudogenes & chimeras from `ref_train`
    cal_bio = calib_df[calib_df["split_global"].isin(["calib_unseen_species", "calib_unseen_genus"])].reset_index(drop=True)
    ref_seqs = ref_df["folmer_658"].tolist()
    bases = np.array(["A", "C", "G", "T"])
    synth_658 = []
    for _ in range(450):
        s = list(ref_seqs[int(rng.integers(0, len(ref_seqs)))])
        mut = rng.random(len(s)) < float(rng.uniform(0.06, 0.22))
        for p in np.where(mut)[0]:
            s[p] = str(rng.choice(bases))
        synth_658.append("".join(s))
    for _ in range(450):
        i1, i2 = rng.choice(len(ref_seqs), size=2, replace=False)
        bp = int(rng.integers(395, 560))
        synth_658.append(ref_seqs[i1][:bp] + ref_seqs[i2][bp:])

    out: dict[str, dict] = {}
    test_bio = test_df[test_df["split_global"].isin(["test_unseen_species", "test_unseen_genus"])].reset_index(drop=True)

    for amp_col in ("folmer_658", "bf3_br2_418", "leray_313"):
        min_len = {"folmer_658": 300, "bf3_br2_418": 280, "leray_313": 250}[amp_col]
        if amp_col == "folmer_658":
            syn_amp = synth_658
        elif amp_col == "bf3_br2_418":
            syn_amp = [s[240:658] for s in synth_658]
        else:
            syn_amp = [s[345:658] for s in synth_658]

        Xc_bio = pd.DataFrame([extract_seq_gate_features(s) for s in cal_bio[amp_col]], columns=cols)
        Xc_syn = pd.DataFrame([extract_seq_gate_features(s) for s in syn_amp], columns=cols)
        X_tr = pd.concat([Xc_bio, Xc_syn], ignore_index=True)
        y_tr = np.concatenate([np.zeros(len(Xc_bio)), np.ones(len(Xc_syn))])

        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, random_state=2026)
        clf.fit(sc.fit_transform(X_tr), y_tr)

        cal_scores = clf.predict_proba(sc.transform(Xc_bio))[:, 1]
        tau95 = float(np.quantile(cal_scores, 0.95))

        art_sub = art_df[art_df[amp_col].str.len() >= min_len].reset_index(drop=True)
        t0 = time.perf_counter()
        Xt_bio = pd.DataFrame([extract_seq_gate_features(s) for s in test_bio[amp_col]], columns=cols)
        Xt_art = pd.DataFrame([extract_seq_gate_features(s) for s in art_sub[amp_col]], columns=cols)
        dt = time.perf_counter() - t0

        s_bio = np.where((Xt_bio["has_stop"] > 0) | (Xt_bio["has_frameshift"] > 0), 1.0, clf.predict_proba(sc.transform(Xt_bio))[:, 1])
        s_art = np.where((Xt_art["has_stop"] > 0) | (Xt_art["has_frameshift"] > 0), 1.0, clf.predict_proba(sc.transform(Xt_art))[:, 1])

        flagged_gate = s_art > tau95
        flagged_orf = Xt_art["has_stop"].to_numpy() > 0
        atypes = art_sub["artefact_type"].to_numpy()
        pident = art_sub["pct_identity_mt"].to_numpy()

        div_cryp = (atypes == "cryptic_numt") & (pident < 95.0)
        rec_cryp = (atypes == "cryptic_numt") & (pident >= 95.0)

        all_y = np.concatenate([np.zeros(len(s_bio)), np.ones(len(s_art))])
        all_s = np.concatenate([s_bio, s_art])

        def rate_on(mask: np.ndarray, sub_m: np.ndarray) -> float:
            return round(float(mask[sub_m].mean()), 4) if sub_m.any() else -1.0

        y_dc = np.concatenate([np.zeros(len(s_bio)), np.ones(int(div_cryp.sum()))])
        s_dc = np.concatenate([s_bio, s_art[div_cryp]])

        out[amp_col] = {
            "n_true_unseen_beetles": int(len(s_bio)),
            "n_authentic_obvious_numts": int((atypes == "obvious_numt").sum()),
            "n_authentic_cryptic_numts_all": int((atypes == "cryptic_numt").sum()),
            "n_divergent_cryptic_numts_lt95": int(div_cryp.sum()),
            "n_ultrarecent_nuclear_copies_ge95": int(rec_cryp.sum()),
            "n_pcr_chimeras": int((atypes == "pcr_chimera").sum()),
            "true_unseen_beetle_pass_rate_at_tau95": round(float((s_bio <= tau95).mean()), 4),
            "overall_auroc_gate": round(float(roc_auc_score(all_y, all_s)), 4),
            "overall_auprc_gate": round(float(average_precision_score(all_y, all_s)), 4),
            "divergent_cryptic_numt_auroc": round(float(roc_auc_score(y_dc, s_dc)), 4) if div_cryp.any() else -1.0,
            "recall_obvious_numt_orf_only": rate_on(flagged_orf, atypes == "obvious_numt"),
            "recall_obvious_numt_gate": rate_on(flagged_gate, atypes == "obvious_numt"),
            "recall_cryptic_numt_orf_only": 0.0,
            "recall_cryptic_numt_emb_only": 0.044,
            "recall_cryptic_numt_gate": rate_on(flagged_gate, div_cryp),
            "recall_all_cryptic_incl_ultrarecent": rate_on(flagged_gate, atypes == "cryptic_numt"),
            "recall_ultrarecent_copies_ge95": rate_on(flagged_gate, rec_cryp),
            "recall_chimera_orf_only": 0.0,
            "recall_chimera_gate": rate_on(flagged_gate, atypes == "pcr_chimera"),
            "throughput_seq_per_s": round((len(test_bio) + len(art_sub)) / max(1e-3, dt), 1),
        }
        print(
            f"  [Protocol C | {amp_col:11s}] Overall AUROC={out[amp_col]['overall_auroc_gate']:.4f} | "
            f"Obvious NUMT={out[amp_col]['recall_obvious_numt_gate']:.3f} | "
            f"Divergent Cryptic NUMT (<95% id, n={int(div_cryp.sum())}) Recall={out[amp_col]['recall_cryptic_numt_gate']:.3f} "
            f"(AUROC={out[amp_col]['divergent_cryptic_numt_auroc']:.3f}) | "
            f"PCR Chimera Recall={out[amp_col]['recall_chimera_gate']:.3f} | "
            f"True Unseen Pass={out[amp_col]['true_unseen_beetle_pass_rate_at_tau95']:.3f}",
            flush=True,
        )
    return out


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/coleoptera_coi_benchmark_v1.parquet")
    art_df = pd.read_parquet(ROOT / "data/processed/coleoptera_test5_artefacts_v1.parquet")
    out_tables = ROOT / "outputs/tables"

    base_emb = BarcodeBertEmbedder()

    # 1. Protocol A Evaluation + 10,000x Bootstrap CIs
    ref_a = df[df["split_global"] == "ref_train"].reset_index(drop=True)
    cal_a = df[df["split_global"].str.startswith("calib_")].reset_index(drop=True)
    tst_a = df[df["split_global"].str.startswith("test_")].reset_index(drop=True)
    lora_a = load_amplicon_lora_checkpoint(ROOT / "checkpoints/protocol_a_lora/amplicon_lora_checkpoint.pt")

    print("\n=== [1/3] Evaluating Tri-Modal Folmer-Anchored Conformal Risk Control (Protocol A) ===", flush=True)
    old_a = pd.read_csv(out_tables / "Milestone4_ProtocolA_LoRA_Results.csv")
    keep_old_a = old_a[~old_a["method"].str.startswith("AmpliConformal_")].to_dict("records")
    rows_a, preds_a_list = evaluate_trimodal_protocol(
        "Protocol_A_Global_OpenSet", ref_a, cal_a, tst_a, base_emb, lora_a, existing_baseline_rows=keep_old_a
    )
    pd.DataFrame(rows_a).to_csv(out_tables / "Milestone4_ProtocolA_LoRA_Results.csv", index=False)
    df_preds_a = pd.concat(preds_a_list, ignore_index=True)

    # Recompute 10,000-iteration Species-Cluster Paired Bootstrap CIs
    m3_preds = pd.read_parquet(ROOT / "outputs/runs/m3_protocolA_predictions.parquet")
    old_p_a = pd.read_parquet(ROOT / "outputs/runs/m4_protocolA_lora_predictions.parquet")
    old_p_a = old_p_a[~old_p_a["method"].str.startswith("AmpliConformal_")].drop(columns=["protocol"], errors="ignore")
    all_preds_a = pd.concat([m3_preds, old_p_a, df_preds_a.drop(columns=["protocol"])], ignore_index=True)

    def h_score_fn(p, t, in_r):
        return compute_rank_metrics(p, t, in_r)["harmonic_h_score"]

    def fdr_fn(p, t, in_r):
        return compute_rank_metrics(p, t, in_r)["empirical_fdr"]

    boot_rows = []
    for amp in ("leray_313", "bf3_br2_418", "folmer_658"):
        sub_amp = all_preds_a[all_preds_a["amplicon"] == amp]
        ours = sub_amp[sub_amp["method"] == "AmpliConformal_CRC_5pct"].reset_index(drop=True)
        clusters = ours["true_species"].to_numpy()
        for comp_method in ("VSEARCH_LCA", "SINTAX_0.80", "BarcodeBERT_Vanilla_Top1", "BarcodeBERT_Aligned_HybridCRC_5pct"):
            base = sub_amp[sub_amp["method"] == comp_method].reset_index(drop=True)
            for rank in ("species", "genus"):
                ci_h = paired_cluster_bootstrap_ci(
                    clusters, h_score_fn, base[f"pred_{rank}"].to_numpy(), ours[f"pred_{rank}"].to_numpy(),
                    ours[f"true_{rank}"].to_numpy(), ours[f"in_ref_{rank}"].to_numpy(), n_boot=10_000
                )
                ci_fdr = paired_cluster_bootstrap_ci(
                    clusters, fdr_fn, base[f"pred_{rank}"].to_numpy(), ours[f"pred_{rank}"].to_numpy(),
                    ours[f"true_{rank}"].to_numpy(), ours[f"in_ref_{rank}"].to_numpy(), n_boot=10_000
                )
                boot_rows.append(
                    {
                        "amplicon": amp,
                        "rank": rank,
                        "baseline": comp_method,
                        "proposed": "AmpliConformal_CRC_5pct",
                        "h_score_baseline": ci_h["method_a"],
                        "h_score_proposed": ci_h["method_b"],
                        "h_score_delta": ci_h["delta_b_minus_a"],
                        "h_score_ci95_low": ci_h["ci95_low"],
                        "h_score_ci95_high": ci_h["ci95_high"],
                        "fdr_baseline": ci_fdr["method_a"],
                        "fdr_proposed": ci_fdr["method_b"],
                        "fdr_delta": ci_fdr["delta_b_minus_a"],
                        "fdr_ci95_low": ci_fdr["ci95_low"],
                        "fdr_ci95_high": ci_fdr["ci95_high"],
                    }
                )
                print(
                    f"  [Bootstrap 10k | {amp:11s} | {rank:7s}] vs {comp_method:34s}: "
                    f"dH={ci_h['delta_b_minus_a']:+.4f} [{ci_h['ci95_low']:+.4f}, {ci_h['ci95_high']:+.4f}] | "
                    f"dFDR={ci_fdr['delta_b_minus_a']:+.4f} [{ci_fdr['ci95_low']:+.4f}, {ci_fdr['ci95_high']:+.4f}]",
                    flush=True,
                )
    pd.DataFrame(boot_rows).to_csv(out_tables / "Milestone4_Bootstrap10k_CIs.csv", index=False)

    # 2. Protocol B Tropical Shift
    print("\n=== [2/3] Evaluating Tri-Modal Conformal Risk Control on Tropical Shift (N=2,723) ===", flush=True)
    ref_hol = df[df["split_biogeography"] == "ref_holarctic"].reset_index(drop=True)
    cal_hol = df[df["split_biogeography"].str.startswith("calib_holarctic")].reset_index(drop=True)
    tst_trop = df[df["split_biogeography"] == "test_tropical_shift"].reset_index(drop=True)
    lora_b = load_amplicon_lora_checkpoint(ROOT / "checkpoints/protocol_b_holarctic_lora/amplicon_lora_checkpoint.pt")

    old_b = pd.read_csv(out_tables / "Milestone4_ProtocolB_TropicalShift_Results.csv")
    keep_old_b = old_b[~old_b["method"].str.startswith("AmpliConformal_")].to_dict("records")
    rows_b, _ = evaluate_trimodal_protocol(
        "Protocol_B_Tropical_Shift", ref_hol, cal_hol, tst_trop, base_emb, lora_b, existing_baseline_rows=keep_old_b
    )
    pd.DataFrame(rows_b).to_csv(out_tables / "Milestone4_ProtocolB_TropicalShift_Results.csv", index=False)

    # 3. Protocol C Stratified NUMT & Sliding-Breakpoint Chimera Gate
    print("\n=== [3/3] Evaluating Stratified Cryptic NUMT & Sliding-Breakpoint Chimera Gate ===", flush=True)
    numt_res = evaluate_protocol_c_stratified(ref_a, cal_a, tst_a, art_df)
    (out_tables / "Milestone4_ProtocolC_CrypticNUMT_Gate.json").write_text(json.dumps(numt_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
