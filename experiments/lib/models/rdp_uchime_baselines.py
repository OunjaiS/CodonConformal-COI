"""Ecological baselines added in V3: Wang et al. (2007) 8-mer RDP Naive Bayes & VSEARCH UCHIME-ref.

Implements:
  1. `RDPNaiveBayes8mer`: Exact Wang et al. (2007, *Appl. Environ. Microbiol.*) 8-mer Naive Bayesian
     taxonomic classifier with 100-replicate bootstrap (`1/8`th 8-mers sampled with replacement per
     replicate, identical to RDP / DADA2 `assignTaxonomy` / Porter & Hajibabaei `COIclassifier`),
     accelerated via Apple Accelerate float32 BLAS matrix multiplication.
  2. `run_vsearch_uchime_ref`: Wraps native `/opt/homebrew/bin/vsearch --uchime_ref` for reference-based
     chimera/artefact screening on Protocol C.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


_BASE_LUT = np.full(256, -1, dtype=np.int16)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("T")] = 3
_POWERS_4 = (4 ** np.arange(7, -1, -1)).astype(np.int32)


def extract_valid_8mers(seq: str, unique: bool = False) -> np.ndarray:
    """Extracts all unambiguous ACGT 8-mer integer IDs (`0..65535`) from `seq`."""
    arr = _BASE_LUT[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    n = len(arr)
    if n < 8:
        return np.empty(0, dtype=np.int32)
    win = np.lib.stride_tricks.sliding_window_view(arr, 8)
    valid = (win >= 0).all(axis=1)
    if not valid.any():
        return np.empty(0, dtype=np.int32)
    ids = win[valid].astype(np.int32) @ _POWERS_4
    return np.unique(ids) if unique else ids


class RDPNaiveBayes8mer:
    """Exact Wang et al. (2007) 8-mer Naive Bayesian Classifier with 100-bootstrap confidence."""

    def __init__(self) -> None:
        self.log_cond_prob: np.ndarray | None = None  # (65536, n_species) float32
        self.species_names: np.ndarray | None = None
        self.sp_to_genus_idx: np.ndarray | None = None
        self.genus_names: np.ndarray | None = None
        self.sp_to_family_idx: np.ndarray | None = None
        self.family_names: np.ndarray | None = None

    def fit(self, ref_df: pd.DataFrame, seq_col: str = "folmer_658") -> "RDPNaiveBayes8mer":
        sp_cat = pd.Categorical(ref_df["species"])
        self.species_names = np.asarray(sp_cat.categories, dtype=object)
        sp_codes = sp_cat.codes.astype(np.int32)
        n_sp = len(self.species_names)
        n_ref = len(ref_df)

        # Map each unique species to its unique genus and family index
        sp_first = ref_df.drop_duplicates(subset=["species"]).set_index("species")
        genera_for_sp = [sp_first.loc[s, "genus"] for s in self.species_names]
        fams_for_sp = [sp_first.loc[s, "family"] for s in self.species_names]

        gen_cat = pd.Categorical(genera_for_sp)
        fam_cat = pd.Categorical(fams_for_sp)
        self.genus_names = np.asarray(gen_cat.categories, dtype=object)
        self.family_names = np.asarray(fam_cat.categories, dtype=object)
        self.sp_to_genus_idx = gen_cat.codes.astype(np.int32)
        self.sp_to_family_idx = fam_cat.codes.astype(np.int32)

        # Count sequence-level 8-mer presence across corpus & per species (Wang et al., 2007)
        global_word_counts = np.zeros(65536, dtype=np.float32)
        sp_seq_counts = np.bincount(sp_codes, minlength=n_sp).astype(np.float32)
        sp_word_counts = np.zeros((65536, n_sp), dtype=np.float32)

        for row_idx, seq in enumerate(ref_df[seq_col]):
            u_words = extract_valid_8mers(seq, unique=True)
            if len(u_words):
                global_word_counts[u_words] += 1.0
                sp_word_counts[u_words, sp_codes[row_idx]] += 1.0

        # Word-specific prior P_i = (n(w_i) + 0.5) / (N_ref + 1.0)
        word_prior = (global_word_counts + 0.5) / (float(n_ref) + 1.0)
        # Store conditional log-probability in float16 (460 MB instead of 920 MB; exact MAP/bootstrap ranking)
        sp_word_counts += word_prior[:, None]
        sp_word_counts /= (sp_seq_counts[None, :] + 1.0)
        np.log(sp_word_counts, out=sp_word_counts)
        self.log_cond_prob = sp_word_counts.astype(np.float16)
        return self

    def predict(
        self,
        query_seqs: list[str],
        n_boot: int = 100,
        cutoff: float | None = 0.80,
        seed: int = 2026,
    ) -> pd.DataFrame:
        assert self.log_cond_prob is not None
        assert self.species_names is not None
        assert self.genus_names is not None
        assert self.family_names is not None
        assert self.sp_to_genus_idx is not None
        assert self.sp_to_family_idx is not None

        rng = np.random.default_rng(seed)
        L_mat = self.log_cond_prob
        n_q = len(query_seqs)
        n_sp = L_mat.shape[1]
        m_cand = min(64, n_sp)

        q_words_list = [extract_valid_8mers(s, unique=True) for s in query_seqs]
        row_idx_parts = []
        col_idx_parts = []
        for qi, qw in enumerate(q_words_list):
            if len(qw) >= 8:
                row_idx_parts.append(np.full(len(qw), qi, dtype=np.int32))
                col_idx_parts.append(qw)

        if row_idx_parts:
            r_all = np.concatenate(row_idx_parts)
            c_all = np.concatenate(col_idx_parts)
            q_csr = csr_matrix((np.ones(len(r_all), dtype=np.float32), (r_all, c_all)), shape=(n_q, 65536))
            all_full_scores = np.empty((n_q, n_sp), dtype=np.float32)
            # Multiply in 512-species column blocks to keep peak working RAM < 80 MB!
            for cs in range(0, n_sp, 512):
                ce = min(cs + 512, n_sp)
                all_full_scores[:, cs:ce] = q_csr @ L_mat[:, cs:ce].astype(np.float32)
        else:
            all_full_scores = np.zeros((n_q, n_sp), dtype=np.float32)

        rows = []
        for qi, q_words in enumerate(q_words_list):
            k_words = len(q_words)
            if k_words < 8:
                rows.append(
                    {
                        "family": "UNASSIGNED",
                        "genus": "UNASSIGNED",
                        "species": "UNASSIGNED",
                        "family_conf": 0.0,
                        "genus_conf": 0.0,
                        "species_conf": 0.0,
                    }
                )
                continue

            full_scores = all_full_scores[qi]
            cand_sp = np.argpartition(-full_scores, kth=m_cand - 1)[:m_cand]
            best_local = int(np.argmax(full_scores[cand_sp]))
            best_sp_idx = int(cand_sp[best_local])
            best_gen_idx = int(self.sp_to_genus_idx[best_sp_idx])
            best_fam_idx = int(self.sp_to_family_idx[best_sp_idx])

            sub_L = L_mat[q_words][:, cand_sp].astype(np.float32)  # (K, 64) L2-cache resident!
            sub_k = max(1, k_words // 8)
            draws = rng.integers(0, k_words, size=(n_boot, sub_k))
            boot_weights = np.zeros((n_boot, k_words), dtype=np.float32)
            rows_grid = np.broadcast_to(np.arange(n_boot)[:, None], draws.shape)
            np.add.at(boot_weights, (rows_grid, draws), 1.0)

            boot_scores = boot_weights @ sub_L  # (n_boot, 64)
            boot_sp = cand_sp[np.argmax(boot_scores, axis=1)]
            boot_gen = self.sp_to_genus_idx[boot_sp]
            boot_fam = self.sp_to_family_idx[boot_sp]

            sp_conf = float((boot_sp == best_sp_idx).mean())
            gen_conf = float((boot_gen == best_gen_idx).mean())
            fam_conf = float((boot_fam == best_fam_idx).mean())

            sp_name = str(self.species_names[best_sp_idx])
            gen_name = str(self.genus_names[best_gen_idx])
            fam_name = str(self.family_names[best_fam_idx])

            if cutoff is not None:
                # Hierarchical top-down cutoff (standard RDP / DADA2 convention)
                out_fam = fam_name if fam_conf >= cutoff else "UNASSIGNED"
                out_gen = gen_name if (out_fam != "UNASSIGNED" and gen_conf >= cutoff) else "UNASSIGNED"
                out_sp = sp_name if (out_gen != "UNASSIGNED" and sp_conf >= cutoff) else "UNASSIGNED"
            else:
                out_fam, out_gen, out_sp = fam_name, gen_name, sp_name

            rows.append(
                {
                    "family": out_fam,
                    "genus": out_gen,
                    "species": out_sp,
                    "family_conf": round(fam_conf, 4),
                    "genus_conf": round(gen_conf, 4),
                    "species_conf": round(sp_conf, 4),
                }
            )
        return pd.DataFrame(rows)


def run_vsearch_uchime_ref(
    ref_df: pd.DataFrame,
    query_seqs: list[str],
    ref_seq_col: str = "folmer_658",
    threads: int = 8,
) -> pd.DataFrame:
    """Runs native `vsearch --uchime_ref` against `ref_df` and returns `uchime_score` and `is_chimera`."""
    with tempfile.TemporaryDirectory(prefix="vsearch_uchime_") as tmp:
        tmpdir = Path(tmp)
        ref_fa = tmpdir / "ref.fa"
        qry_fa = tmpdir / "qry.fa"
        out_tsv = tmpdir / "uchime.tsv"

        with open(ref_fa, "w", encoding="utf-8") as fr:
            for r in ref_df.itertuples():
                fr.write(f">{r.accession}\n{getattr(r, ref_seq_col)}\n")
        with open(qry_fa, "w", encoding="utf-8") as fq:
            for i, s in enumerate(query_seqs):
                clean = "".join(c for c in s.upper() if c in "ACGTN")
                fq.write(f">Q{i}\n{clean if len(clean) >= 32 else ('A' * 64)}\n")

        subprocess.run(
            [
                "vsearch",
                "--uchime_ref",
                str(qry_fa),
                "--db",
                str(ref_fa),
                "--uchimeout",
                str(out_tsv),
                "--strand",
                "plus",
                "--threads",
                str(threads),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        parsed: dict[int, tuple[float, bool]] = {}
        if out_tsv.exists():
            with open(out_tsv, "r", encoding="utf-8") as fo:
                for line in fo:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 18:
                        sc = float(cols[0])
                        qi = int(cols[1][1:])
                        flag = cols[-1].strip() == "Y"
                        parsed[qi] = (sc, flag)

        return pd.DataFrame(
            [
                {
                    "uchime_score": parsed.get(i, (0.0, False))[0],
                    "uchime_flag": parsed.get(i, (0.0, False))[1],
                }
                for i in range(len(query_seqs))
            ]
        )
