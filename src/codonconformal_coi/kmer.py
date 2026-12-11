"""Naive Bayesian 8-mer classifier (Wang et al., 2007) used for the 8-mer profile features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

_BASE_LUT = np.full(256, -1, dtype=np.int16)
for _i, _b in enumerate("ACGT"):
    _BASE_LUT[ord(_b)] = _i
_POWERS_4 = (4 ** np.arange(7, -1, -1)).astype(np.int32)
N_WORDS = 4**8
UNASSIGNED = "UNASSIGNED"


def extract_8mers(seq: str, unique: bool = False) -> np.ndarray:
    """Integer IDs (0..65535) of all unambiguous ACGT 8-mers in ``seq``."""
    arr = _BASE_LUT[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    if len(arr) < 8:
        return np.empty(0, dtype=np.int32)
    win = np.lib.stride_tricks.sliding_window_view(arr, 8)
    valid = (win >= 0).all(axis=1)
    if not valid.any():
        return np.empty(0, dtype=np.int32)
    ids = win[valid].astype(np.int32) @ _POWERS_4
    return np.unique(ids) if unique else ids


class NaiveBayes8mer:
    """8-mer naive Bayesian classifier with bootstrap confidence at Family, Genus and Species ranks."""

    def __init__(self) -> None:
        self.log_cond_prob: np.ndarray | None = None  # (65536, n_species) float16
        self.species_names: np.ndarray | None = None
        self.genus_names: np.ndarray | None = None
        self.family_names: np.ndarray | None = None
        self.sp_to_genus_idx: np.ndarray | None = None
        self.sp_to_family_idx: np.ndarray | None = None

    def fit(self, ref_df: pd.DataFrame, seq_col: str = "folmer_658") -> NaiveBayes8mer:
        sp_cat = pd.Categorical(ref_df["species"])
        self.species_names = np.asarray(sp_cat.categories, dtype=object)
        sp_codes = sp_cat.codes.astype(np.int32)
        n_sp = len(self.species_names)
        n_ref = len(ref_df)

        sp_first = ref_df.drop_duplicates(subset=["species"]).set_index("species")
        gen_cat = pd.Categorical([sp_first.loc[s, "genus"] for s in self.species_names])
        fam_cat = pd.Categorical([sp_first.loc[s, "family"] for s in self.species_names])
        self.genus_names = np.asarray(gen_cat.categories, dtype=object)
        self.family_names = np.asarray(fam_cat.categories, dtype=object)
        self.sp_to_genus_idx = gen_cat.codes.astype(np.int32)
        self.sp_to_family_idx = fam_cat.codes.astype(np.int32)

        global_word_counts = np.zeros(N_WORDS, dtype=np.float32)
        sp_seq_counts = np.bincount(sp_codes, minlength=n_sp).astype(np.float32)
        sp_word_counts = np.zeros((N_WORDS, n_sp), dtype=np.float32)
        for row_idx, seq in enumerate(ref_df[seq_col]):
            words = extract_8mers(seq, unique=True)
            if len(words):
                global_word_counts[words] += 1.0
                sp_word_counts[words, sp_codes[row_idx]] += 1.0

        # Word-specific prior P_i = (n(w_i) + 0.5) / (N + 1) and P(w_i | species) as in Wang et al. (2007).
        word_prior = (global_word_counts + 0.5) / (float(n_ref) + 1.0)
        sp_word_counts += word_prior[:, None]
        sp_word_counts /= sp_seq_counts[None, :] + 1.0
        np.log(sp_word_counts, out=sp_word_counts)
        self.log_cond_prob = sp_word_counts.astype(np.float16)
        return self

    def predict(
        self, query_seqs: list[str], n_boot: int = 100, cutoff: float | None = 0.80, seed: int = 2026
    ) -> pd.DataFrame:
        """Best species and its genus/family, with bootstrap support over ``n_boot`` 1/8 word subsamples.

        With ``cutoff=None`` labels are returned unconditionally; otherwise each rank is kept only if
        its support reaches ``cutoff`` (top-down).
        """
        if self.log_cond_prob is None:
            raise RuntimeError("NaiveBayes8mer.predict called before fit")
        rng = np.random.default_rng(seed)
        L_mat = self.log_cond_prob
        n_q = len(query_seqs)
        n_sp = L_mat.shape[1]
        m_cand = min(64, n_sp)

        q_words_list = [extract_8mers(s, unique=True) for s in query_seqs]
        rows_idx, cols_idx = [], []
        for qi, qw in enumerate(q_words_list):
            if len(qw) >= 8:
                rows_idx.append(np.full(len(qw), qi, dtype=np.int32))
                cols_idx.append(qw)
        if rows_idx:
            r_all = np.concatenate(rows_idx)
            c_all = np.concatenate(cols_idx)
            q_csr = csr_matrix((np.ones(len(r_all), dtype=np.float32), (r_all, c_all)), shape=(n_q, N_WORDS))
            full_scores_all = np.empty((n_q, n_sp), dtype=np.float32)
            for cs in range(0, n_sp, 512):
                ce = min(cs + 512, n_sp)
                full_scores_all[:, cs:ce] = q_csr @ L_mat[:, cs:ce].astype(np.float32)
        else:
            full_scores_all = np.zeros((n_q, n_sp), dtype=np.float32)

        rows = []
        for qi, q_words in enumerate(q_words_list):
            k_words = len(q_words)
            if k_words < 8:
                rows.append(
                    {
                        "family": UNASSIGNED,
                        "genus": UNASSIGNED,
                        "species": UNASSIGNED,
                        "family_conf": 0.0,
                        "genus_conf": 0.0,
                        "species_conf": 0.0,
                    }
                )
                continue

            full_scores = full_scores_all[qi]
            cand_sp = np.argpartition(-full_scores, kth=m_cand - 1)[:m_cand]
            best_sp_idx = int(cand_sp[int(np.argmax(full_scores[cand_sp]))])
            best_gen_idx = int(self.sp_to_genus_idx[best_sp_idx])
            best_fam_idx = int(self.sp_to_family_idx[best_sp_idx])

            sub_L = L_mat[q_words][:, cand_sp].astype(np.float32)
            sub_k = max(1, k_words // 8)
            draws = rng.integers(0, k_words, size=(n_boot, sub_k))
            boot_weights = np.zeros((n_boot, k_words), dtype=np.float32)
            rows_grid = np.broadcast_to(np.arange(n_boot)[:, None], draws.shape)
            np.add.at(boot_weights, (rows_grid, draws), 1.0)
            boot_sp = cand_sp[np.argmax(boot_weights @ sub_L, axis=1)]

            sp_conf = float((boot_sp == best_sp_idx).mean())
            gen_conf = float((self.sp_to_genus_idx[boot_sp] == best_gen_idx).mean())
            fam_conf = float((self.sp_to_family_idx[boot_sp] == best_fam_idx).mean())
            sp_name = str(self.species_names[best_sp_idx])
            gen_name = str(self.genus_names[best_gen_idx])
            fam_name = str(self.family_names[best_fam_idx])

            if cutoff is not None:
                out_fam = fam_name if fam_conf >= cutoff else UNASSIGNED
                out_gen = gen_name if (out_fam != UNASSIGNED and gen_conf >= cutoff) else UNASSIGNED
                out_sp = sp_name if (out_gen != UNASSIGNED and sp_conf >= cutoff) else UNASSIGNED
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
