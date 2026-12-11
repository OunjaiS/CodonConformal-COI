# Milestone 2 — Frozen Coleoptera COI Open-Set & Cryptic NUMT Benchmark (v1)

## 1. Overall Dataset & Anti-Leakage Verification
- **Curated Unique COI Haplotypes (Table-5 219-aa verified, 0 internal stops):** `11,172`
- **Taxonomic Breadth:** `5,442` species across `1,976` genera and `73` families
- **Gold Mitogenome COI Anchors:** `927`
- **Tropical Hold-Out True Dark-Taxa Rate (vs. Holarctic Reference):** `99.3%` unseen species, `62.3%` unseen genera!
- **Zero-Leakage Assertions:** `ref_train ∩ test_unseen_species = ∅` and `ref_train_genera ∩ test_unseen_genus = ∅` (verified)

## 2. Protocol A (Global Hierarchical Open-Set Splits)
| Partition | Sequences | Role |
| :--- | ---: | :--- |
| `ref_train` | `5,316` | Frozen Protocol A split |
| `test_unseen_species` | `1,287` | Frozen Protocol A split |
| `calib_unseen_species` | `1,120` | Frozen Protocol A split |
| `test_unseen_genus` | `1,043` | Frozen Protocol A split |
| `test_closed_set` | `966` | Frozen Protocol A split |
| `calib_closed_set` | `753` | Frozen Protocol A split |
| `calib_unseen_genus` | `687` | Frozen Protocol A split |

## 3. Protocol B (Holarctic-to-Tropical Biogeographic Shift)
| Partition | Sequences |
| :--- | ---: |
| `ref_holarctic` | `4,061` |
| `excluded_unannotated` | `3,146` |
| `test_tropical_shift` | `2,723` |
| `calib_holarctic_unseen_genus` | `531` |
| `calib_holarctic_unseen_species` | `495` |
| `calib_holarctic_closed` | `216` |

## 4. Protocol C (Authentic RefSeq Nuclear NUMTs & PCR Chimeras)
| Artefact Category | Count |
| :--- | ---: |
| `pcr_chimera` | `500` |
| `obvious_numt` | `99` |
| `cryptic_numt` | `71` |

## 5. Top Families Coverage (Table 1 Preview)
| Family | Sequences | Genera | Species | Mitogenomes | Tropical Hold-Out |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Curculionidae | 1,677 | 292 | 828 | 143 | 759 |
| Scarabaeidae | 1,517 | 159 | 507 | 57 | 823 |
| Carabidae | 1,037 | 156 | 530 | 56 | 375 |
| Cerambycidae | 1,015 | 281 | 513 | 64 | 159 |
| Staphylinidae | 916 | 194 | 534 | 40 | 104 |
| Dytiscidae | 812 | 71 | 333 | 25 | 27 |
| Chrysomelidae | 749 | 176 | 448 | 86 | 114 |
| Elateridae | 672 | 105 | 323 | 17 | 5 |
| Buprestidae | 625 | 67 | 285 | 25 | 9 |
| Coccinellidae | 594 | 57 | 218 | 69 | 57 |
| Tenebrionidae | 585 | 136 | 323 | 34 | 12 |
| Nitidulidae | 348 | 33 | 136 | 6 | 2 |
| Lampyridae | 88 | 21 | 55 | 48 | 50 |
| Lucanidae | 70 | 35 | 69 | 70 | 0 |
| Hybosoridae | 54 | 18 | 27 | 1 | 46 |
