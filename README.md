# HDQS — Healthcare Data Quality System (Reference Prototype)

Reference implementation and reproducible synthetic benchmark for:

> Sharma, P. *HDQS: An Architecture for AI-Driven, Real-Time Healthcare Data Quality Enforcement Across Multi-Payer Clinical Environments.* Revised Preprint v3.1, 2026.

HDQS combines payer-aware, effective-dated validation rules, stratified statistical anomaly detection, and bi-temporal eligibility reasoning. This repository has the benchmark generator, the HDQS prototype, five baselines (including a NumPy Isolation Forest), and the scripts that produce every table in the paper.

**All data are fully synthetic. No real patient or PHI data are included or required.**

## Quick start
```bash
git clone https://github.com/<your-username>/hdqs.git
cd hdqs
pip install -r requirements.txt
python hdqs_prototype.py          # ~2-3 min; writes results/
python summarize_results.py       # prints Tables 5-7
```

## Repository contents
| Path | Description |
|---|---|
| `hdqs_prototype.py` | Dataset generator, Isolation Forest, baselines B1-B5, HDQS, ablation, scalability |
| `summarize_results.py` | Aggregates per-run CSVs into the paper's tables |
| `results/baseline_runs.csv` | Precision/recall/F1/FPR per method x prevalence x seed (Table 5) |
| `results/ablation_runs.csv` | Ablation per seed (Table 6) |
| `results/recall_by_category.csv` | Recall per defect class (Figure 7) |
| `results/retro_eligibility.csv` | Retroactive-eligibility correctness (Section 9.4) |
| `results/scalability.csv` | Throughput (Table 7; hardware-dependent) |
| `results/hdqs_synthetic_claims_10pct_seed0.csv` | Sample 100,000-claim dataset |

## Benchmark design
- 10,000 members, 100,000 claims per run, 4 payer programs (Medicaid MCO, Medicare Advantage, ACA, Commercial), 12 months
- Defect prevalence 1%, 5%, 10%, 20%; 5 seeds each (20 runs)
- 7 defect classes: structural, referential, temporal, financial, duplicate, payer-specific, distribution drift
- Hard negative class: legitimate retroactive enrollment (labeled *not* defective)

## Headline results (mean of 5 seeds)
| Prevalence | B1 Static F1 | B4 Isolation Forest F1 | B5 Payer+Temporal F1 | **HDQS F1** |
|---|---|---|---|---|
| 1% | 0.617 | 0.117 | 0.856 | **0.888** |
| 5% | 0.621 | 0.299 | 0.858 | **0.911** |
| 10% | 0.625 | 0.341 | 0.863 | **0.916** |
| 20% | 0.633 | 0.406 | 0.869 | **0.921** |

Results are deterministic given the seeds. Throughput depends on your hardware.

## Data schema (synthetic claims)
`claim_id, member_id, payer, service_day, proc, billed, allowed, units, dx_present, member_known, txn_day, retro_corrected, label, category, elig_start, elig_end, elig_start_corrected`

## Limitations
These are synthetic data with known defect-generating assumptions. Results should not be read as production performance. See Section 9.7 of the paper.

## Citation
See `CITATION.cff`. Once archived, cite the Zenodo DOI: `10.5281/zenodo.XXXXXXX`.

## License
MIT. See `LICENSE`.
