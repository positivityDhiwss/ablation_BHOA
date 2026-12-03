# Ablasi Lévy Flight pada BHOA untuk Seleksi Fitur NIDS

Kode skripsi: studi ablasi Lévy Flight (LF) dan Local Search (LS) pada Binary Horse Herd
Optimization Algorithm, diuji pada UNSW-NB15 dan CIC-IDS2017.

| Varian | LF | LS |
|---|---|---|
| V0 | - | - |
| V1 | ya | - |
| V2 | - | ya |
| V3 | ya | ya |

## Berkas

- `bhoa.py` : algoritma BHOA
- `data.py` : pemuatan data, split, prapemrosesan
- `evaluation.py` : fitness (5-NN) dan metrik uji
- `stats_analysis.py` : Wilcoxon, bootstrap, uji permutasi, Holm
- `run_pilot.py` : menjalankan eksperimen
- `build_cicids_disjoint.py` : membuat data dev/test CIC-IDS2017
- `sanity_check.py` : cek implementasi pada data kecil

## Cara menjalankan

Clone ke folder bernama `ablation_bhoa`, lalu jalankan dari folder induknya.
Dataset CSV diletakkan di folder induk tersebut.

```powershell
py -3.10 -m ablation_bhoa.sanity_check

py -3.10 -m ablation_bhoa.build_cicids_disjoint `
    --raw-dir "C:\path\ke\MachineLearningCVE" `
    --pilot-csv "CICIDS2017_clean_5pct.csv"

# uji cepat
py -3.10 -m ablation_bhoa.run_pilot --dataset both --quick

# eksperimen utama (30 seed, anggaran 1500)
py -3.10 -m ablation_bhoa.run_pilot --dataset both --seeds 30 `
    --cicids CICIDS2017_main_dev.csv `
    --cicids-test CICIDS2017_main_test.csv `
    --out results/main_ablation
```
