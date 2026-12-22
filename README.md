# experiments - TNR / TNM (Fase 2B)

Model referensi PC deterministik untuk dua konsep memori kognitif Fase 2B di folder [`tnr_tnm/`](tnr_tnm/):

- **TNR** (*Tiny Neural RAM*): memori kerja matriks slot bergerbang (`slots x dim` float32, gate per slot 0..1), tulis *blend*, baca cosine similarity.
- **TNM** (*Tiny Neuromorphic Memory*): memori asosiatif temporal jarang (peta bobot per token sumber) dengan decay dan pruning, prediksi token penerus.

Keduanya **model referensi kecil untuk eksperimen**, bukan jaringan terlatih atau TinyML; semua angka berasal dari data sintetis ber-seed. Implementasi runtime Rust (`tar-core`, `tar-wire`, `tar-store-host`, `tar-edge-c3`) ada di repo [`mosaic-cognitive-lab/tar-runtime`](https://github.com/mosaic-cognitive-lab/tar-runtime); dokumen arsitektur, roadmap, status, dan review ada di [`mosaic-cognitive-lab/ecosystem`](https://github.com/mosaic-cognitive-lab/ecosystem).

> **Status: Fase 2B selesai (2026-12-20).** Ringkasan: [docs/STATUS-PHASE-2B.md](https://github.com/mosaic-cognitive-lab/ecosystem/blob/main/docs/STATUS-PHASE-2B.md). Self-review: [docs/REVIEW-PHASE-2B.md](https://github.com/mosaic-cognitive-lab/ecosystem/blob/main/docs/REVIEW-PHASE-2B.md) - status review **UNREVIEWED** (tanpa model/judge kedua).

## Mulai Cepat

Diuji dengan Python 3.15.2 + numpy 2.5.5.

```powershell
# 30 tes unittest (model, task, determinisme, CLI)
python -m unittest discover -s tnr_tnm/tests

# Jalankan semua task seed 0..4, tulis ulang results.json + results.md
python tnr_tnm/run_experiments.py

# Ringkasan satu layar
python tnr_tnm/run_experiments.py --format digest
```

Dari dalam folder `tnr_tnm/`, prefix `tnr_tnm/` bisa dihilangkan (`python run_experiments.py --help`). Output deterministik; `results.json` dan `results.md` yang di-commit direproduksi oleh run bersih. Output berwarna hanya di terminal; pipe/redirect, `NO_COLOR=1`, atau `--no-color` selalu teks polos.

## Hasil Terukur (seed 0..4)

- **TNR kapasitas**: recall 1.000 untuk 2/4/8/16 slot (`dim=32`); overload 2x = 0.500; footprint 532 byte (4x32).
- **TNR gating**: target accuracy 1.000 (gate 0.1) vs 0.000 (gate 1.0).
- **TNM prediksi**: akurasi rata-rata 0.995 (min 0.992, max 1.000) vs baseline uniform 0.0417; rata-rata 21.6 dari 576 entri jarang; 173 byte logis vs 2.304 byte dense (`vocab=24`).
- **TNM lupa**: decay 0.75 menghapus semua entri dan akurasi turun ke 0 pada langkah 20; decay 0.95 mempertahankan 16 entri, akurasi 1.000, retained mass 0.2146 pada langkah 30.

Detail tabel dan metodologi: [`tnr_tnm/results.md`](tnr_tnm/results.md), [`tnr_tnm/results.json`](tnr_tnm/results.json), dan [`tnr_tnm/README.md`](tnr_tnm/README.md).

## Verifikasi & Batas

- **30 tes `unittest` lulus** (`python -m unittest discover -s tnr_tnm/tests`) — mencakup model, task, determinisme, dan CLI.
- Dua properti sampled Python Fase 2B (`tnr-gate-invariant`, `tnm-decay-transition`) **telah di-retire** dari ledger aktif repo `tar-runtime` karena kode pindah ke repo ini (ADR-018); bukti mutasi aslinya tetap di `verify/history.tsv` dan diringkas di [`verify/README.md`](https://github.com/mosaic-cognitive-lab/tar-runtime/blob/main/verify/README.md). Validasi saat ini adalah 30 tes `unittest` di `tnr_tnm/tests/` (mis. `test_gate_protects_against_distractor`, `test_decay_prunes_and_keeps_prediction_until_pruned`). `test_run_all_contains_expected_sections` adalah smoke test runner dengan seed 0 dan 1, **bukan** uji properti ledger.
- Footprint adalah ukuran logis model, bukan RSS proses Python.
- Tidak ada training gradien, dataset eksternal, klaim state-of-the-art, jaringan, atau perubahan pada `tar-core`/firmware.

## Lisensi

Apache License 2.0 - lihat [`LICENSE`](LICENSE).
