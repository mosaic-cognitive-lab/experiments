# tnr_tnm - TNR / TNM experiments

## Lihat dalam 10 detik

Dari root repo [`experiments`](https://github.com/mosaic-cognitive-lab/experiments):

```powershell
python tnr_tnm/run_experiments.py --format digest
```

Ringkasan digest (baris `Wrote ...` mengikuti di bawahnya):

```text
TNR/TNM digest (seeds: 0, 1, 2, 3, 4; task: all)
  TNR capacity recall: 2 slots=1.000, 4 slots=1.000, 8 slots=1.000, 16 slots=1.000 (overload 2x=0.500)
  TNR gating         : protected=1.000 vs ungated=0.000 (532 B for 4x32)
  TNM prediction     : accuracy=0.995 (min 0.992, max 1.000) vs uniform=0.0417
  TNM sparsity       : 21.6/576 entries, 173 B sparse vs 2304 B dense
  TNM forgetting     : initial accuracy=1.000, decay 0.75 vs 0.95 over 3 epochs
```

Eksperimen PC deterministik untuk dua konsep memori Fase 2B:

- **TNR**: memori kerja berbentuk matriks slot bergerbang (`slots x dim` float32,
  gate per slot 0..1). Tulis memblend pola baru dengan isi lama sesuai gate;
  baca memilih slot dengan cosine similarity tertinggi.
- **TNM**: memori temporal asosiatif jarang (satu peta bobot per token sumber)
  dengan decay dan pruning. Prediksi memilih penerus berbobot tertinggi
  (seri dimenangkan token id lebih kecil).

Keduanya model referensi kecil untuk eksperimen, bukan jaringan terlatih atau
TinyML. Semua angka berasal dari data sintetis ber-seed.

## Jalankan

Dari root repo (Python 3.15.2 + numpy 2.5.5):

```powershell
# satu perintah: tes + eksperimen, tulis ulang results.json dan results.md
python -m unittest discover -s tnr_tnm/tests
python tnr_tnm/run_experiments.py

# opsi CLI (dari dalam folder tnr_tnm, prefix tnr_tnm/ bisa dihilangkan)
python tnr_tnm/run_experiments.py --task tnr --seed 3
python tnr_tnm/run_experiments.py --task tnm --json-out out.json --md-out out.md --quiet
python tnr_tnm/run_experiments.py --format digest   # ringkasan satu layar
python tnr_tnm/run_experiments.py --task tnm --format json
```

Default: seed `0..4`, semua task, menulis `results.json` dan `results.md` di
folder ini. Output deterministik; tes `test_repeated_runs_match_committed_results`
membandingkan hasil segar dengan `results.json` yang di-commit.

Semua CLI punya `--help` dengan contoh (`run_experiments.py` di repo ini;
`scripts/check_phase2b.py` dan `scripts/render_demo.py` ada di repo
[`tar-runtime`](https://github.com/mosaic-cognitive-lab/tar-runtime)). Output
digest berwarna hanya di terminal; pipe/redirect, `NO_COLOR=1`, atau
`--no-color` selalu teks polos. `--seed` negatif ditolak dengan saran
`--seed 3`, dan path output yang tidak bisa ditulis keluar dengan kode 2 plus
baris `fix:`.

## Task

| Modul | Task | Metrik |
|---|---|---|
| TNR | `tnr_capacity`: tulis tepat `slots` pola lalu overload `2 x slots` | akurasi recall per kapasitas, footprint byte |
| TNR | `tnr_gating`: tulis distractor dengan gate 0.1 vs 1.0 ke slot target | akurasi target terjaga |
| TNM | `tnm_prediction`: pelajari tabel penerus acak ber-seed (vocab 24) | akurasi next-token held-out vs baseline 1/24, sparsity, byte |
| TNM | `tnm_forgetting`: decay 0.75 vs 0.95 dengan prune 0.03 selama 30 langkah | retained mass, entries, akurasi |

Hasil terukur (ringkas; detail di [`results.md`](results.md) dan [`results.json`](results.json)):

- TNR kapasitas: 1.000 untuk `slots` 2/4/8/16 (`dim=32`), 0.500 saat overload 2x.
- TNR gating: target accuracy 1.000 (gate 0.1) vs 0.000 (gate 1.0).
- TNM prediksi: akurasi rata-rata 0.995 (min 0.992) vs baseline 0.0417; rata-rata
  21.6 entri jarang dari 576 (density 0.037); 173 byte logis vs 2.304 byte dense.
- TNM lupa: decay 0.75 menghapus semua entri dan akurasi turun ke 0 pada langkah 20;
  decay 0.95 mempertahankan 16 entri, akurasi 1.000, retained mass 0.215 pada langkah 30.

## Footprint

- TNR: `slots * dim * 4` byte matriks float32 + `slots * 4` byte gate float32 +
  `slots * 1` byte occupancy bool (contoh 4 x 32 = 512 + 16 + 4 = 532 byte).
- TNM: `entries * 8` byte logis (id token 4 + bobot float32 4). Overhead dict
  interpreter Python tidak dihitung. `dense_bytes = vocab * vocab * 4` dipakai
  sebagai pembanding.

## Berkas

- `tnr.py` — `TNRMemory`, `tnr_capacity_task`, `tnr_gating_task`.
- `tnm.py` — `TNMNetwork`, `tnm_prediction_task`, `tnm_forgetting_task`.
- `run_experiments.py` — CLI + ringkasan JSON/Markdown.
- `tests/` - 30 tes `unittest` (model, task, determinisme, CLI).
- `results.json`, `results.md` - hasil terukur yang di-commit. `results.json` adalah keluaran normatif yang dibandingkan byte-level oleh tes determinisme; `results.md` adalah render turunan — uji byte-equality untuk `results.md` belum ada (MF-2B-02, backlog terbuka).
- Properti `tnr-gate-invariant` dan `tnm-decay-transition` sudah di-retire dari ledger aktif `tar-runtime` (ADR-018); validasi berjalan lewat 30 tes `unittest` di `tests/`, bukan lewat `test_run_all_contains_expected_sections` (smoke test runner seed 0/1).

Status Fase 2B dan self-review (tanpa judge kedua):
[STATUS-PHASE-2B.md](https://github.com/mosaic-cognitive-lab/ecosystem/blob/main/docs/STATUS-PHASE-2B.md),
[REVIEW-PHASE-2B.md](https://github.com/mosaic-cognitive-lab/ecosystem/blob/main/docs/REVIEW-PHASE-2B.md).

## Batas jujur

- Bukan arsitektur final TNR/TNM; tidak ada training gradien, dataset eksternal,
  atau klaim state-of-the-art.
- Angka footprint adalah ukuran logis model, bukan RSS proses Python.
- Tidak menyentuh `tar-core` atau firmware; tidak ada jaringan.
