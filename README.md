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

- **30 tes `unittest` lulus**; dua properti sampled Python tercatat di ledger repo `tar-runtime`: `tnr-gate-invariant` (`tnr.py`) dan `tnm-decay-transition` (`tnm.py`), masing-masing membunuh 1/1 mutasi tertanam. Lihat [`verify/README.md`](https://github.com/mosaic-cognitive-lab/tar-runtime/blob/main/verify/README.md).
- Footprint adalah ukuran logis model, bukan RSS proses Python.
- Tidak ada training gradien, dataset eksternal, klaim state-of-the-art, jaringan, atau perubahan pada `tar-core`/firmware.

## Eksperimen Terbaru: TGM Phase 3B

Eksperimen terisolasi TGM Phase 3B untuk semantik lifecycle kegagalan dari
rekomendasi ADR-021 (A2 + B1 + C1 + D1 + E1) sekarang tersedia di
[`tgm_phase3b/`](tgm_phase3b/). Direktori tersebut menyimpan laporan hasil dan
salinan tes integrasi Rust; sumber kanonis serta implementasinya ada di branch
[`fase-3b-tgm-design`](https://github.com/mosaic-cognitive-lab/tar-runtime/tree/fase-3b-tgm-design)
repo `tar-runtime`, pada commit `1e4ebaa5e98af9eb020efcac122a773580ab7700`.

ADR-021 kini **Accepted** ([ADR-021](https://github.com/mosaic-cognitive-lab/ecosystem/blob/fase-3b-tgm-design/docs/ADR-021-goal-failure-and-recovery.md), commit `a18ba49d369d151365a7a55f9173f8d0304db1f1`).

Hasil host: **67 tes workspace lulus, 0 gagal** (61 baseline + 6 tes TGM Phase
3B); angka 70 pada laporan awal adalah kekeliruan hitung, sudah dikoreksi.
`cargo check --workspace` lulus. Tidak ada perubahan production code atau ADR.

Validasi lanjutan (2026-12-21) pada commit yang sama: target embedded
`riscv32imc-unknown-none-elf` sudah terpasang dan lolos `cargo check -p
tar-control` serta `cargo check -p tar-edge-c3` untuk target tersebut.
Firmware di-build untuk RV32IMC (`cargo build --release ... --features firmware
--target riscv32imc-unknown-none-elf`) dan image 4 MiB dijalankan di ESP-EMU
v1.5.0 (`http://localhost:8001/`, chip `esp32c3`): firmware boot dan
menghasilkan UART trace jalur RTC-wake (bukan cold-boot POWERON). COM3 board
**Hardware verified di board fisik ESP32-C3 / COM3** (2026-12-21): ELF
RV32IMC yang sama di-flash via `espflash flash --port COM3 --chip esp32c3
--non-interactive --monitor` (chip rev v0.4, MAC `9c:13:9e:74:89:cc`). UART
board menunjukkan cold boot + 2 alert TCMP (88 byte, CRC ok) + `SLEEP_UNTIL`
(marker `0x54415245`); USB PnP merekam COM3 hilang 1,886 detik lalu muncul
kembali (RTC-timer wake). Emulator bukan pengganti bukti hardware — klaim
hardware verified bersumber dari board. RTC wake pasca-board juga **directly verified** lewat UART: skrip
`scripts/verify_com3_wake.py` di repo `tar-runtime` membuka COM3 tanpa
memicu reset (DTR/RTS disabled), lalu menangkap `wake heartbeat 1/25..25/25`
dan `idle after wake` setelah USB re-enumerasi. Lihat
[laporan Phase 3B](tgm_phase3b/PHASE-3B-EXPERIMENT-REPORT.md) untuk detail
hasil, keterbatasan, dan rekomendasi.

## Lisensi

Apache License 2.0 - lihat [`LICENSE`](LICENSE).
