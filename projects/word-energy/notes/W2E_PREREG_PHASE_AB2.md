# Pradaftar Word2Energy Fasa A/B-2 (8 Disember 2026), dev sahaja

Dibekukan sebelum sebarang latihan arm baharu. Keputusan A/B (`W2E_PREREG_PHASE_AB.md`, `W2E_IMPLEMENTATION_REPORT.md`) kekal sebagai rekod asal: H1 gabungan INCONCLUSIVE, H2 STOP, dan tidak diubah oleh nota ini. Asas: cadangan critic Opus 5.5 (`OPUS_W2E_CRITIC.md` §5) dan butiran beku daripada Opus (mesej sesi, 8 Disember). Kelulusan: pengguna menyerahkan keputusan rutin kepada Opus dan meminta pelaksanaan automatik (mesej pengguna 8 Disember); mesej Opus sendiri bukan kelulusan pengguna. CPU tempatan, tiada Modal/cloud/GPU, tiada commit/push.

## Arm baharu (dua sahaja)
- **B_signed**: K=6, graf path, h dan J per perkataan seperti B. `λ_i=σ_i·softplus(raw_lam)`, σ=(+1,+1,+1,−1,−1,−1), raw_lam init `softplus⁻¹(0.7)`. γ>0 dan b seperti B. Kepala kekal simetri tetapi tidak PSD.
- **sgns_sb11**: SGNS tied signed-bilinear d=11, `g=Σ_k σ_k U_wk U_vk`, σ=(+1)×6,(−1)×5, init N(0,.1²) seperti t11.

## Protokol (tidak berubah)
Data, pasangan, noise, offset, kalibrasi T, 8 epoch, Adam clip 5 batch 512, grid lr {.003,.01,.03,.1} dipilih pada seed 17, seed 17/29/43, CE macro-dokumen pada 150 dokumen dev. Tepi grid dilapor, grid tidak dilanjutkan. Gate H1/H2 tidak diubah dan tiada arm tambahan.

## Endpoint deskriptif
Δ1=CE(sgns_sb11)−CE(sgns_t11), Δ2=CE(B_signed)−CE(B), CE@T*, bootstrap dokumen berpasangan 10,000 draw kunci 20261208. "Lebih baik" jika U95<−.005, "lebih buruk" jika L95>+.005, selain itu "sama". Lapor juga beza setiap arm baharu dengan SGNS-u6 dan CE pada T=1.

## Tafsiran dibenarkan (H1 kekal INCONCLUSIVE, H2 kekal STOP dalam semua kes)
- sb11 lebih baik dan B_signed lebih baik: kekangan PSD/heterofili ialah komponen nyata kedua-dua kepala.
- sb11 lebih baik, B_signed sama/lebih buruk: heterofili penting untuk vektor tetapi had B di tempat lain (kapasiti K=6); K lebih besar perlu pradaftar berasingan.
- sb11 sama/lebih buruk, B_signed lebih baik: luar jangka; laporkan tanpa tuntutan mekanisme dan semak pengoptimuman.
- Kedua-duanya sama/lebih buruk: penjelasan PSD ditolak pada skala ini.

## Syarat sebelum latihan dan henti
Ujian baharu λ bertanda (transfer lawan brute force pair dan konteks m=0/1/2, enumerasi lawan transfer, simetri, kes S(a,a)+S(b,b)<2S(a,b), gradient lawan beza pusat) mesti lulus; arm sedia ada kekal bitwise (B s17 ep8 CE@T*=5.8634856200561805); 18 ujian lama lulus. Henti jika ujian gagal, nilai non-finite atau semakan reproduksi gagal. MLflow: tag `control_AB2`, hash fail pradaftar ini.
