# A 10-Byte Deep-Unfolded Zak-OTFS Delay-Doppler Receiver With a 281-DSP Runtime-Reconfigurable FPGA Architecture for Extreme-Mobility (250 km/h) 6G FR3 V2X Systems

[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS_2025_R2-8--Port_10.50_GHz_Dual--Pol-0072B2)](01_hfss_otfs_v2x/)
[![NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT_2.2.1-CUDA_AD_250_km%2Fh_V2X-76B900)](02_sionna_otfs/)
[![MATLAB Simulink HDL Coder](https://img.shields.io/badge/Simulink_HDL_Coder-281_DSP_II%3D1_RTL-D55E00)](03_simulink_rtl/)
[![Live AUP-ZU3 Silicon](https://img.shields.io/badge/Live_AUP--ZU3_XCZU3EG-12.24_us_%7C_100%2F100_CRCs-009E73)](04_fpga_hil/)
[![60s 1080p Cycles OptiX Film](https://img.shields.io/badge/Blender_5.2_Cycles_OptiX-60s_1080p_Film_(MP4)-FF6F00)](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4)

![60-Second 3D Digital Twin Showcase — 250 km/h 10.50 GHz Zak-OTFS on Live Real Digital AUP-ZU3](docs/video/otfs_60s_showcase.gif)

> **Full 60-Second `1920×1080` Blender 5.2 Cycles OptiX Film:** Watch or download [`docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4`](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4).

An end-to-end **Electromagnetics-to-Silicon-in-the-Loop** research framework tackling extreme doubly-selective mobility (**`250 km/h`**, $f_{D,\max} = 2432.24\text{ Hz}$ at **`10.50 GHz`** 6G FR3) across five verified engineering domains:

1. **Full-Wave 3D Electromagnetics (`Ansys HFSS 2025 R2`)**: 8-port dual-polarized (`TM10`/`TM01`) roadside V2X subarray on Rogers `RO4350B` (`|S33| = -11.12 dB`, `|S44| = -10.29 dB`, intra-patch X-pol isolation `|S43| = -20.84 dB`, broadside active `XPD = 20.21 dB`, multiport passivity $\max_f \sigma_{\max}(\mathbf{S}(f)) = 0.90819 < 1.0$), committed as clean-clone ASCII Touchstone v1.1 (`otfs_v2x_dualpol_8port_10p5GHz.s8p`, zero `.npz` dependencies).
2. **Reverse-Mode CUDA Differentiable Ray Tracing (`NVIDIA Sionna RT 2.2.1`, `cuda_ad_mono_polarized`)**: 24-step gradient-based 3D corridor orientation calibration via `dr.backward()` across 3 high-speed Downtown Austin Congress Ave waypoints, coupled directly to a **sample-by-sample continuous-fractional-delay (`Kaiser-sinc`), continuous-fractional-Doppler** physical channel (`30..300 km/h`).
3. **10-Byte Division-Free Unfolded Zak-OTFS Hardware Algorithm**: A pipelined `Q2.13` (`int16`) 3-Tap Time-Varying Zak Rake Combiner (`96` mults) + Unitary 8-Point Cooley-Tukey Zak-Doppler FFT (`SFFT_8PT`, `8` twiddle mults) + 2-Layer Momentum-Assisted Cyclic Fractional-Doppler Interference Canceller (`144` mults + shift-only `>> 3` leaky soft-box projections) requiring **only `5` trainable scalar parameters (`10 bytes` total storage)** and **zero hardware dividers or transcendental LUTs**.
4. **Programmatic Simulink & HDL Coder (`MATLAB R2025a`)**: 15-stage synchronous `PREG`-pipelined systolic model (`otfs_zak_sfft_240dsp.slx` $\to$ `OTFS_ZAK_240DSP_DUT.v`) operating at initiation interval **`II = 1`** (`8` complex 16-QAM Delay-Doppler symbols equalized every clock cycle) with **`0 / 8,192`** bit mismatches against Python.
5. **Physical FPGA Silicon-in-the-Loop (`AMD Vivado 2026.1` + Live `Real Digital AUP-ZU3` `XCZU3EG`)**: Synthesized and routed at **`118.517 MHz`** (`WNS = +2.372 ns`, **`281 / 360` `DSP48E2` slices = `78.1%`**) over `128-bit` `AXI4-Stream` `axi_dma` (`S_AXI_LPD` OCM), achieving **`12.24 us`** full-frame DMA latency (**`11.23x` faster than the `137.50 us` `30.72 MHz` real-time radio frame**), **`11.29x` speedup** over fair EL3 MMU + L1/L2-Cached 128-bit ARMv8 NEON SIMD on the on-chip Cortex-A53, and **`100 / 100` distinct wireless frames** (`819,200` unique `int16` outputs) verified bit-exact on physical silicon (`CSU_IDCODE = 0x14710093`).

---

## Scientific Scope & Domain Separation

To uphold strict experimental transparency, simulated electromagnetic/channel metrics and physical digital silicon measurements are reported in distinct domains:

| Verification Domain | Metric | Value | Evidence / Artifact |
| :--- | :--- | :--- | :--- |
| **[SIMULATED EM — Ansys HFSS 2025 R2]** | 8-Port Return Loss (`\|S33\|` / `\|S44\|` @ `10.50 GHz`) | `-11.12 dB` / `-10.29 dB` | `01_hfss_otfs_v2x/export/otfs_v2x_dualpol_8port_10p5GHz.s8p` |
| **[SIMULATED EM — Ansys HFSS 2025 R2]** | Intra-Patch X-Pol Isolation / Broadside Active XPD | `-20.84 dB` / `20.21 dB` | `01_hfss_otfs_v2x/export/hfss_otfs_doppler_cone_scan_10p5GHz.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR V2X `15 kHz` CP-OFDM BER | `0.040131` (`EVM = 28.2%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR `15 kHz` 5-Diag ICI-LMMSE BER | `0.012711` (`EVM = 17.3%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR V2X `30 kHz` CP-OFDM BER | `0.011307` | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) Proposed `240-DSP` `Q2.13` Zak-OTFS BER | **`0.000015`** (`EVM = 8.27%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[BIT-EXACT RTL — Simulink HDL Coder & `xsim`]** | Fixed-Point `Q2.13` Output Mismatches (`4,096` 16-QAM syms) | **`0 / 8,192`** (`Pipeline = 15 cyc, II = 1`) | `03_simulink_rtl/export/simulink_otfs_summary.json` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Post-Implementation `DSP48E2` / Clock / Timing Slack | **`281 / 360` (`78.1%`)** @ `118.517 MHz` (`WNS = +2.372 ns`) | `04_fpga_hil/export/utilization_post_impl.rpt` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Hardware `128-bit` `axi_dma` Frame Latency vs. `137.50 us` Budget | **`12.242 us`** (**`11.23x` real-time headroom**) | `04_fpga_hil/export/hil_otfs_silicon_summary.json` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Speedup vs. L1/L2-Cached ARMv8 128-bit NEON SIMD (`138.24 us`) | **`11.29x`** (`37.64x` vs Cached `float32`) | `04_fpga_hil/export/uart_com7_otfs_live.log` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | 100-Frame Distinct Wireless Dataset Verification | **`100 / 100` unique `CRC-32` matches (`0 / 819,200` word errors)** | `04_fpga_hil/export/uart_com7_otfs_live.log` |

---

## Architecture & Visual Walkthrough

### 1. Full-Wave 10.50 GHz 8-Port Dual-Polarized V2X Subarray (`Ansys HFSS 2025 R2`)
![HFSS 10.50 GHz V2X Subarray](docs/figures/fig1_hfss_10p5g_v2x_dualpol_subarray.png)

### 2. Reverse-Mode CUDA Differentiable Corridor Calibration & 2D Delay-Doppler Channel (`Sionna RT 2.2.1`)
![Sionna CUDA AD & Delay-Doppler Channel](docs/figures/fig2_sionna_cuda_ad_corridor_and_dd_channel.png)

### 3. Extreme-Mobility (`30..300 km/h`) & `250 km/h` SNR Waterfall: 5G NR CP-OFDM vs. 6G Zak-OTFS
![OTFS vs CP-OFDM Speed & SNR Benchmarks](docs/figures/fig3_otfs_vs_ofdm_250kmh_speed_and_snr.png)

### 4. `250 km/h` 16-QAM Constellations & Imperfect Delay-Doppler Pilot CSI Robustness
![16-QAM Constellations & Imperfect CSI](docs/figures/fig4_constellation_and_imperfect_csi_250kmh.png)

### 5. `10-Byte` Unfolded `OTFS_ZAK_240DSP_DUT` Simulink HDL Coder Pipeline (`II = 1`, `0 / 8,192` Mismatches)
![Simulink 240-DSP Zak-OTFS Architecture](docs/figures/fig5_simulink_240dsp_zak_sfft_architecture.png)

The `Q2.13` systolic datapath processes one complete `8`-Doppler-bin row (`8` complex 16-QAM symbols = `32` Gray-coded bits) every clock cycle (`II = 1`, `15`-cycle latency) using only `5` runtime-programmable `int16` parameters (`10 bytes` over local `AXI4-Lite`):
- `alpha1 = 8831` (`1.0780`), `alpha2 = 14000` (`1.7090`), `beta2 = -4096` (`-0.5000`), `tau1 = 5500` (`0.6714`), `tau2 = 7385` (`0.9015`).

### 6. Live Physical AUP-ZU3 (`XCZU3EG`) Silicon-in-the-Loop Telemetry & Fair ARMv8 NEON Benchmark
![Live AUP-ZU3 Silicon Telemetry](docs/figures/fig6_live_aup_zu3_silicon_dma_and_100frames.png)

| Same-Chip Compute Target (`XCZU3EG`, `4,096` 16-QAM Symbols / `30.72 MHz` Frame) | Cache / Vector Config | Measured Latency (`us`) | Real-Time vs. `137.50 us` Frame | FPGA Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **PL `OTFS_ZAK_240DSP_DUT` (`281` `DSP48E2`, `128-bit` `axi_dma`)** | **`II = 1` Systolic @ `118.52 MHz`** | **`12.242 us`** | **`11.23x` faster (`REAL-TIME`)** | **`1.00x`** |
| ARM Cortex-A53 Hand-Vectorized `128-bit` NEON SIMD (`<arm_neon.h>`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `138.24 us` | `1.01x` frame (`0` bit err) | **`11.29x`** |
| ARM Cortex-A53 Hardware `float32` FPU | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `460.83 us` | `3.35x` frame | **`37.64x`** |
| ARM Cortex-A53 Scalar `int16` (`-O3`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `553.76 us` | `4.03x` frame | **`45.23x`** |
| ARM Cortex-A53 Scalar `int16` (Uncached OCM Diagnostic) | I-Cache Only, D-Cache Off | `8165.90 us` | `59.4x` frame | `667.04x` |

---

## Repository Structure & Clean-Clone Reproducibility

```text
fr3-otfs-delay-doppler-simulink-aup-zu3/
├── 01_hfss_otfs_v2x/          # Ansys HFSS 2025 R2 10.50 GHz 8-port V2X subarray + committed .s8p
├── 02_sionna_otfs/            # NVIDIA Sionna RT 2.2.1 CUDA AD corridor opt + 30..300 km/h OTFS vs OFDM
├── 03_simulink_rtl/           # Programmatic Simulink (otfs_zak_sfft_240dsp.slx) + HDL Coder Verilog RTL
├── 04_fpga_hil/               # 128-bit AXI-DMA wrapper, Vivado 2026.1 flow, EL3 NEON C firmware & HIL logs
├── 05_figures_audit/          # 300-DPI IEEE figure & README generators
├── 06_blender_60s_film/       # 60-second (1,440-frame) 1080p Blender 5.2 Cycles OptiX film pipeline
├── docs/figures/              # Committed 300-DPI IEEE publication figures
└── tests/verify_project6_otfs.py  # Independent S-parameter passivity, bit-exact Q2.13 & CRC-32 audit
```

Run the independent physics, fixed-point arithmetic, and silicon checksum audit from a clean clone (requires only `numpy`):

```bash
python tests/verify_project6_otfs.py
```
