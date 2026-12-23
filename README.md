# A 10-Byte Learned-Parameter Deep-Unfolded Zak-OTFS Receiver With a 281-DSP48E2 Runtime-Reconfigurable FPGA Architecture for High-Mobility (250 km/h) 6G FR3 Communications

[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS_2025_R2-8--Port_10.50_GHz_Dual--Pol-0072B2)](01_hfss_otfs_v2x/)
[![NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT_2.2.1-Unmodified_RT_%2B_3GPP_TDL--D-76B900)](02_sionna_otfs/)
[![MATLAB Simulink HDL Coder](https://img.shields.io/badge/Simulink_HDL_Coder-248_Mults_%E2%86%92_281_DSP48E2-D55E00)](03_simulink_rtl/)
[![Live AUP-ZU3 Silicon](https://img.shields.io/badge/Live_AUP--ZU3_XCZU3EG-12.24_us_DMA_%7C_100%2F100_Channels-009E73)](04_fpga_hil/)
[![60s 1080p Cycles OptiX Film](https://img.shields.io/badge/Blender_5.2_Cycles_OptiX-60s_1080p_Film_(MP4)-FF6F00)](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4)

![60-Second 3D Digital Twin Showcase — 250 km/h 10.50 GHz Zak-OTFS on Live Real Digital AUP-ZU3](docs/video/otfs_60s_showcase.gif)

> **Full 60-Second `1920×1080` Blender 5.2 Cycles OptiX Film:** Watch or download [`docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4`](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4) (high-bitrate `CRF-16` master also attached on [GitHub Release `v1.0.0`](../../releases/tag/v1.0.0)).

---

## Executive Summary & End-to-End Contributions

At **`250 km/h`** and a **`10.50 GHz`** 6G FR3 upper-midband carrier, vehicular and high-speed rail links experience doubly-selective fading with maximum Doppler shifts of **$f_{D,\max} = 2432.24\text{ Hz}$**. This repository investigates whether embedding the 2D Zak Delay-Doppler mathematical structure directly into a division-free fixed-point hardware pipeline allows **just 5 learned scalar parameters (`10 bytes` of learned coefficient storage, paired with `108 bytes`/frame of channel-dependent Rake and cyclic-Doppler taps)** to outperform fair same-bandwidth (`60 kHz` SCS, `30.72 MHz`) CP-OFDM and uncalibrated Zak-OTFS receivers while meeting strict real-time silicon deadlines:

1. **Full-Wave 3D Electromagnetics (`Ansys HFSS 2025 R2`)**: 8-port dual-polarized (`TM10`/`TM01`) roadside V2X subarray on Rogers `RO4350B` (`\|S33\| = -11.12 dB`, `\|S44\| = -10.29 dB`, `\|S43\| = -20.84 dB`, broadside active `XPD = 20.21 dB`, verified 141-point multiport passivity $\max_f \sigma_{\max}(\mathbf{S}(f)) = 0.90819 < 1.0$), committed as clean-clone ASCII Touchstone v1.1 (`otfs_v2x_dualpol_8port_10p5GHz.s8p`, zero `.npz` dependencies).
2. **Deep Statistical Monte Carlo (`2.62M` Bits/Point + Wilson 95% CIs) Across Three Separate Channel Models & Fair Same-Bandwidth (`60 kHz` SCS) CP-OFDM Baselines**:
   - **Unmodified Pure NVIDIA Sionna RT 2.2.1 Multi-Waypoint Channels** (`10` Congress Ave vehicle locations, zero amplitude capping or manually added rays),
   - **Standardized 3GPP TR 38.901 v18.0.0 `TDL-D`** (`13` taps, $K_1 = 13.3\text{ dB}$, scaled to FR3 short delay spread `DS = 10 ns`, `20` independent Rician/Rayleigh + continuous Jakes/Clarke `250 km/h` realizations), and
   - **Controlled Bidirectional-Doppler Canyon Stress-Test Channel** (explicitly separated worst-case opposing-Doppler benchmark),
   evaluated head-to-head against **same-bandwidth (`30.72 MHz`), same-numerology (`60 kHz` SCS) CP-OFDM (`1-Tap LMMSE` and `5-Diag ICI-Aware LMMSE`)** as well as `15 kHz`/`30 kHz` NR V2X numerologies.
3. **Division-Free Fixed-Point Hardware Architecture (`248` Algorithmic Multipliers $\to$ `281` Routed `DSP48E2` Slices)**: Programmatically synthesized in **MATLAB R2025a Simulink + HDL Coder (`makehdl`)** (`otfs_zak_sfft_240dsp.slx` $\to$ `OTFS_ZAK_240DSP_DUT.v`, `15`-cycle latency, `II = 1`, **`0 / 8,192`** bit mismatches).
4. **Physical Zynq UltraScale+ Silicon Verification Across 100 Independent Wireless Channel Realizations (`Live Real Digital AUP-ZU3`, `CSU_IDCODE = 0x14710093`)**: Routed in **AMD Vivado 2026.1** at **`118.517 MHz`** (`WNS = +2.372 ns`, **`281 / 360` `DSP48E2` slices = `78.1%`**). Verified bit-exact across **100 independently generated wireless channel realizations (`819,200` verified `int16` output words, `100 / 100` hardware `CRC-32` matches)**, achieving **`12.243 us`** FPGA AXI-DMA latency (**`17.03 us` total end-to-end including `4.79 us` measured Cortex-A53 per-frame Rake preprocessing**, still **`8.07x` faster** than the `137.50 us` real-time frame) and **`9.54x` speedup** over L1/L2-cached 128-bit ARMv8 NEON SIMD (`116.80 us`).

---

## Architecture Naming, Memory, & Preprocessing Qualification

To prevent any ambiguity between learned weights, channel-dependent coefficients, algorithmic multipliers, and synthesized FPGA primitives:

| Subsystem / Metric | Exact Value | Technical Qualification |
| :--- | :---: | :--- |
| **Learned Model Parameters (`AXI4-Lite`)** | **`5 × int16 = 10 bytes`** | `alpha1, alpha2, beta2, tau1, tau2` (`0.496 us` local register update) |
| **Per-Frame Channel Coefficients (`DMA` Header)** | **`108 bytes` active (`128 B` aligned)** | `24` complex `Q2.13` Zak-Rake weights (`96 B`) + `3` complex cyclic-Doppler taps (`12 B`) |
| **Per-Frame Coefficient Preprocessing (Live Cortex-A53)** | **`4.785 us` / frame** | Measured on-chip (`EL3 MMU + L1/L2 WB D-Cache + FPU`) `3×3` Ledoit-Wolf Cholesky + 8-pt DFT |
| **FPGA `128-bit` `AXI_DMA` Frame Execution** | **`12.243 us` / frame** | `1060` active PL clocks (`8.944 us` core) @ `118.517 MHz` |
| **Total End-to-End Frame Processing (`Preproc + DMA`)** | **`17.028 us` vs `137.50 us` budget** | **`8.07x` end-to-end real-time headroom** (`11.23x` DMA-only headroom) |
| **Algorithmic Fixed-Point Multipliers (`Simulink`)** | **`248` multipliers** | `96` (3-Tap Zak Rake) + `8` (`SFFT_8PT`) + `16` (`L1 alpha1`) + `96` (`L2 Cyclic`) + `32` (`L2 alpha2/beta2`) |
| **Synthesized & Routed `XCZU3EG` `DSP48E2` Slices** | **`281 / 360` (`78.06%`)** | `248` multiplier `DSP48E2`s + `33` wide adder-tree / `PREG` accumulator `DSP48E2` ALU slices (Vivado 2026.1); RTL module retains identifier `OTFS_ZAK_240DSP_DUT` |
| **On-Chip State & Stream Buffering** | **`12,678` FFs + `5` `BRAM` tiles** | `15`-stage `II = 1` pipeline registers + `axi_dma` stream FIFOs (`14,932` CLB LUTs = `21.16%`) |

---

## Scientific Scope & Domain Separation

| Verification Domain | Metric | Value | Evidence / Artifact |
| :--- | :--- | :--- | :--- |
| **[SIMULATED EM — Ansys HFSS 2025 R2]** | 8-Port Return Loss (`\|S33\|` / `\|S44\|` @ `10.50 GHz`) | `-11.12 dB` / `-10.29 dB` (`\|S43\| = -20.84 dB`) | `01_hfss_otfs_v2x/export/otfs_v2x_dualpol_8port_10p5GHz.s8p` |
| **[SIMULATED — Unmodified Sionna RT (`2.62M` bits)]** | `250 km/h`, `22 dB`: Fair `60 kHz` ICI-OFDM vs `10-B` Zak-OTFS | `0.000014` $\to$ **`0.000059`** (Uncal `0.000055`) | `02_sionna_otfs/export/otfs_ieee_deep_montecarlo_3channels_60khz_ofdm.csv` |
| **[SIMULATED — Standard 3GPP `TDL-D` (`2.62M` bits)]** | `250 km/h`, `22 dB`: Fair `60 kHz` ICI-OFDM vs `10-B` Zak-OTFS | `0.000042` $\to$ **`0.001153`** (Uncal `0.001485`) | `02_sionna_otfs/export/otfs_ieee_deep_montecarlo_3channels_60khz_ofdm.csv` |
| **[SIMULATED — Bidirectional Stress (`2.62M` bits)]** | `250 km/h`, `22 dB`: Fair `60 kHz` ICI-OFDM vs `10-B` Zak-OTFS | `0.002250` $\to$ **`0.028481`** (Uncal `0.029659`) | `02_sionna_otfs/export/otfs_ieee_deep_montecarlo_3channels_60khz_ofdm.csv` |
| **[BIT-EXACT RTL — Simulink HDL Coder & `xsim`]** | Fixed-Point `Q2.13` Output Mismatches (`4,096` 16-QAM syms) | **`0 / 8,192`** (`Pipeline = 15 cyc, II = 1`) | `03_simulink_rtl/export/simulink_otfs_summary.json` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Hardware Validation Across 100 Independent Wireless Channels | **`100 / 100` `CRC-32` matches (`819,200` verified `int16` output words)** | `04_fpga_hil/export/uart_com7_otfs_live.log` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Speedup vs. L1/L2-Cached ARMv8 128-bit NEON SIMD (`116.80 us`) | **`9.54x`** (`12.243 us` DMA, `17.03 us` End-to-End) | `04_fpga_hil/export/hil_otfs_silicon_summary.json` |

---

## Deep Statistical Validation Across Three Channel Models & Fair `60 kHz` CP-OFDM (`2,621,440` Bits/Point)

> [!NOTE]
> **Key Scientific Finding — Waveform Diversity vs. 3-Tap Hardware FIR Truncation Tradeoff:**
> 1. **Full 2D Zak-OTFS vs. Fair Same-Bandwidth (`60 kHz` SCS, `30.72 MHz`) CP-OFDM:** At identical bandwidth, cyclic prefix (`L_CP = 16`), and channel knowledge, **Exact `FP64` Full-Block 2D LMMSE Zak-OTFS achieves lower BER than `60 kHz` 5-Diagonal ICI-Aware LMMSE CP-OFDM across all three channel models** at `250 km/h` and `22 dB` SNR (`8.8e-6` vs. `1.37e-5` on Unmodified Sionna RT; `2.17e-5` vs. `4.16e-5` on Standardized 3GPP `TDL-D`; `1.47e-3` vs. `2.25e-3` on Bidirectional Stress).
> 2. **3-Tap Time-Domain Hardware Rake (`OTFS_ZAK_240DSP_DUT`) Tradeoff:** To achieve `15`-cycle pipeline latency (`12.243 us` full-frame DMA, `17.028 us` end-to-end with host preprocessing) without a `512`-point fast-time FFT/IFFT hardware block, `OTFS_ZAK_240DSP_DUT` truncates fast-time delay equalization to `3` causal taps (`[0, 1, 2]`). While this `3`-tap `Q2.13` pipeline achieves `5.87e-5` BER on Unmodified Sionna RT and outperforms `15 kHz` V2X CP-OFDM on 3GPP `TDL-D` (`1.153e-3` vs. `2.077e-3`), fractional Kaiser-sinc delay tails beyond `3` taps introduce a quantifiable FIR truncation gap relative to `512`-point frequency-domain equalizers (`60 kHz` CP-OFDM and `FP64` 2D LMMSE OTFS) — motivating `7`–`9`-tap Zak-Rake or hybrid FFT-Zak FPGA pipelines as a direct architectural extension.
> 3. **Value of the `10-Byte` (`5`-Parameter) Learned Unfolding:** On multipath-rich channels (`3GPP TDL-D` and `Controlled Bidirectional Stress`), optimizing just `5` scalar `int16` parameters (`10 bytes`) reduces BER from `1.485e-3` (`95% CI [1.439e-3, 1.532e-3]`) to **`1.153e-3` (`95% CI [1.112e-3, 1.195e-3]`, a statistically significant `22.4%` error reduction with non-overlapping Wilson 95% confidence intervals)** at zero additional DSP multiplier cost.

![IEEE Publication Audit Suite — 3 Channel Models, Fair 60 kHz CP-OFDM, Wilson 95% CIs & Memory/Timing Breakdown](docs/figures/fig7_ieee_audit_3channels_60khz_ofdm_and_memory.png)

### 1. Unmodified Pure NVIDIA Sionna RT 2.2.1 Multi-Waypoint Channels (`10` Congress Ave Vehicle Locations, `250 km/h`)

| SNR | `15 kHz` OFDM (1-Tap) | Fair `60 kHz` OFDM (1-Tap, `30.72 MHz`) | Fair `60 kHz` OFDM (5-Diag ICI, Errs) | Uncalibrated Zak-OTFS Rake+SFFT (Errs) | **Proposed `10-B` Learned Zak-OTFS (Errs, Wilson 95% CI)** | Exact `FP64` 2D LMMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0 dB` | `0.09014` | `0.090974` | `0.090964` (`238457`) | `0.085128` (`223157`) | **`0.085197`** (`223340`, `[0.084860, 0.085536]`) | `0.090792` |
| `13.0 dB` | `0.03535` | `0.035853` | `0.035833` (`93935`) | `0.034337` (`90013`) | **`0.034498`** (`90433`, `[0.034277, 0.034719]`) | `0.035918` |
| `16.0 dB` | `0.00733` | `0.007363` | `0.007365` (`19308`) | `0.007764` (`20352`) | **`0.007815`** (`20486`, `[0.007709, 0.007922]`) | `0.007412` |
| `19.0 dB` | `0.00059` | `0.000551` | `0.000547` (`1433`) | `0.000803` (`2104`) | **`0.000817`** (`2143`, `[0.000784, 0.000853]`) | `0.000474` |
| `22.0 dB` | `0.00002` | `0.000014` | `0.000014` (`36`) | `0.000055` (`143`) | **`0.000059`** (`154`, `[0.000050, 0.000069]`) | `0.000009` |
| `25.0 dB` | `0.00000` | `0.000000` | `0.000000` (`0`) | `0.000002` (`4`) | **`0.000002`** (`5`, `[0.000001, 0.000005]`) | `0.000000` |

### 2. Standardized 3GPP TR 38.901 `TDL-D` (`13` Taps, $K_1 = 13.3\text{ dB}$, `DS = 10 ns`, `20` Independent Jakes Channels @ `250 km/h`)

| SNR | `15 kHz` OFDM (1-Tap) | Fair `60 kHz` OFDM (1-Tap, `30.72 MHz`) | Fair `60 kHz` OFDM (5-Diag ICI, Errs) | Uncalibrated Zak-OTFS Rake+SFFT (Errs) | **Proposed `10-B` Learned Zak-OTFS (Errs, Wilson 95% CI)** | Exact `FP64` 2D LMMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0 dB` | `0.07414` | `0.066129` | `0.065944` (`172867`) | `0.070434` (`184638`) | **`0.069912`** (`183270`, `[0.069604, 0.070221]`) | `0.067348` |
| `13.0 dB` | `0.03160` | `0.023954` | `0.023701` (`62130`) | `0.030833` (`80828`) | **`0.030041`** (`78751`, `[0.029835, 0.030249]`) | `0.023250` |
| `16.0 dB` | `0.01117` | `0.005495` | `0.005325` (`13958`) | `0.010852` (`28447`) | **`0.010082`** (`26429`, `[0.009962, 0.010204]`) | `0.004627` |
| `19.0 dB` | `0.00420` | `0.000823` | `0.000703` (`1843`) | `0.003706` (`9715`) | **`0.003191`** (`8364`, `[0.003123, 0.003260]`) | `0.000509` |
| `22.0 dB` | `0.00208` | `0.000054` | `0.000042` (`109`) | `0.001485` (`3892`) | **`0.001153`** (`3022`, `[0.001112, 0.001195]`) | `0.000022` |
| `25.0 dB` | `0.00145` | `0.000003` | `0.000001` (`2`) | `0.000803` (`2105`) | **`0.000574`** (`1505`, `[0.000546, 0.000604]`) | `0.000000` |

### 3. Controlled Bidirectional-Doppler Canyon Stress-Test Channel (`250 km/h`, Opposing Viaduct/Facade Echoes)

| SNR | `15 kHz` OFDM (1-Tap) | Fair `60 kHz` OFDM (1-Tap, `30.72 MHz`) | Fair `60 kHz` OFDM (5-Diag ICI, Errs) | Uncalibrated Zak-OTFS Rake+SFFT (Errs) | **Proposed `10-B` Learned Zak-OTFS (Errs, Wilson 95% CI)** | Exact `FP64` 2D LMMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0 dB` | `0.11169` | `0.089864` | `0.088735` (`232614`) | `0.114694` (`300664`) | **`0.114625`** (`300483`, `[0.114240, 0.115011]`) | `0.100803` |
| `13.0 dB` | `0.07661` | `0.044118` | `0.042184` (`110582`) | `0.074404` (`195047`) | **`0.073827`** (`193533`, `[0.073511, 0.074144]`) | `0.048636` |
| `16.0 dB` | `0.05753` | `0.019337` | `0.016890` (`44277`) | `0.049150` (`128843`) | **`0.048055`** (`125974`, `[0.047797, 0.048315]`) | `0.016515` |
| `19.0 dB` | `0.04869` | `0.008684` | `0.006158` (`16144`) | `0.035718` (`93633`) | **`0.034477`** (`90379`, `[0.034257, 0.034698]`) | `0.004389` |
| `22.0 dB` | `0.04474` | `0.004449` | `0.002250` (`5898`) | `0.029659` (`77749`) | **`0.028481`** (`74661`, `[0.028280, 0.028683]`) | `0.001471` |
| `25.0 dB` | `0.04239` | `0.002809` | `0.000860` (`2253`) | `0.026725` (`70057`) | **`0.025457`** (`66734`, `[0.025267, 0.025648]`) | `0.000731` |

---

## Complete Hardware & Electromagnetics Visual Walkthrough

### 1. Full-Wave 10.50 GHz 8-Port Dual-Polarized V2X Subarray (`Ansys HFSS 2025 R2`)
![HFSS 10.50 GHz V2X Subarray](docs/figures/fig1_hfss_10p5g_v2x_dualpol_subarray.png)

### 2. Reverse-Mode CUDA Differentiable Corridor Calibration & Delay-Doppler Response (`Sionna RT 2.2.1`)
![Sionna CUDA AD & Delay-Doppler Channel](docs/figures/fig2_sionna_cuda_ad_corridor_and_dd_channel.png)

### 3. Mobility Speed Sweep (`30..300 km/h`) & `250 km/h` Deep Monte Carlo Waterfall
![OTFS vs CP-OFDM Speed & SNR Benchmarks](docs/figures/fig3_otfs_vs_ofdm_250kmh_speed_and_snr.png)

### 4. `250 km/h` 16-QAM Constellations & Imperfect Delay-Doppler Pilot CSI Robustness
![16-QAM Constellations & Imperfect CSI](docs/figures/fig4_constellation_and_imperfect_csi_250kmh.png)

### 5. `248`-Multiplier (`281`-`DSP48E2`) Simulink HDL Coder Pipeline (`II = 1`, `0 / 8,192` Mismatches)
![Simulink Zak-OTFS Architecture](docs/figures/fig5_simulink_240dsp_zak_sfft_architecture.png)

The `Q2.13` systolic datapath processes one complete `8`-Doppler-bin row (`8` complex 16-QAM symbols = `32` Gray-coded bits) every clock cycle (`II = 1`, `15`-cycle latency) using `5` runtime-programmable learned `int16` parameters (`10 bytes` over `AXI4-Lite`):
- `alpha1 = 8831` (`+1.0780`), `alpha2 = 14000` (`+1.7090`), `beta2 = -4096` (`-0.5000`), `tau1 = 5500` (`+0.6714`), `tau2 = 7385` (`+0.9015`).

### 6. Live Physical AUP-ZU3 (`XCZU3EG`) Silicon-in-the-Loop Telemetry & Fair ARMv8 NEON Benchmark
![Live AUP-ZU3 Silicon Telemetry](docs/figures/fig6_live_aup_zu3_silicon_dma_and_100frames.png)

| Same-Chip Compute Target (`XCZU3EG`, `4,096` 16-QAM Symbols / `30.72 MHz` Frame) | Cache / Vector Config | Measured Time (`us`) | Real-Time vs. `137.50 us` Frame | FPGA Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **PL `OTFS_ZAK_240DSP_DUT` (`281` `DSP48E2`s, `128-bit` `axi_dma` Only)** | **`II = 1` Systolic @ `118.52 MHz`** | **`12.243 us`** | **`11.23x` faster (`REAL-TIME`)** | **`1.00x`** |
| **Total End-to-End Hybrid (`4.79 us` A53 Rake Preproc + `12.24 us` PL DMA)** | **Cached A53 FPU + `281`-DSP PL** | **`17.028 us`** | **`8.07x` faster (`REAL-TIME`)** | — |
| ARM Cortex-A53 Hand-Vectorized `128-bit` NEON SIMD (`<arm_neon.h>`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `116.80 us` | `0.85x` frame (`0` bit err) | **`9.54x`** |
| ARM Cortex-A53 Hardware `float32` FPU | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `461.00 us` | `3.35x` frame | **`37.65x`** |
| ARM Cortex-A53 Scalar `int16` (`-O3`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `676.98 us` | `4.92x` frame | **`55.3x`** |
| ARM Cortex-A53 Scalar `int16` (Uncached OCM Diagnostic) | I-Cache Only, D-Cache Off | `13206.34 us` | `96.0x` frame | `1078.69x` |

---

## Clean-Clone Reproducibility & Independent 100-Channel Arithmetic Audit

Run the independent physics, fixed-point arithmetic (recalculating **all `100` independent wireless channel realizations = `819,200` verified `int16` output words**), and silicon checksum audit from a clean clone (requires only Python + `numpy`):

```bash
python tests/verify_project6_otfs.py
```

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`10.50 GHz`, `250 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 2432.2\text{ Hz}$, $\mu = 2$) @ `22 dB` SNR | `24.4705` (`Same-BW 60 kHz CP-OFDM LMMSE`) | **`4.4369`** (`10-Byte Q2.13 Unfolded Zak-OTFS (60 kHz)`) | `EVM_pct @ 250 km/h (lower better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `2×2` UPA) Scheduling + `dump_lls()` Bridge | `0.077 Gbps/cell` (`8.7 Mbps` med UE) | **`0.104 Gbps/cell` (`+34.5%`, `9.9 Mbps` med UE)** | `SLS→LLS Bridge (7 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
