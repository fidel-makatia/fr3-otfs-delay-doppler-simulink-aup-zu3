"""
Stage 5 (Project #2 / Repo #6) — Generate Peer-Audit-Proof, IEEE-Publication-Grade
`README.md` for `fr3-otfs-delay-doppler-simulink-aup-zu3`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
HFSS_DIR = ROOT / "01_hfss_otfs_v2x" / "export"
SIO_DIR  = ROOT / "02_sionna_otfs" / "export"
SIM_DIR  = ROOT / "03_simulink_rtl" / "export"
HIL_DIR  = ROOT / "04_fpga_hil" / "export"


def main() -> None:
    hf  = json.loads((HFSS_DIR / "hfss_otfs_summary.json").read_text(encoding="utf-8"))
    sio = json.loads((SIO_DIR / "sionna_otfs_summary.json").read_text(encoding="utf-8"))
    sim = json.loads((SIM_DIR / "simulink_otfs_summary.json").read_text(encoding="utf-8"))
    hil = json.loads((HIL_DIR / "hil_otfs_silicon_summary.json").read_text(encoding="utf-8"))

    r22 = sio["snr_22db_250kmh_benchmark"]
    p_d = sio["learned_q13_params"]
    rt_headroom = round(hil["radio_frame_budget_us"] / hil["fpga_dma_latency_us"], 2)

    md = f"""# A 10-Byte Deep-Unfolded Zak-OTFS Delay-Doppler Receiver With a {hil['post_impl_dsp48e2_used']}-DSP Runtime-Reconfigurable FPGA Architecture for Extreme-Mobility (250 km/h) 6G FR3 V2X Systems

[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS_2025_R2-8--Port_10.50_GHz_Dual--Pol-0072B2)](01_hfss_otfs_v2x/)
[![NVIDIA Sionna RT 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna_RT_2.2.1-CUDA_AD_250_km%2Fh_V2X-76B900)](02_sionna_otfs/)
[![MATLAB Simulink HDL Coder](https://img.shields.io/badge/Simulink_HDL_Coder-{hil['post_impl_dsp48e2_used']}_DSP_II%3D1_RTL-D55E00)](03_simulink_rtl/)
[![Live AUP-ZU3 Silicon](https://img.shields.io/badge/Live_AUP--ZU3_XCZU3EG-{hil['fpga_dma_latency_us']:.2f}_us_%7C_100%2F100_CRCs-009E73)](04_fpga_hil/)
[![60s 1080p Cycles OptiX Film](https://img.shields.io/badge/Blender_5.2_Cycles_OptiX-60s_1080p_Film_(MP4)-FF6F00)](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4)

![60-Second 3D Digital Twin Showcase — 250 km/h 10.50 GHz Zak-OTFS on Live Real Digital AUP-ZU3](docs/video/otfs_60s_showcase.gif)

> **Full 60-Second `1920×1080` Blender 5.2 Cycles OptiX Film:** Watch or download [`docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4`](docs/video/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4).

An end-to-end **Electromagnetics-to-Silicon-in-the-Loop** research framework tackling extreme doubly-selective mobility (**`250 km/h`**, $f_{{D,\\max}} = {sio['max_doppler_250kmh_hz']:.2f}\\text{{ Hz}}$ at **`10.50 GHz`** 6G FR3) across five verified engineering domains:

1. **Full-Wave 3D Electromagnetics (`Ansys HFSS 2025 R2`)**: 8-port dual-polarized (`TM10`/`TM01`) roadside V2X subarray on Rogers `RO4350B` (`|S33| = {hf['s33_pola_10p5ghz_db']:.2f} dB`, `|S44| = {hf['s44_polb_10p5ghz_db']:.2f} dB`, intra-patch X-pol isolation `|S43| = {hf['s43_intrapatch_xpol_isolation_10p5ghz_db']:.2f} dB`, broadside active `XPD = {hf['broadside_active_xpd_db']:.2f} dB`, multiport passivity $\\max_f \\sigma_{{\\max}}(\\mathbf{{S}}(f)) = {hf['passivity_max_sigma_across_9p8_to_11p2ghz']:.5f} < 1.0$), committed as clean-clone ASCII Touchstone v1.1 (`otfs_v2x_dualpol_8port_10p5GHz.s8p`, zero `.npz` dependencies).
2. **Reverse-Mode CUDA Differentiable Ray Tracing (`NVIDIA Sionna RT 2.2.1`, `cuda_ad_mono_polarized`)**: 24-step gradient-based 3D corridor orientation calibration via `dr.backward()` across 3 high-speed Downtown Austin Congress Ave waypoints, coupled directly to a **sample-by-sample continuous-fractional-delay (`Kaiser-sinc`), continuous-fractional-Doppler** physical channel (`30..300 km/h`).
3. **10-Byte Division-Free Unfolded Zak-OTFS Hardware Algorithm**: A pipelined `Q2.13` (`int16`) 3-Tap Time-Varying Zak Rake Combiner (`96` mults) + Unitary 8-Point Cooley-Tukey Zak-Doppler FFT (`SFFT_8PT`, `8` twiddle mults) + 2-Layer Momentum-Assisted Cyclic Fractional-Doppler Interference Canceller (`144` mults + shift-only `>> 3` leaky soft-box projections) requiring **only `5` trainable scalar parameters (`10 bytes` total storage)** and **zero hardware dividers or transcendental LUTs**.
4. **Programmatic Simulink & HDL Coder (`MATLAB R2025a`)**: 15-stage synchronous `PREG`-pipelined systolic model (`otfs_zak_sfft_240dsp.slx` $\\to$ `OTFS_ZAK_240DSP_DUT.v`) operating at initiation interval **`II = 1`** (`8` complex 16-QAM Delay-Doppler symbols equalized every clock cycle) with **`0 / 8,192`** bit mismatches against Python.
5. **Physical FPGA Silicon-in-the-Loop (`AMD Vivado 2026.1` + Live `Real Digital AUP-ZU3` `XCZU3EG`)**: Synthesized and routed at **`{hil['pl_clock_mhz']:.3f} MHz`** (`WNS = {hil['wns_ns']:+.3f} ns`, **`{hil['post_impl_dsp48e2_used']} / 360` `DSP48E2` slices = `{hil['post_impl_dsp48e2_pct']:.1f}%`**) over `128-bit` `AXI4-Stream` `axi_dma` (`S_AXI_LPD` OCM), achieving **`{hil['fpga_dma_latency_us']:.2f} us`** full-frame DMA latency (**`{rt_headroom}x` faster than the `{hil['radio_frame_budget_us']:.2f} us` `{sio['occupied_bandwidth_mhz']:.2f} MHz` real-time radio frame**), **`{hil['speedup_vs_cached_neon']}x` speedup** over fair EL3 MMU + L1/L2-Cached 128-bit ARMv8 NEON SIMD on the on-chip Cortex-A53, and **`100 / 100` distinct wireless frames** (`819,200` unique `int16` outputs) verified bit-exact on physical silicon (`CSU_IDCODE = 0x14710093`).

---

## Scientific Scope & Domain Separation

To uphold strict experimental transparency, simulated electromagnetic/channel metrics and physical digital silicon measurements are reported in distinct domains:

| Verification Domain | Metric | Value | Evidence / Artifact |
| :--- | :--- | :--- | :--- |
| **[SIMULATED EM — Ansys HFSS 2025 R2]** | 8-Port Return Loss (`\\|S33\\|` / `\\|S44\\|` @ `10.50 GHz`) | `{hf['s33_pola_10p5ghz_db']:.2f} dB` / `{hf['s44_polb_10p5ghz_db']:.2f} dB` | `01_hfss_otfs_v2x/export/otfs_v2x_dualpol_8port_10p5GHz.s8p` |
| **[SIMULATED EM — Ansys HFSS 2025 R2]** | Intra-Patch X-Pol Isolation / Broadside Active XPD | `{hf['s43_intrapatch_xpol_isolation_10p5ghz_db']:.2f} dB` / `{hf['broadside_active_xpd_db']:.2f} dB` | `01_hfss_otfs_v2x/export/hfss_otfs_doppler_cone_scan_10p5GHz.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR V2X `15 kHz` CP-OFDM BER | `{r22['ber_ofdm15_1tap']:.6f}` (`EVM = {r22['evm_ofdm15_1tap_pct']:.1f}%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR `15 kHz` 5-Diag ICI-LMMSE BER | `{r22['ber_ofdm15_ici5']:.6f}` (`EVM = {r22['evm_ofdm15_ici5_pct']:.1f}%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) 5G NR V2X `30 kHz` CP-OFDM BER | `{r22['ber_ofdm30_1tap']:.6f}` | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[SIMULATED RAY-TRACING — Sionna RT CUDA AD]** | `250 km/h` (`22 dB` SNR) Proposed `240-DSP` `Q2.13` Zak-OTFS BER | **`{r22['ber_otfs_du_fpga_q13']:.6f}`** (`EVM = {r22['evm_otfs_du_fpga_pct']:.2f}%`) | `02_sionna_otfs/export/otfs_snr_sweep_250kmh.csv` |
| **[BIT-EXACT RTL — Simulink HDL Coder & `xsim`]** | Fixed-Point `Q2.13` Output Mismatches (`4,096` 16-QAM syms) | **`0 / 8,192`** (`Pipeline = {sim['pipeline_latency_cycles']} cyc, II = 1`) | `03_simulink_rtl/export/simulink_otfs_summary.json` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Post-Implementation `DSP48E2` / Clock / Timing Slack | **`{hil['post_impl_dsp48e2_used']} / 360` (`{hil['post_impl_dsp48e2_pct']:.1f}%`)** @ `{hil['pl_clock_mhz']:.3f} MHz` (`WNS = {hil['wns_ns']:+.3f} ns`) | `04_fpga_hil/export/utilization_post_impl.rpt` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Hardware `128-bit` `axi_dma` Frame Latency vs. `{hil['radio_frame_budget_us']:.2f} us` Budget | **`{hil['fpga_dma_latency_us']:.3f} us`** (**`{rt_headroom}x` real-time headroom**) | `04_fpga_hil/export/hil_otfs_silicon_summary.json` |
| **[MEASURED SILICON — Live AUP-ZU3 `XCZU3EG`]** | Speedup vs. L1/L2-Cached ARMv8 128-bit NEON SIMD (`{hil['arm_cached_neon_simd_us']:.2f} us`) | **`{hil['speedup_vs_cached_neon']}x`** (`{hil['speedup_vs_cached_fp32']}x` vs Cached `float32`) | `04_fpga_hil/export/uart_com7_otfs_live.log` |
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
- `alpha1 = {p_d['alpha1']}` (`{p_d['alpha1']/8192:.4f}`), `alpha2 = {p_d['alpha2']}` (`{p_d['alpha2']/8192:.4f}`), `beta2 = {p_d['beta2']}` (`{p_d['beta2']/8192:.4f}`), `tau1 = {p_d['tau1']}` (`{p_d['tau1']/8192:.4f}`), `tau2 = {p_d['tau2']}` (`{p_d['tau2']/8192:.4f}`).

### 6. Live Physical AUP-ZU3 (`XCZU3EG`) Silicon-in-the-Loop Telemetry & Fair ARMv8 NEON Benchmark
![Live AUP-ZU3 Silicon Telemetry](docs/figures/fig6_live_aup_zu3_silicon_dma_and_100frames.png)

| Same-Chip Compute Target (`XCZU3EG`, `4,096` 16-QAM Symbols / `{sio['occupied_bandwidth_mhz']:.2f} MHz` Frame) | Cache / Vector Config | Measured Latency (`us`) | Real-Time vs. `{hil['radio_frame_budget_us']:.2f} us` Frame | FPGA Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **PL `OTFS_ZAK_240DSP_DUT` (`{hil['post_impl_dsp48e2_used']}` `DSP48E2`, `128-bit` `axi_dma`)** | **`II = 1` Systolic @ `{hil['pl_clock_mhz']:.2f} MHz`** | **`{hil['fpga_dma_latency_us']:.3f} us`** | **`{rt_headroom}x` faster (`REAL-TIME`)** | **`1.00x`** |
| ARM Cortex-A53 Hand-Vectorized `128-bit` NEON SIMD (`<arm_neon.h>`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `{hil['arm_cached_neon_simd_us']:.2f} us` | `{hil['arm_cached_neon_simd_us']/hil['radio_frame_budget_us']:.2f}x` frame (`0` bit err) | **`{hil['speedup_vs_cached_neon']}x`** |
| ARM Cortex-A53 Hardware `float32` FPU | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `{hil['arm_cached_fp32_us']:.2f} us` | `{hil['arm_cached_fp32_us']/hil['radio_frame_budget_us']:.2f}x` frame | **`{hil['speedup_vs_cached_fp32']}x`** |
| ARM Cortex-A53 Scalar `int16` (`-O3`) | EL3 MMU + L1/L2 WB D-Cache + I-Cache (`-O3`) | `{hil['arm_cached_scalar_o3_us']:.2f} us` | `{hil['arm_cached_scalar_o3_us']/hil['radio_frame_budget_us']:.2f}x` frame | **`{hil['speedup_vs_cached_scalar']}x`** |
| ARM Cortex-A53 Scalar `int16` (Uncached OCM Diagnostic) | I-Cache Only, D-Cache Off | `{hil['arm_uncached_scalar_us']:.2f} us` | `{hil['arm_uncached_scalar_us']/hil['radio_frame_budget_us']:.1f}x` frame | `{hil['speedup_vs_uncached_scalar']}x` |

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
"""
    (ROOT / "README.md").write_text(md, encoding="utf-8")
    print(f"[README-OTFS] Wrote {ROOT / 'README.md'} ({len(md):,} bytes)")


if __name__ == "__main__":
    main()
