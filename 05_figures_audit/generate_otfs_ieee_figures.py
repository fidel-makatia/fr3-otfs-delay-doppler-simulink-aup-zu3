"""
Stage 5 (Project #2 / Repo #6) — Generate 6 Publication-Grade 300-DPI IEEE Figures
for `fr3-otfs-delay-doppler-simulink-aup-zu3`.

Explicitly separates:
  - [SIMULATED EM + CUDA DIFFERENTIABLE RAY-TRACING DOMAIN]: Stages 1-2 (Ansys HFSS 2025 R2
    8-port 10.50 GHz V2X subarray + NVIDIA Sionna RT 2.2.1 `cuda_ad_mono_polarized`
    corridor calibration + 30..300 km/h continuous-delay/continuous-Doppler benchmarks)
  - [MEASURED PHYSICAL FPGA SILICON DOMAIN]: Stages 3-4 (Simulink HDL Coder `OTFS_ZAK_240DSP_DUT`
    + Live Real Digital AUP-ZU3 `XCZU3EG` 128-bit `axi_dma` telemetry, 4 Cortex-A53 modes
    including L1/L2-cached ARMv8 NEON SIMD, and 100 distinct wireless frames).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT     = Path(__file__).resolve().parent.parent
HFSS_DIR = ROOT / "01_hfss_otfs_v2x" / "export"
SIO_DIR  = ROOT / "02_sionna_otfs" / "export"
SIM_DIR  = ROOT / "03_simulink_rtl" / "export"
HIL_DIR  = ROOT / "04_fpga_hil" / "export"
FIG_DIR  = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
})


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def make_fig1() -> None:
    sp = load_csv(HFSS_DIR / "hfss_otfs_sparameters.csv")
    sc = load_csv(HFSS_DIR / "hfss_otfs_doppler_cone_scan_10p5GHz.csv")
    hf = json.loads((HFSS_DIR / "hfss_otfs_summary.json").read_text(encoding="utf-8"))

    f   = np.array([float(r["freq_ghz"]) for r in sp])
    s33 = np.array([float(r["s33_pola_db"]) for r in sp])
    s44 = np.array([float(r["s44_polb_db"]) for r in sp])
    s43 = np.array([float(r["s43_intrapatch_xpol_db"]) for r in sp])
    s53 = np.array([float(r["s53_eplane_copol_db"]) for r in sp])
    s64 = np.array([float(r["s64_hplane_copol_db"]) for r in sp])

    ang = np.array([float(r["scan_angle_deg"]) for r in sc])
    dop = np.array([float(r["doppler_250kmh_hz"]) for r in sc])
    apa = np.array([float(r["active_pola_db"]) for r in sc])
    apb = np.array([float(r["active_polb_db"]) for r in sc])
    xpd = np.array([float(r["active_xpd_db"]) for r in sc])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

    ax1.axvspan(10.30, 10.70, color="#0072B2", alpha=0.11, label="FR3 V2X 400 MHz Band (10.3-10.7 GHz)")
    ax1.axhline(-10.0, color="#444444", linestyle=":", lw=1.1, label="-10 dB Match Threshold")
    ax1.plot(f, s33, color="#0072B2", lw=2.2, label=f"Pol-A |S33| ({hf['s33_pola_10p5ghz_db']:.2f} dB @ 10.5G)")
    ax1.plot(f, s44, color="#D55E00", lw=2.2, label=f"Pol-B |S44| ({hf['s44_polb_10p5ghz_db']:.2f} dB @ 10.5G)")
    ax1.plot(f, s43, color="#009E73", lw=1.9, ls="--", label=f"Intra-Patch X-Pol |S43| ({hf['s43_intrapatch_xpol_isolation_10p5ghz_db']:.2f} dB)")
    ax1.plot(f, s53, color="#CC79A7", lw=1.7, ls="-.", label=f"E-Plane Coupling |S53| ({hf['s53_eplane_mutual_coupling_10p5ghz_db']:.2f} dB)")
    ax1.plot(f, s64, color="#56B4E9", lw=1.7, ls=":", label=f"H-Plane Coupling |S64| ({hf['s64_hplane_mutual_coupling_10p5ghz_db']:.2f} dB)")
    ax1.set_title("(a) Ansys HFSS 2025 R2 8-Port 10.50 GHz V2X Subarray (RO4350B)")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("S-Parameter Magnitude (dB)")
    ax1.set_xlim(9.80, 11.20)
    ax1.set_ylim(-42, 0)
    ax1.text(
        0.03, 0.05,
        f"Verified 8-Port Passivity: max sigma_max(S) = {hf['passivity_max_sigma_across_9p8_to_11p2ghz']:.4f} < 1.0",
        transform=ax1.transAxes, fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4F8FB", ec="#0072B2", alpha=0.92),
    )
    ax1.legend(loc="upper right", framealpha=0.92)

    ax2_r = ax2.twinx()
    l1 = ax2.plot(ang, apa, color="#0072B2", lw=2.1, label="Active Pol-A Reflection (dB)")
    l2 = ax2.plot(ang, apb, color="#D55E00", lw=2.1, ls="--", label="Active Pol-B Reflection (dB)")
    l3 = ax2_r.plot(ang, xpd, color="#009E73", lw=2.3, label=f"Active XPD ({hf['broadside_active_xpd_db']:.1f} dB Broadside)")
    ax2.set_title("(b) 10.50 GHz Doppler-Cone Scan (-60..+60 deg => +/-2.11 kHz @ 250 km/h)")
    ax2.set_xlabel("Corridor Scan Angle theta (deg)")
    ax2.set_ylabel("Active Reflection Coefficient (dB)")
    ax2_r.set_ylabel("Cross-Polarization Discrimination XPD (dB)", color="#009E73")
    ax2.set_xlim(-60, 60)
    ax2.set_ylim(-26, -2)
    ax2_r.set_ylim(10, 26)
    ax2_r.grid(False)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower center", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hfss_10p5g_v2x_dualpol_subarray.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    tr = load_csv(SIO_DIR / "differentiable_corridor_opt_trajectory.csv")
    hm = load_csv(SIO_DIR / "otfs_dd_channel_heatmap.csv")
    sio = json.loads((SIO_DIR / "sionna_otfs_summary.json").read_text(encoding="utf-8"))

    it  = np.array([int(r["iter"]) for r in tr])
    ut  = np.array([float(r["corridor_utility_score"]) for r in tr])
    yaw = np.array([float(r["yaw_deg"]) for r in tr])
    pit = np.array([float(r["pitch_deg"]) for r in tr])
    rol = np.array([float(r["slant_roll_deg"]) for r in tr])

    grid_db = np.zeros((12, 8), dtype=np.float64)
    d_ns = np.zeros(12)
    dop_hz = np.zeros(8)
    for r in hm:
        lb = int(r["delay_bin"])
        kb = int(r["doppler_bin"]) + 4
        grid_db[lb, kb] = float(r["power_db"])
        d_ns[lb] = float(r["delay_ns"])
        dop_hz[kb] = float(r["doppler_hz"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

    ax1_r = ax1.twinx()
    l1 = ax1.plot(it, ut, "o-", color="#0072B2", lw=2.3, ms=4.5, label="3-Waypoint Corridor Utility (dr.backward)")
    l2 = ax1_r.plot(it, yaw - yaw[0], "--", color="#D55E00", lw=1.8, label="Delta Yaw (deg)")
    l3 = ax1_r.plot(it, pit - pit[0], "-.", color="#009E73", lw=1.8, label="Delta Pitch (deg)")
    l4 = ax1_r.plot(it, rol - rol[0], ":", color="#CC79A7", lw=1.9, label="Delta Slant-Roll (deg)")
    ax1.set_title("(a) Sionna RT 2.2.1 CUDA Differentiable Corridor Calibration")
    ax1.set_xlabel("Reverse-Mode Differentiable Ray-Tracing Iteration")
    ax1.set_ylabel("Multi-Waypoint Dual-Pol Log-Utility", color="#0072B2")
    ax1_r.set_ylabel("Mechanical Orientation Shift (deg)")
    ax1_r.grid(False)
    lns = l1 + l2 + l3 + l4
    ax1.legend(lns, [l.get_label() for l in lns], loc="center right", framealpha=0.92)

    im = ax2.imshow(
        grid_db, aspect="auto", origin="lower", cmap="inferno", vmin=-38, vmax=0,
        extent=[dop_hz[0] / 1e3, dop_hz[-1] / 1e3, d_ns[0], d_ns[-1]],
    )
    cb = fig.colorbar(im, ax=ax2, pad=0.02)
    cb.set_label("Delay-Doppler Tap Power (dB)")
    ax2.set_title(f"(b) 2D Delay-Doppler Urban Canyon Impulse Response (250 km/h, fD={sio['max_doppler_250kmh_hz']:.0f} Hz)")
    ax2.set_xlabel("Zak-Doppler Frequency Bin (kHz)")
    ax2.set_ylabel("Excess Propagation Delay (ns)")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sionna_cuda_ad_corridor_and_dd_channel.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    sp = load_csv(SIO_DIR / "otfs_speed_sweep_30_to_300kmh.csv")
    sn = load_csv(SIO_DIR / "otfs_snr_sweep_250kmh.csv")

    v = np.array([float(r["speed_kmh"]) for r in sp])
    s = np.array([float(r["snr_db"]) for r in sn])

    def fl(rows: list[dict], key: str) -> np.ndarray:
        return np.maximum(np.array([float(r[key]) for r in rows]), 1.5e-5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    series = [
        ("ber_ofdm15_1tap",       "5G NR V2X CP-OFDM (15 kHz, 1-Tap LMMSE)",     "#D55E00", "s--", 1.9),
        ("ber_ofdm15_ici5",       "5G NR CP-OFDM (15 kHz, 5-Diag ICI-LMMSE)",    "#E69F00", "^-.", 1.9),
        ("ber_ofdm30_1tap",       "5G NR V2X CP-OFDM (30 kHz, 1-Tap LMMSE)",     "#CC79A7", "v--", 1.9),
        ("ber_otfs_mf",           "6G OTFS 1-Tap Delay-Doppler Matched Filter",  "#7F7F7F", "d:",  1.8),
        ("ber_otfs_uncal",        "6G Zak-OTFS Linear 3-Tap Rake + SFFT Only",   "#56B4E9", "P-.", 1.9),
        ("ber_otfs_du_fpga_q13",  "Proposed 240-DSP Q2.13 Unfolded Zak-OTFS",    "#0072B2", "o-",  2.6),
        ("ber_otfs_fp64_lmmse",   "Exact FP64 Full-Block 2D LMMSE Upper Bound",  "#009E73", "*--", 2.0),
    ]

    for key, lbl, col, fmt, lw in series:
        ax1.semilogy(v, fl(sp, key), fmt, color=col, lw=lw, ms=5.2, label=lbl)
        ax2.semilogy(s, fl(sn, key), fmt, color=col, lw=lw, ms=5.2, label=lbl)

    ax1.set_title("(a) Simulated 16-QAM BER vs. Mobility Speed (SNR = 22 dB, 10.50 GHz)")
    ax1.set_xlabel("Vehicle Speed (km/h)")
    ax1.set_ylabel("Uncoded 16-QAM Bit Error Rate (BER)")
    ax1.set_xlim(25, 305)
    ax1.set_ylim(1e-5, 3e-1)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    ax2.set_title("(b) Simulated 16-QAM BER Waterfall at Extreme Mobility (v = 250 km/h)")
    ax2.set_xlabel("Average Receive SNR (dB)")
    ax2.set_ylabel("Uncoded 16-QAM Bit Error Rate (BER)")
    ax2.set_xlim(7.5, 25.5)
    ax2.set_ylim(1e-5, 3e-1)
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_otfs_vs_ofdm_250kmh_speed_and_snr.png", dpi=300)
    plt.close(fig)


def make_fig4() -> None:
    cs = load_csv(SIO_DIR / "otfs_constellation_250kmh_22db.csv")
    ic = load_csv(SIO_DIR / "otfs_imperfect_csi_250kmh.csv")
    sio = json.loads((SIO_DIR / "sionna_otfs_summary.json").read_text(encoding="utf-8"))

    tx_i = np.array([float(r["tx_I"]) for r in cs])
    tx_q = np.array([float(r["tx_Q"]) for r in cs])
    of_i = np.array([float(r["ofdm15_I"]) for r in cs])
    of_q = np.array([float(r["ofdm15_Q"]) for r in cs])
    du_i = np.array([float(r["otfs_du_fpga_I"]) for r in cs])
    du_q = np.array([float(r["otfs_du_fpga_Q"]) for r in cs])

    nmse = np.array([float(r["csi_nmse_db"]) for r in ic])
    ber_c = np.maximum(np.array([float(r["ber_otfs_du_fpga_q13"]) for r in ic]), 1.5e-5)
    evm_c = np.array([float(r["evm_otfs_du_fpga_pct"]) for r in ic])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.8))

    r22 = sio["snr_22db_250kmh_benchmark"]
    ax1.scatter(of_i, of_q, s=11, c="#D55E00", alpha=0.52, label=f"CP-OFDM (EVM={r22['evm_ofdm15_1tap_pct']:.1f}%)")
    ax1.scatter(tx_i[:32], tx_q[:32], s=42, c="#111111", marker="+", lw=1.4, label="Ideal 16-QAM")
    ax1.set_title("(a) 5G NR CP-OFDM @ 250 km/h (ICI Collapse)")
    ax1.set_xlabel("In-Phase (I)")
    ax1.set_ylabel("Quadrature (Q)")
    ax1.set_xlim(-1.6, 1.6)
    ax1.set_ylim(-1.6, 1.6)
    ax1.legend(loc="upper right", framealpha=0.92)

    ax2.scatter(du_i, du_q, s=11, c="#0072B2", alpha=0.58, label=f"240-DSP Zak-OTFS (EVM={r22['evm_otfs_du_fpga_pct']:.2f}%)")
    ax2.scatter(tx_i[:32], tx_q[:32], s=42, c="#111111", marker="+", lw=1.4, label="Ideal 16-QAM")
    ax2.set_title("(b) Proposed 240-DSP Q2.13 Zak-OTFS @ 250 km/h")
    ax2.set_xlabel("In-Phase (I)")
    ax2.set_ylabel("Quadrature (Q)")
    ax2.set_xlim(-1.6, 1.6)
    ax2.set_ylim(-1.6, 1.6)
    ax2.legend(loc="upper right", framealpha=0.92)

    ax3_r = ax3.twinx()
    l1 = ax3.semilogy(nmse, ber_c, "o-", color="#0072B2", lw=2.3, ms=5.5, label="240-DSP Q2.13 BER")
    l2 = ax3_r.plot(nmse, evm_c, "s--", color="#009E73", lw=2.0, ms=5.0, label="RMS EVM (%)")
    ax3.set_title("(c) Imperfect Delay-Doppler Pilot CSI (250 km/h)")
    ax3.set_xlabel("Channel Estimation NMSE (dB)")
    ax3.set_ylabel("16-QAM Bit Error Rate (BER)", color="#0072B2")
    ax3_r.set_ylabel("RMS EVM (%)", color="#009E73")
    ax3_r.grid(False)
    lns = l1 + l2
    ax3.legend(lns, [l.get_label() for l in lns], loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_constellation_and_imperfect_csi_250kmh.png", dpi=300)
    plt.close(fig)


def make_fig5() -> None:
    sim = json.loads((SIM_DIR / "simulink_otfs_summary.json").read_text(encoding="utf-8"))
    sio = json.loads((SIO_DIR / "sionna_otfs_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.0))

    stages = [
        "Stage 1\n3-Tap Zak Rake\n(Cyc 0->2)",
        "Stage 2\n8-Pt SFFT\n(Cyc 2->6)",
        "Stage 3\nL1 Soft-Box\n(Cyc 6->9)",
        "Stage 4\nL2 Cyc-Doppler\n(Cyc 9->11)",
        "Stage 5\nMom+Soft-Box\n(Cyc 11->15)",
    ]
    dsps = [96, 8, 16, 96, 32]
    colors = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7"]

    bars = ax1.bar(stages, dsps, color=colors, edgecolor="#222222", width=0.54)
    ax1.tick_params(axis="x", labelsize=8.6)
    for b, v in zip(bars, dsps):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 2.5, f"{v} Mults", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Simulink HDL Coder `OTFS_ZAK_240DSP_DUT` Pipeline (II=1, 15 Cycles)")
    ax1.set_ylabel("Parallel Fixed-Point Multipliers (Q2.13)")
    ax1.set_ylim(0, 115)

    p_dict = sio["learned_q13_params"]
    names = list(p_dict.keys())
    vals  = [p_dict[k] / 8192.0 for k in names]
    bar_cols = ["#0072B2" if v >= 0 else "#D55E00" for v in vals]
    b2 = ax2.bar(names, vals, color=bar_cols, alpha=0.88, edgecolor="#111111", width=0.52)
    ax2.axhline(0.0, color="#333333", lw=1.0)
    for b, k in zip(b2, names):
        fv = p_dict[k] / 8192.0
        y_txt = fv + 0.05 if fv >= 0 else fv - 0.05
        va_txt = "bottom" if fv >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2.0, y_txt, f"{fv:+.3f}\n({p_dict[k]})", ha="center", va=va_txt, fontsize=8.2, fontweight="bold")
    ax2.set_title(f"(b) 5 Learned Parameters (10 Bytes Total) | Simulink Mismatches: {sim['bit_exact_mismatches_vs_python']}/{sim['total_int16_words_verified']}")
    ax2.set_ylabel("Calibrated Value (Float / Q2.13 Int16)")
    ax2.set_ylim(min(min(vals) * 1.55 - 0.20, -0.15), max(vals) * 1.35 + 0.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_simulink_240dsp_zak_sfft_architecture.png", dpi=300)
    plt.close(fig)


def make_fig6() -> None:
    hil = json.loads((HIL_DIR / "hil_otfs_silicon_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    res_names = ["DSP48E2", "CLB LUTs", "CLB Flip-Flops", "BRAM Tiles"]
    used = [
        hil["post_impl_dsp48e2_used"],
        hil["post_impl_lut_used"],
        hil["post_impl_ff_used"],
        hil["post_impl_bram_tiles_used"],
    ]
    avail = [360, 70560, 141120, 216]
    pcts = [100.0 * u / a for u, a in zip(used, avail)]

    b1 = ax1.barh(res_names, pcts, color=["#0072B2", "#009E73", "#56B4E9", "#E69F00"], edgecolor="#222222", height=0.52)
    for b, u, a, p in zip(b1, used, avail, pcts):
        ax1.text(p + 1.8, b.get_y() + b.get_height() / 2.0, f"{u:,} / {a:,} ({p:.1f}%)", va="center", fontsize=8.6, fontweight="bold")
    ax1.set_title(f"(a) Physical AUP-ZU3 (XCZU3EG) Utilization @ {hil['pl_clock_mhz']:.2f} MHz (WNS={hil['wns_ns']:+.3f} ns)")
    ax1.set_xlabel("Zynq UltraScale+ XCZU3EG Resource Utilization (%)")
    ax1.set_xlim(0, 114)

    modes = [
        f"FPGA {hil['post_impl_dsp48e2_used']}-DSP\n128b AXI-DMA",
        "137.50 us 6G\nReal-Time Frame",
        "ARMv8 NEON\nSIMD (L1/L2$)",
        "ARM FP32 FPU\n(L1/L2$ -O3)",
        "ARM Scalar\n(L1/L2$ -O3)",
    ]
    lats = [
        hil["fpga_dma_latency_us"],
        hil["radio_frame_budget_us"],
        hil["arm_cached_neon_simd_us"],
        hil["arm_cached_fp32_us"],
        hil["arm_cached_scalar_o3_us"],
    ]
    cols = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#D55E00"]
    b2 = ax2.bar(modes, lats, color=cols, edgecolor="#222222", width=0.56)
    ax2.set_yscale("log")
    for b, v in zip(b2, lats):
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.2f} us", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_title(
        f"(b) Live Silicon Latency ({hil['speedup_vs_cached_neon']}x vs NEON | "
        f"{hil['distinct_frames_passed']}/{hil['distinct_frames_tested']} Distinct CRC-32s)"
    )
    ax2.set_ylabel("Measured Frame Processing Time (us, log scale)")
    ax2.set_ylim(3.0, max(lats) * 3.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_live_aup_zu3_silicon_dma_and_100frames.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"[Figures-OTFS] Generated 6 IEEE 300-DPI figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
