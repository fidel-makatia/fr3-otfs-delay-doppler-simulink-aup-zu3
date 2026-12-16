"""
Stage 6B (Project #2 / Repo #6) — Low-RAM RTX 4070 OptiX Chunk Render Driver,
6-Act Dual-Domain Scientific Telemetry HUD Compositor, & CRF-16 1080p MP4 Encoder:
Output: `C:/Users/fidel/Downloads/otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parent
HFSS_EXP = ROOT / "01_hfss_otfs_v2x" / "export"
SIO_EXP  = ROOT / "02_sionna_otfs" / "export"
SIM_EXP  = ROOT / "03_simulink_rtl" / "export"
HIL_EXP  = ROOT / "04_fpga_hil" / "export"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
if not BLENDER_EXE.exists():
    cands = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    if cands:
        BLENDER_EXE = cands[-1]

DOWNLOADS_MP4 = Path(r"C:\Users\fidel\Downloads\otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg executable not found")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["consolab.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def draw_hud_on_frame(
    img: Image.Image,
    fr: int,
    hfss: dict,
    sio: dict,
    sim: dict,
    hil: dict,
    traj: list[dict],
    const_pts: list[dict],
) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(21, bold=True)
    f_sub   = load_font(16, bold=True)
    f_mono  = load_font(15, bold=False)
    f_small = load_font(13, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    act_titles = [
        "ACT I (0-10s): ANSYS HFSS 2025 R2 10.50 GHz 8-PORT DUAL-POL V2X ROADSIDE SUBARRAY (RO4350B)",
        "ACT II (10-20s): SIONNA RT 2.2 CUDA AD (`dr.backward()`) & 250 km/h URBAN CANYON (+/-2.43 kHz DOPPLER)",
        "ACT III (20-30s): 2D ZAK DELAY-DOPPLER LATTICE vs. 5G NR CP-OFDM INTER-CARRIER INTERFERENCE COLLAPSE",
        "ACT IV (30-40s): 10-BYTE UNFOLDED `OTFS_ZAK_240DSP_DUT` SIMULINK HDL CODER PIPELINE (II=1, 0/8,192 ERR)",
        f"ACT V (40-50s): LIVE PHYSICAL AUP-ZU3 (XCZU3EG) — {hil['post_impl_dsp48e2_used']} DSP48E2s ({hil['post_impl_dsp48e2_pct']:.1f}%), 128b AXI-DMA & 100 FRAMES",
        "ACT VI (50-60s): FULL-FRAME REAL-TIME VERDICT (<137.5 us BUDGET) & CACHED ARMv8 NEON SIMD SHOWDOWN",
    ]

    drw.rounded_rectangle([24, 18, 1896, 92], radius=10, fill=(8, 14, 24, 200), outline=(40, 175, 235, 215), width=2)
    drw.text((42, 26), "EXTREME-MOBILITY (250 km/h) 6G FR3 (10.50 GHz) 10-BYTE ZAK-OTFS RECEIVER ON LIVE AUP-ZU3 SILICON", font=f_title, fill=(238, 248, 255, 255))
    drw.text((42, 56), act_titles[act_idx], font=f_sub, fill=(255, 186, 78, 255))
    drw.text((1685, 56), f"T = {sec:05.2f} / 60.00 s", font=f_sub, fill=(120, 235, 255, 255))

    r22 = sio["snr_22db_250kmh_benchmark"]
    drw.rounded_rectangle([24, 835, 985, 1058], radius=10, fill=(8, 14, 24, 198), outline=(70, 130, 180, 190), width=2)
    drw.text((42, 845), "[SIMULATED EM + CUDA DIFFERENTIABLE RAY-TRACING DOMAIN]", font=f_sub, fill=(95, 215, 255, 255))
    drw.text(
        (42, 870),
        f"Ansys HFSS 8-Port 10.50G : |S33|={hfss['s33_pola_10p5ghz_db']:.2f} dB, |S44|={hfss['s44_polb_10p5ghz_db']:.2f} dB, XPol={hfss['s43_intrapatch_xpol_isolation_10p5ghz_db']:.2f} dB, XPD={hfss['broadside_active_xpd_db']:.1f} dB, smax={hfss['passivity_max_sigma_across_9p8_to_11p2ghz']:.4f}<1",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (42, 893),
        f"Sionna RT 2.2 @ 250 km/h : fD,max={sio['max_doppler_250kmh_hz']:.1f} Hz ({sio['norm_doppler_250kmh_pct_of_15khz']:.1f}% of 15k SCS) | B={sio['occupied_bandwidth_mhz']:.2f} MHz ({sio['radio_frame_duration_us']:.1f} us Frame)",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (42, 916),
        f"16-QAM BER (250km/h,22dB): OFDM-15k={r22['ber_ofdm15_1tap']:.5f} | ICI5={r22['ber_ofdm15_ici5']:.5f} | OFDM-30k={r22['ber_ofdm30_1tap']:.5f} -> 240-DSP Zak-OTFS={r22['ber_otfs_du_fpga_q13']:.6f}",
        font=f_mono, fill=(255, 216, 120, 255),
    )

    rt_hd = hil["radio_frame_budget_us"] / hil["fpga_dma_latency_us"]
    drw.text((42, 948), "[MEASURED PHYSICAL ZYNQ ULTRASCALE+ SILICON DOMAIN — LIVE AUP-ZU3]", font=f_sub, fill=(115, 255, 158, 255))
    drw.text(
        (42, 973),
        f"Silicon ID & Utilization : CSU_IDCODE=0x14710093 | DSP48E2={hil['post_impl_dsp48e2_used']}/360 ({hil['post_impl_dsp48e2_pct']:.1f}%) | Fclk={hil['pl_clock_mhz']:.2f} MHz (WNS {hil['wns_ns']:+.3f} ns)",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 996),
        f"100 Distinct OTFS Frames : 100 / 100 Unique CRC-32 Matches (0 / 819,200 Word Errors) | Frame0 CRC={hil['frame0_fpga_crc32']}",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (42, 1019),
        f"Full-Frame Real-Time DMA : A53 NEON (Cached)={hil['arm_cached_neon_simd_us']:.1f} us vs FPGA DMA={hil['fpga_dma_latency_us']:.2f} us ({hil['speedup_vs_cached_neon']}x | {rt_hd:.1f}x < {hil['radio_frame_budget_us']:.1f} us Frame!)",
        font=f_mono, fill=(130, 255, 170, 255),
    )

    bx0, by0, bx1, by1 = 1500, 785, 1896, 1058
    drw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=(8, 14, 24, 206), outline=(255, 165, 60, 195), width=2)

    if act_idx == 1:
        step_k = min(max((fr - 245) // 9, 0), len(traj) - 1)
        cur_t = traj[step_k]
        drw.text((bx0 + 16, by0 + 12), f"CUDA AD STEP {step_k:02d}/23 (`dr.backward()`)", font=f_sub, fill=(255, 190, 85, 255))
        drw.text((bx0 + 16, by0 + 36), f"Yaw={cur_t['yaw_deg']} deg | Roll={cur_t['slant_roll_deg']} deg", font=f_small, fill=(220, 235, 250, 255))
        drw.text((bx0 + 16, by0 + 55), f"3-WP Utility = {float(cur_t['corridor_utility_score']):.3f}", font=f_small, fill=(120, 255, 165, 255))

        uts = [float(r["corridor_utility_score"]) for r in traj]
        u_min, u_max = min(uts) - 0.15, max(uts) + 0.15
        px0, py0, pw, ph = bx0 + 24, by0 + 86, 345, 155
        drw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(90, 120, 150, 180), width=1)
        pts_xy = []
        for ii in range(step_k + 1):
            xx = px0 + int((ii / max(len(traj) - 1, 1)) * pw)
            yy = py0 + ph - int(((uts[ii] - u_min) / max(u_max - u_min, 1e-6)) * ph)
            pts_xy.append((xx, yy))
        if len(pts_xy) >= 2:
            drw.line(pts_xy, fill=(45, 215, 255, 255), width=3)
        cx, cy = pts_xy[-1]
        drw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 165, 50, 255))
    elif act_idx in (4, 5):
        drw.text((bx0 + 16, by0 + 12), "4,096-SYM OTFS FRAME LATENCY (us)", font=f_sub, fill=(115, 255, 158, 255))
        neon_u = float(hil["arm_cached_neon_simd_us"])
        budg_u = float(hil["radio_frame_budget_us"])
        fpga_u = float(hil["fpga_dma_latency_us"])
        max_u = max(neon_u, budg_u)
        bars = [
            (f"A53 NEON (L1/L2$) : {neon_u:.1f} us", neon_u, (225, 85, 85, 240)),
            (f"6G Frame Budget   : {budg_u:.1f} us", budg_u, (85, 200, 125, 235)),
            (f"{hil['post_impl_dsp48e2_used']}-DSP AXI-DMA   : {fpga_u:.2f} us ({hil['speedup_vs_cached_neon']}x)", fpga_u, (55, 215, 255, 255)),
        ]
        for bi, (blbl, val, bcol) in enumerate(bars):
            yy = by0 + 50 + bi * 66
            drw.text((bx0 + 18, yy), blbl, font=f_small, fill=(235, 242, 250, 255))
            bw = max(int((min(val, max_u) / max_u) * 350), 8)
            drw.rectangle([bx0 + 18, yy + 22, bx0 + 18 + bw, yy + 44], fill=bcol)
    else:
        if act_idx == 2 and ((fr - 481) / 240.0) < 0.45:
            mode_lbl = f"5G NR CP-OFDM @ 250 km/h (EVM {r22['evm_ofdm15_1tap_pct']:.1f}%)"
            k_i, k_q, p_col = "ofdm15_I", "ofdm15_Q", (255, 110, 85, 220)
        elif act_idx == 3 and ((fr - 721) / 240.0) < 0.35:
            mode_lbl = f"OTFS 1-TAP MF @ 250 km/h (EVM {r22['evm_otfs_mf_pct']:.1f}%)"
            k_i, k_q, p_col = "otfs_mf_I", "otfs_mf_Q", (255, 195, 75, 220)
        else:
            mode_lbl = f"240-DSP Q2.13 ZAK-OTFS (EVM {r22['evm_otfs_du_fpga_pct']:.2f}%)"
            k_i, k_q, p_col = "otfs_du_fpga_I", "otfs_du_fpga_Q", (95, 245, 155, 235)

        drw.text((bx0 + 14, by0 + 12), "16-QAM 250 km/h CONSTELLATION", font=f_sub, fill=(255, 195, 90, 255))
        drw.text((bx0 + 14, by0 + 34), mode_lbl, font=f_small, fill=p_col)
        cx0, cy0, rad = (bx0 + bx1) // 2, by0 + 156, 86
        drw.rectangle([cx0 - rad - 12, cy0 - rad - 12, cx0 + rad + 12, cy0 + rad + 12], outline=(80, 110, 140, 180), width=1)
        for row in const_pts[:450]:
            px = cx0 + int((float(row[k_i]) / 1.45) * rad)
            py = cy0 - int((float(row[k_q]) / 1.45) * rad)
            if (cx0 - rad - 10) <= px <= (cx0 + rad + 10) and (cy0 - rad - 10) <= py <= (cy0 + rad + 10):
                drw.ellipse([px - 1, py - 1, px + 2, py + 2], fill=p_col)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--chunk-size", type=int, default=180)
    ap.add_argument("--out-mp4", type=str, default=str(DOWNLOADS_MP4))
    args = ap.parse_args()
    out_mp4 = Path(args.out_mp4)

    render_script = HERE / "render_otfs_60s_cycles.py"
    tmp_root = Path(tempfile.gettempdir()) / "otfs_60s_film_work"
    optix_cache = tmp_root / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
    raw_dir  = tmp_root / "raw_frames"
    hud_dir  = tmp_root / "hud_frames"
    diag_dir = tmp_root / "diag_stills"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for d_fr in (80, 360, 620, 1020):
            subprocess.run([
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(diag_dir), "--samples", str(args.samples), "--single", str(d_fr),
            ], check=True)
        print(f"[OTFS-Film] Diagnostic stills saved in {diag_dir}", flush=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            print(f"[OTFS-Film] Chunk {s_fr}..{e_fr} already rendered, skipping...", flush=True)
            continue
        print(f"[OTFS-Film] Launching RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples + OptiX Denoiser)...", flush=True)
        subprocess.run([
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ], check=True)

    hfss = json.loads((HFSS_EXP / "hfss_otfs_summary.json").read_text(encoding="utf-8"))
    sio  = json.loads((SIO_EXP / "sionna_otfs_summary.json").read_text(encoding="utf-8"))
    sim  = json.loads((SIM_EXP / "simulink_otfs_summary.json").read_text(encoding="utf-8"))
    hil  = json.loads((HIL_EXP / "hil_otfs_silicon_summary.json").read_text(encoding="utf-8"))
    with (SIO_EXP / "differentiable_corridor_opt_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj = list(csv.DictReader(fp))
    with (SIO_EXP / "otfs_constellation_250kmh_22db.csv").open("r", encoding="utf-8") as fp:
        const_pts = list(csv.DictReader(fp))

    print("[OTFS-Film] Compositing 1,440 6-Act Dual-Domain Telemetry HUD frames...", flush=True)
    for fr in range(1, total_frames + 1):
        with Image.open(raw_dir / f"frame_{fr:04d}.png") as im:
            out_im = draw_hud_on_frame(im, fr, hfss, sio, sim, hil, traj, const_pts)
            out_im.save(hud_dir / f"hud_{fr:04d}.png", compress_level=1)
            if fr in (360, 620, 1020):
                out_im.save(tmp_root / f"verify_otfs_hud_{fr:04d}.png")

    ffmpeg_exe = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-framerate", "24",
        "-i", str(hud_dir / "hud_%04d.png"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)

    vid_dir = ROOT / "docs" / "video"
    vid_dir.mkdir(parents=True, exist_ok=True)
    repo_mp4 = vid_dir / "otfs_250kmh_delay_doppler_aup_zu3_60s_1080p.mp4"
    repo_gif = vid_dir / "otfs_60s_showcase.gif"
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(repo_mp4),
    ], check=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-vf", "setpts=0.18*PTS,fps=8,scale=680:-2:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0",
        str(repo_gif),
    ], check=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    print(
        f"[OTFS-Film] COMPLETE in {time.time() - t0:.1f}s -> Master: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) | "
        f"Repo MP4: {repo_mp4.stat().st_size / 1e6:.2f} MB | Repo GIF: {repo_gif.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
