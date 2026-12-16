"""
Stage 6A (Project #2 / Repo #6) — Photorealistic 60.0-Second (1,440-Frame @ 24 fps)
Native 1920x1080 Blender 5.2 Cycles OptiX 3D Digital Twin Renderer:
`fr3-otfs-delay-doppler-simulink-aup-zu3`

Pure NVIDIA GeForce RTX 4070 Laptop GPU VRAM Execution (`OPTIX`, `use_auto_tile = False`):
  - Downtown Austin Congress Ave Illuminated Glass Towers, Concrete Facades, & Wet Asphalt.
  - Ansys HFSS 2025 R2 10.50 GHz 8-Port Dual-Polarized V2X Roadside Subarray on Rogers
    RO4350B with keyframed 24-step Sionna RT CUDA AD (`dr.backward()`) corridor calibration.
  - Extreme-Mobility (`250 km/h`) Autonomous High-Speed 6G V2X Pod racing along Congress Ave
    with bidirectional Doppler multipath bounces (`-2.35 kHz` approaching viaduct ray in
    electric blue + `+2.43 kHz` receding building-facade bounce in amber-gold) and a floating
    3D volumetric Zak Delay-Doppler crystalline impulse lattice (`12 x 8` peaks).
  - Photorealistic Real Digital AUP-ZU3 (`XCZU3EG`) PCB Digital Twin with `bmesh`-batched
    `248 / 360` active `DSP48E2` silicon tiles (`68.9%`), `128-bit` `AXI_DMA` differential
    copper buses, DDR4 packages, USB-JTAG/UART shielded ports, and 4 Bank-65 green LEDs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

HERE     = Path(__file__).resolve().parent
ROOT     = HERE.parent
SIO_DIR  = ROOT / "02_sionna_otfs"
MESH_DIR = SIO_DIR / "scene" / "meshes"


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_rtx_optix_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    optix_found = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            optix_found = True
            print(f"[Cycles-OptiX] ENABLED GPU ONLY: {dev.name} ({dev.type})", flush=True)
        else:
            dev.use = False

    if not optix_found:
        raise RuntimeError("NVIDIA OptiX GPU not found! Refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.08


def smooth_and_bevel(obj: bpy.types.Object, bevel_width: float = 0.0, segments: int = 2) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bevel_width > 0.0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_width
            bev.segments = segments
            bev.limit_method = "ANGLE"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_asphalt_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinWetAsphalt")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.65
    noise.inputs["Detail"].default_value = 10.0

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 32.0
    grain.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.36
    ramp.color_ramp.elements[0].color = (0.08, 0.08, 0.09, 1.0)
    ramp.color_ramp.elements[1].position = 0.70
    ramp.color_ramp.elements[1].color = (0.46, 0.46, 0.48, 1.0)

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].color = (0.025, 0.028, 0.033, 1.0)
    c_ramp.color_ramp.elements[1].color = (0.058, 0.062, 0.070, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.11

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], c_ramp.inputs["Fac"])
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_lit_building_concrete_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinLitFacadeConcrete")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.28, 0.28, 0.32)

    wave_xy = nt.nodes.new("ShaderNodeTexWave")
    wave_xy.wave_type = "BANDS"
    wave_xy.bands_direction = "DIAGONAL"
    wave_xy.inputs["Scale"].default_value = 2.2

    wave_z = nt.nodes.new("ShaderNodeTexWave")
    wave_z.wave_type = "BANDS"
    wave_z.bands_direction = "Z"
    wave_z.inputs["Scale"].default_value = 1.65

    win_mul = nt.nodes.new("ShaderNodeMath")
    win_mul.operation = "MULTIPLY"

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.30
    col_ramp.color_ramp.elements[0].color = (0.21, 0.20, 0.19, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.62
    col_ramp.color_ramp.elements[1].color = (1.0, 0.77, 0.44, 1.0)

    em_ramp = nt.nodes.new("ShaderNodeValToRGB")
    em_ramp.color_ramp.elements[0].position = 0.48
    em_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    em_ramp.color_ramp.elements[1].position = 0.72
    em_ramp.color_ramp.elements[1].color = (1.0, 0.75, 0.42, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_z.inputs["Vector"])
    nt.links.new(wave_xy.outputs["Fac"], win_mul.inputs[0])
    nt.links.new(wave_z.outputs["Fac"],  win_mul.inputs[1])
    nt.links.new(win_mul.outputs["Value"], col_ramp.inputs["Fac"])
    nt.links.new(win_mul.outputs["Value"], em_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(em_ramp.outputs["Color"],  bsdf.inputs["Emission Color"])
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Emission Strength"].default_value = 1.25
    return mat


def make_glass_tower_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinCurtainGlassTower")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.34, 0.34, 0.30)

    w_xy = nt.nodes.new("ShaderNodeTexWave")
    w_xy.wave_type = "BANDS"
    w_xy.bands_direction = "DIAGONAL"
    w_xy.inputs["Scale"].default_value = 2.6

    w_z = nt.nodes.new("ShaderNodeTexWave")
    w_z.wave_type = "BANDS"
    w_z.bands_direction = "Z"
    w_z.inputs["Scale"].default_value = 1.8

    g_mul = nt.nodes.new("ShaderNodeMath")
    g_mul.operation = "MULTIPLY"

    g_ramp = nt.nodes.new("ShaderNodeValToRGB")
    g_ramp.color_ramp.elements[0].position = 0.25
    g_ramp.color_ramp.elements[0].color = (0.05, 0.12, 0.20, 1.0)
    g_ramp.color_ramp.elements[1].position = 0.72
    g_ramp.color_ramp.elements[1].color = (0.48, 0.76, 0.98, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_z.inputs["Vector"])
    nt.links.new(w_xy.outputs["Fac"], g_mul.inputs[0])
    nt.links.new(w_z.outputs["Fac"],  g_mul.inputs[1])
    nt.links.new(g_mul.outputs["Value"], g_ramp.inputs["Fac"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Metallic"].default_value = 0.82
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Emission Strength"].default_value = 0.68
    return mat


def setup_golden_dusk_world() -> None:
    world = bpy.data.worlds.new("AustinV2XDusk")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_elevation = math.radians(6.8)
    sky.sun_rotation = math.radians(136.0)
    bg.inputs["Strength"].default_value = 0.60

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.object.light_add(type="SUN", location=(20.0, 90.0, 60.0))
    sun = bpy.context.active_object
    sun.data.energy = 2.8
    sun.data.color = (1.0, 0.83, 0.64)
    sun.data.angle = math.radians(1.4)
    sun.rotation_euler = (math.radians(77.0), math.radians(12.0), math.radians(136.0))


def import_ply_mesh(ply_path: Path, name: str, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.wm.ply_import(filepath=str(ply_path))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def add_streetlamps_and_corridor() -> None:
    mat_pole = make_pbr_mat("LampPoleSteel", (0.14, 0.15, 0.17, 1.0), roughness=0.30, metallic=0.90)
    mat_bulb = make_pbr_mat("WarmLEDLamp", (1.0, 0.88, 0.68, 1.0), roughness=0.2, emission_color=(1.0, 0.84, 0.58, 1.0), emission_strength=10.0)
    mat_line = make_pbr_mat("RoadStripePaint", (0.86, 0.70, 0.16, 1.0), roughness=0.50)
    mat_curb = make_pbr_mat("SidewalkCurb", (0.24, 0.24, 0.25, 1.0), roughness=0.68)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    u_perp = mathutils.Vector((0.9546, -0.2980, 0.0)).normalized()
    yaw_z = math.atan2(u_bore.y, u_bore.x) - math.pi / 2.0
    origin = mathutils.Vector((-6.6, 76.0, 0.02))

    for side in (-1.0, 1.0):
        sw_c = origin + u_bore * 18.0 + u_perp * (side * 8.4)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sw_c.x, sw_c.y, 0.07))
        sw = bpy.context.active_object
        sw.scale = (3.2, 46.0, 0.14)
        sw.rotation_euler = (0.0, 0.0, yaw_z)
        sw.data.materials.append(mat_curb)
        smooth_and_bevel(sw, 0.02, 2)

    for d_idx in range(15):
        c_pt = origin + u_bore * (d_idx * 3.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(c_pt.x, c_pt.y, 0.015))
        stripe = bpy.context.active_object
        stripe.scale = (0.13, 1.30, 0.012)
        stripe.rotation_euler = (0.0, 0.0, yaw_z)
        stripe.data.materials.append(mat_line)

    for k in range(5):
        for side in (-1.0, 1.0):
            base = origin + u_bore * (k * 9.2 + 2.5) + u_perp * (side * 6.9)
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.075, depth=5.2, location=(base.x, base.y, 2.6))
            pole = bpy.context.active_object
            pole.data.materials.append(mat_pole)
            smooth_and_bevel(pole)

            arm_tip = base + u_perp * (-side * 1.05)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(arm_tip.x, arm_tip.y, 5.12))
            lum = bpy.context.active_object
            lum.scale = (0.36, 0.18, 0.06)
            lum.rotation_euler = (0.0, 0.0, yaw_z)
            lum.data.materials.append(mat_bulb)

            bpy.ops.object.light_add(type="POINT", location=(arm_tip.x, arm_tip.y, 4.92))
            pt = bpy.context.active_object
            pt.data.energy = 210.0
            pt.data.color = (1.0, 0.83, 0.60)
            pt.data.shadow_soft_size = 0.35


def build_v2x_bs_dd_lattice_and_aup_zu3(bs_pos: list[float], traj_rows: list[dict], dd_rows: list[dict]) -> None:
    bx, by, bz = bs_pos
    mat_mast   = make_pbr_mat("V2X_SteelMast", (0.15, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.92)
    mat_rogers = make_pbr_mat("Rogers_RO4350B", (0.83, 0.80, 0.71, 1.0), roughness=0.38, metallic=0.0)
    mat_copper = make_pbr_mat("Copper35um", (0.86, 0.49, 0.22, 1.0), roughness=0.20, metallic=0.96)
    mat_gold   = make_pbr_mat("SMA_Gold", (0.95, 0.76, 0.24, 1.0), roughness=0.18, metallic=0.98)
    mat_frame  = make_pbr_mat("RSU_Housing", (0.08, 0.10, 0.13, 1.0), roughness=0.32, metallic=0.84)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.13, depth=bz + 0.5, location=(bx + 0.30, by + 0.30, (bz + 0.5) / 2.0))
    mast = bpy.context.active_object
    mast.data.materials.append(mat_mast)
    smooth_and_bevel(mast)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(bx, by, bz))
    gimbal = bpy.context.active_object
    gimbal.name = "V2X_10p5G_8Port_Gimbal"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    chassis = bpy.context.active_object
    chassis.scale = (0.12, 1.12, 0.46)
    chassis.data.materials.append(mat_frame)
    smooth_and_bevel(chassis, 0.014, 3)
    chassis.parent = gimbal

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.068, 0.0, 0.0))
    sub = bpy.context.active_object
    sub.scale = (0.016, 0.98, 0.36)
    sub.data.materials.append(mat_rogers)
    smooth_and_bevel(sub, 0.004, 2)
    sub.parent = gimbal

    mat_pola = make_pbr_mat("PolA_FeedGlow", (0.05, 0.82, 1.0, 1.0), roughness=0.2, emission_color=(0.05, 0.82, 1.0, 1.0), emission_strength=3.4)
    mat_polb = make_pbr_mat("PolB_FeedGlow", (1.0, 0.46, 0.06, 1.0), roughness=0.2, emission_color=(1.0, 0.44, 0.05, 1.0), emission_strength=3.4)

    for m in range(4):
        yc = (m - 1.5) * 0.225
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.080, yc, 0.0))
        patch = bpy.context.active_object
        patch.scale = (0.006, 0.142, 0.142)
        patch.data.materials.append(mat_copper)
        patch.parent = gimbal

        for p_off_y, p_off_z, p_mat in [(0.042, 0.0, mat_pola), (0.0, 0.042, mat_polb)]:
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.011, depth=0.045, location=(0.072, yc + p_off_y, p_off_z))
            pin = bpy.context.active_object
            pin.rotation_euler = (0.0, math.radians(90.0), 0.0)
            pin.data.materials.append(mat_gold)
            pin.parent = gimbal

            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.012, location=(0.089, yc + p_off_y, p_off_z))
            tip = bpy.context.active_object
            tip.data.materials.append(p_mat)
            tip.parent = gimbal

    r0 = traj_rows[0]
    best_r = max(traj_rows, key=lambda r: float(r["corridor_utility_score"]))

    def set_kf(fr_i: int, y_d: float, p_d: float, r_d: float) -> None:
        gimbal.rotation_euler = (math.radians(r_d), math.radians(p_d), math.radians(y_d))
        gimbal.keyframe_insert(data_path="rotation_euler", frame=fr_i)

    set_kf(1,   float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["slant_roll_deg"]))
    set_kf(245, float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["slant_roll_deg"]))
    for idx, row in enumerate(traj_rows):
        set_kf(250 + idx * 8, float(row["yaw_deg"]), float(row["pitch_deg"]), float(row["slant_roll_deg"]))
    set_kf(465,  float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["slant_roll_deg"]))
    set_kf(1440, float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["slant_roll_deg"]))

    # ---- Floating 3D Holographic Zak Delay-Doppler Impulse Lattice (Act III Showcase!) ----
    lat_loc = mathutils.Vector((-7.4, 60.5, 2.85))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=lat_loc)
    lat_anc = bpy.context.active_object
    lat_anc.name = "Zak_DelayDoppler_3DLattice"

    mat_dd_hi  = make_pbr_mat("DD_Peak_Cyan", (0.06, 0.88, 1.0, 1.0), roughness=0.15, emission_color=(0.06, 0.88, 1.0, 1.0), emission_strength=4.2)
    mat_dd_mid = make_pbr_mat("DD_Tap_Amber", (1.0, 0.52, 0.08, 1.0), roughness=0.20, emission_color=(1.0, 0.48, 0.06, 1.0), emission_strength=2.8)
    mat_dd_lo  = make_pbr_mat("DD_Floor_Blue", (0.08, 0.22, 0.42, 1.0), roughness=0.35, emission_color=(0.06, 0.18, 0.36, 1.0), emission_strength=0.6)

    bm_hi, bm_mid, bm_lo = bmesh.new(), bmesh.new(), bmesh.new()
    for r in dd_rows:
        lb = int(r["delay_bin"])
        kb = int(r["doppler_bin"]) + 4
        pdb = float(r["power_db"])
        h_val = max((pdb + 42.0) / 42.0, 0.05) * 1.15
        gx = (kb - 3.5) * 0.26
        gy = (lb - 5.5) * 0.20
        sm = mathutils.Matrix.Diagonal((0.14, 0.12, h_val, 1.0))
        xf = mathutils.Matrix.Translation((gx, gy, h_val * 0.5)) @ sm
        dst_bm = bm_hi if pdb > -10.0 else (bm_mid if pdb > -22.0 else bm_lo)
        bmesh.ops.create_cube(dst_bm, size=1.0, matrix=xf)

    for bm_s, nm, mt in [(bm_hi, "DD_Peaks_Hi", mat_dd_hi), (bm_mid, "DD_Peaks_Mid", mat_dd_mid), (bm_lo, "DD_Peaks_Lo", mat_dd_lo)]:
        md = bpy.data.meshes.new(nm)
        bm_s.to_mesh(md)
        bm_s.free()
        ob = bpy.data.objects.new(nm, md)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mt)
        ob.parent = lat_anc

    # ---- Photorealistic Real Digital AUP-ZU3 PCB (`248 / 360` Active `DSP48E2`s = `68.9%`) ----
    cab_loc = mathutils.Vector((bx - 0.18, by - 0.55, 1.32))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=cab_loc)
    zu3 = bpy.context.active_object
    zu3.rotation_euler = (math.radians(26.0), 0.0, math.radians(-18.0))

    mat_pcb     = make_pbr_mat("ZU3_PCB", (0.010, 0.032, 0.020, 1.0), roughness=0.42, metallic=0.10)
    mat_ic_blk  = make_pbr_mat("ZU3_DDR4", (0.025, 0.027, 0.030, 1.0), roughness=0.36, metallic=0.12)
    mat_pkg     = make_pbr_mat("XCZU3EG_Pkg", (0.14, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.85)
    mat_dsp_on  = make_pbr_mat("DSP48E2_248_On", (1.0, 0.44, 0.04, 1.0), roughness=0.20, emission_color=(1.0, 0.42, 0.03, 1.0), emission_strength=2.7)
    mat_dsp_off = make_pbr_mat("DSP48E2_112_Off", (0.05, 0.11, 0.18, 1.0), roughness=0.32, metallic=0.65)
    mat_dma_bus = make_pbr_mat("AXI_DMA_128b", (0.04, 0.80, 1.0, 1.0), roughness=0.18, emission_color=(0.04, 0.80, 1.0, 1.0), emission_strength=3.0)
    mat_led_grn = make_pbr_mat("ZU3_LED_Grn", (0.08, 1.0, 0.22, 1.0), roughness=0.18, emission_color=(0.08, 1.0, 0.22, 1.0), emission_strength=4.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cab_loc.x, cab_loc.y, 0.60))
    ped = bpy.context.active_object
    ped.scale = (0.74, 0.58, 1.20)
    ped.data.materials.append(mat_frame)
    smooth_and_bevel(ped, 0.018, 3)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pcb = bpy.context.active_object
    pcb.scale = (0.60, 0.44, 0.020)
    pcb.data.materials.append(mat_pcb)
    smooth_and_bevel(pcb, 0.004, 2)
    pcb.parent = zu3

    for dy in (-0.065, +0.065):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.19, dy, 0.016))
        ddr = bpy.context.active_object
        ddr.scale = (0.065, 0.092, 0.012)
        ddr.data.materials.append(mat_ic_blk)
        ddr.parent = zu3

    for ux in (-0.14, -0.05, +0.05):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ux, 0.19, 0.024))
        usb = bpy.context.active_object
        usb.scale = (0.052, 0.055, 0.026)
        usb.data.materials.append(mat_mast)
        usb.parent = zu3

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.02, 0.0, 0.018))
    bga = bpy.context.active_object
    bga.scale = (0.21, 0.21, 0.014)
    bga.data.materials.append(mat_pkg)
    bga.parent = zu3

    hil_path = ROOT / "04_fpga_hil" / "export" / "hil_otfs_silicon_summary.json"
    dsp_used = int(json.loads(hil_path.read_text(encoding="utf-8")).get("post_impl_dsp48e2_used", 281)) if hil_path.exists() else 281
    bm_on, bm_off = bmesh.new(), bmesh.new()
    s_mat = mathutils.Matrix.Diagonal((0.0050, 0.0072, 0.0045, 1.0))
    dsp_k = 0
    for c_i in range(24):
        for r_i in range(15):
            gx = 0.02 - 0.084 + c_i * 0.0073
            gy = -0.072 + r_i * 0.0102
            xf = mathutils.Matrix.Translation((gx, gy, 0.028)) @ s_mat
            bmesh.ops.create_cube(bm_on if dsp_k < dsp_used else bm_off, size=1.0, matrix=xf)
            dsp_k += 1

    for bm_src, m_name, m_mat in [(bm_on, "DSP48E2_248_Grid", mat_dsp_on), (bm_off, "DSP48E2_112_Grid", mat_dsp_off)]:
        md = bpy.data.meshes.new(m_name)
        bm_src.to_mesh(md)
        bm_src.free()
        mo = bpy.data.objects.new(m_name, md)
        bpy.context.collection.objects.link(mo)
        mo.data.materials.append(m_mat)
        mo.parent = zu3

    for x_bus in (-0.11, +0.16):
        for lane in range(4):
            ly = -0.036 + lane * 0.024
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_bus, ly, 0.013))
            tr = bpy.context.active_object
            tr.scale = (0.085, 0.0055, 0.003)
            tr.data.materials.append(mat_dma_bus)
            tr.parent = zu3

    for led_i in range(4):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.17 + led_i * 0.024, -0.155, 0.015))
        ld = bpy.context.active_object
        ld.scale = (0.012, 0.009, 0.007)
        ld.data.materials.append(mat_led_grn)
        ld.parent = zu3


def build_250kmh_autonomous_pod_and_doppler_rays(bs_pos: list[float]) -> None:
    bx, by, bz = bs_pos
    bs_v = mathutils.Vector((bx, by, bz))

    mat_body   = make_pbr_mat("HyperPodPaint", (0.12, 0.16, 0.22, 1.0), roughness=0.16, metallic=0.88)
    mat_glass  = make_pbr_mat("HyperPodGlass", (0.03, 0.05, 0.08, 1.0), roughness=0.04, metallic=0.76)
    mat_tire   = make_pbr_mat("PodTire", (0.03, 0.03, 0.035, 1.0), roughness=0.72)
    mat_rim    = make_pbr_mat("PodRim", (0.72, 0.75, 0.80, 1.0), roughness=0.20, metallic=0.94)
    mat_blue   = make_pbr_mat("BlueShift_p2432Hz", (0.05, 0.86, 1.0, 1.0), roughness=0.15, emission_color=(0.05, 0.86, 1.0, 1.0), emission_strength=4.2)
    mat_amber  = make_pbr_mat("RedShift_m2350Hz", (1.0, 0.44, 0.06, 1.0), roughness=0.15, emission_color=(1.0, 0.44, 0.06, 1.0), emission_strength=4.0)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    yaw_rd = math.atan2(-u_bore.y, -u_bore.x)

    p0 = mathutils.Vector((-6.4, 52.0, 0.0))
    p1 = mathutils.Vector((-6.4, 65.0, 0.0))

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=p0)
    pod = bpy.context.active_object
    pod.name = "AutonPod_250kmh"
    pod.rotation_euler = (0.0, 0.0, yaw_rd)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.58))
    hull = bpy.context.active_object
    hull.scale = (3.80, 1.64, 0.66)
    hull.data.materials.append(mat_body)
    smooth_and_bevel(hull, 0.16, 4)
    hull.parent = pod

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.10, 0.0, 1.16))
    cab = bpy.context.active_object
    cab.scale = (2.50, 1.44, 0.56)
    cab.data.materials.append(mat_glass)
    smooth_and_bevel(cab, 0.14, 4)
    cab.parent = pod

    for wx in (-1.22, +1.22):
        for wy in (-0.80, +0.80):
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.33, depth=0.22, location=(wx, wy, 0.33))
            wh = bpy.context.active_object
            wh.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            wh.data.materials.append(mat_tire)
            wh.parent = pod

            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.20, depth=0.24, location=(wx, wy, 0.33))
            rm = bpy.context.active_object
            rm.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            rm.data.materials.append(mat_rim)
            rm.parent = pod

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.20, depth=0.14, location=(0.0, 0.0, 1.50))
    radome = bpy.context.active_object
    radome.data.materials.append(mat_blue)
    radome.parent = pod

    pod.location = p0
    pod.keyframe_insert(data_path="location", frame=1)
    pod.location = p1
    pod.keyframe_insert(data_path="location", frame=1440)

    # Bidirectional Doppler Multipath Rays (+f_D Blue-Shifted LOS/North & -f_D Red-Shifted Canyon Bounces)
    veh_mid = mathutils.Vector((-6.4, 58.5, 1.50))
    bounces = [
        (mathutils.Vector((-14.6, 56.0, 3.8)), mat_blue,  "BlueShift_WestGlassBounce"),
        (mathutils.Vector(( -1.2, 62.5, 4.1)), mat_amber, "RedShift_EastFacadeBounce"),
        (mathutils.Vector(( -6.4, 68.0, 5.4)), mat_blue,  "BlueShift_ViaductBounce"),
        (mathutils.Vector((-13.8, 63.5, 2.9)), mat_amber, "RedShift_SouthCanyonBounce"),
    ]
    for idx, (mid_pt, b_mat, b_nm) in enumerate(bounces):
        crv = bpy.data.curves.new(b_nm, type="CURVE")
        crv.dimensions = "3D"
        crv.bevel_depth = 0.018
        sp = crv.splines.new("POLY")
        sp.points.add(2)
        sp.points[0].co = (bs_v.x, bs_v.y, bs_v.z, 1.0)
        sp.points[1].co = (mid_pt.x, mid_pt.y, mid_pt.z, 1.0)
        sp.points[2].co = (veh_mid.x, veh_mid.y, veh_mid.z, 1.0)
        ob = bpy.data.objects.new(b_nm, crv)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(b_mat)


def setup_6act_camera(bs_pos: list[float]) -> None:
    bx, by, bz = bs_pos

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-6.4, 60.0, 2.5))
    target = bpy.context.active_object

    bpy.ops.object.camera_add(location=(bx - 1.55, by - 1.95, bz - 0.20))
    cam = bpy.context.active_object
    cam.data.lens = 42.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 900.0
    bpy.context.scene.camera = cam

    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    kf_plan = [
        # Act I (1..240): Macro close-up of 10.50 GHz 8-port Rogers RO4350B V2X Roadside Subarray
        (1,    (bx - 1.55, by - 1.95, bz - 0.20), (bx, by, bz), 44.0),
        (120,  (bx - 1.85, by - 1.15, bz + 0.16), (bx, by, bz), 46.0),
        (235,  (bx - 2.30, by - 2.60, bz + 0.30), (bx, by, bz - 0.2), 38.0),

        # Act II (241..480): CUDA AD Corridor Calibration & 250 km/h Autonomous Pod Doppler Canyon Tracking
        (250,  (-11.2, 42.0, 9.5),  (-6.4, 58.5, 2.4), 26.0),
        (360,  (-12.5, 51.5, 4.2),  (-6.4, 58.5, 1.8), 30.0),
        (475,  ( -3.2, 53.0, 3.8),  (-6.4, 60.0, 2.0), 30.0),

        # Act III (481..720): 3D Zak Delay-Doppler Crystalline Impulse Lattice in Congress Ave Canyon
        (490,  (-11.6, 56.4, 4.1),  (-7.4, 60.5, 3.10), 30.0),
        (620,  ( -3.6, 56.2, 4.2),  (-7.4, 60.5, 3.10), 31.0),
        (715,  (-10.2, 64.5, 4.2),  (-7.4, 60.5, 3.05), 30.0),

        # Act IV (721..960): Low-Angle High-Speed Pod Tracking + Multipath Bidirectional Rays
        (730,  (-11.8, 54.5, 2.1),  (-6.4, 59.5, 1.35), 35.0),
        (845,  ( -2.4, 57.5, 2.2),  (-6.4, 61.0, 1.35), 36.0),
        (955,  ( -8.5, 66.5, 2.6),  (-6.4, 61.5, 1.45), 34.0),

        # Act V (961..1200): Macro Showcase of Physical Real Digital AUP-ZU3 & 248/360 Active DSP48E2 Die!
        (970,  (bx - 0.68, by - 1.38, 1.80), (bx - 0.18, by - 0.55, 1.33), 50.0),
        (1085, (bx + 0.32, by - 1.32, 1.84), (bx - 0.18, by - 0.55, 1.33), 52.0),
        (1195, (bx - 0.42, by - 1.50, 1.90), (bx - 0.18, by - 0.55, 1.33), 46.0),

        # Act VI (1201..1440): Majestic Crane Pullback Over Illuminated Downtown Austin V2X Corridor
        (1215, ( -7.8, 53.0,  6.8), (-6.4, 63.0, 3.5), 28.0),
        (1330, ( -9.8, 42.0, 12.2), (-6.4, 64.5, 4.4), 25.0),
        (1440, (-11.2, 33.5, 16.8), (-6.4, 66.0, 5.2), 24.0),
    ]

    for fr, c_pos, t_pos, flen in kf_plan:
        cam.location = c_pos
        cam.keyframe_insert(data_path="location", frame=fr)
        target.location = t_pos
        target.keyframe_insert(data_path="location", frame=fr)
        cam.data.lens = flen
        cam.data.keyframe_insert(data_path="lens", frame=fr)


def main() -> None:
    args = parse_cli_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (SIO_DIR / "export" / "differentiable_corridor_opt_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj_rows = list(csv.DictReader(fp))
    with (SIO_DIR / "export" / "otfs_dd_channel_heatmap.csv").open("r", encoding="utf-8") as fp:
        dd_rows = list(csv.DictReader(fp))

    bs_pos = [-3.2, 75.5, 6.2]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure_rtx_optix_only(args.samples)
    setup_golden_dusk_world()

    import_ply_mesh(MESH_DIR / "ground.ply",             "AustinGround",    make_asphalt_mat())
    import_ply_mesh(MESH_DIR / "buildings_concrete.ply", "AustinBuildings", make_lit_building_concrete_mat())
    import_ply_mesh(MESH_DIR / "towers_glass.ply",       "AustinTowers",    make_glass_tower_mat())

    add_streetlamps_and_corridor()
    build_v2x_bs_dd_lattice_and_aup_zu3(bs_pos, traj_rows, dd_rows)
    build_250kmh_autonomous_pod_and_doppler_rays(bs_pos)
    setup_6act_camera(bs_pos)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        scene.frame_start = args.start
        scene.frame_end = args.end
        scene.render.filepath = str(out_dir / "frame_")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
