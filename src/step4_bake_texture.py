# --- START OF FILE step4_bake_texture.py ---

import hashlib
import json
import os
import re

import bpy
import numpy as np
from PIL import Image

from step0_mat_map import (
    classify_material_role,
    inspect_mmd_material_wiring,
)

_SUPPORTED_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tga",
    ".bmp",
    ".webp",
    ".dds",
    ".tif",
    ".tiff",
)
_SKIP_TEX_DIRS = {"vrm_temp_baked", "spa", "sph", "toon", "toons", "__pycache__"}
_EXTRA_TEX_NAMES = {
    "tex",
    "texture",
    "textures",
    "texture2d",
    "img",
    "images",
    "map",
    "maps",
}


def _clean_path_basename(path_or_name: str) -> str:
    norm = (path_or_name or "").replace("\\", "/")
    return os.path.basename(norm)


def normalize_texture_dirs(texture_dir_or_dirs):
    if isinstance(texture_dir_or_dirs, (list, tuple, set)):
        raw_list = [str(x).strip() for x in texture_dir_or_dirs if x and str(x).strip()]
    elif texture_dir_or_dirs:
        raw_list = [x.strip() for x in str(texture_dir_or_dirs).split(";") if x.strip()]
    else:
        raw_list = []

    blend_dir = bpy.path.abspath("//")
    candidates = []
    for raw in raw_list:
        p = (
            raw
            if os.path.isabs(raw)
            else os.path.abspath(os.path.join(blend_dir or ".", raw))
        )
        candidates.append(p)

    probe_roots = []
    if blend_dir and os.path.isdir(blend_dir):
        probe_roots.append(blend_dir)
    for p in list(candidates):
        parent = os.path.dirname(os.path.abspath(p))
        if parent and os.path.isdir(parent):
            probe_roots.append(parent)

    for root in probe_roots:
        try:
            for entry in sorted(os.listdir(root)):
                low = entry.lower()
                if low in _SKIP_TEX_DIRS:
                    continue
                full = os.path.join(root, entry)
                if os.path.isdir(full) and (
                    low in _EXTRA_TEX_NAMES or low.startswith(("tex", "texture"))
                ):
                    candidates.append(full)
        except OSError:
            pass

    if blend_dir and os.path.isdir(blend_dir):
        candidates.append(blend_dir)

    for img in bpy.data.images:
        fp = (img.filepath or "").replace("\\", "/")
        if not fp:
            continue
        abs_fp = bpy.path.abspath(fp)
        d = os.path.dirname(abs_fp)
        if d and os.path.isdir(d) and os.path.basename(d).lower() not in _SKIP_TEX_DIRS:
            candidates.append(d)

    unique_dirs = []
    seen = set()
    for d in candidates:
        abs_d = os.path.abspath(d)
        norm = os.path.normcase(abs_d)
        if norm not in seen and os.path.isdir(abs_d):
            seen.add(norm)
            unique_dirs.append(abs_d)
    return unique_dirs


def build_texture_index(texture_dirs):
    if isinstance(texture_dirs, str):
        texture_dirs = [texture_dirs]

    blend_dir_norm = os.path.normcase(os.path.abspath(bpy.path.abspath("//") or ""))
    by_filename = {}
    by_stem = {}

    for base_dir in texture_dirs:
        if not base_dir or not os.path.exists(base_dir):
            continue
        is_root_blend = os.path.normcase(os.path.abspath(base_dir)) == blend_dir_norm
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d.lower() not in _SKIP_TEX_DIRS]
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext not in _SUPPORTED_EXTS:
                    continue
                full_p = os.path.join(root, fname)
                by_filename.setdefault(fname.lower(), full_p)
                stem = os.path.splitext(fname)[0].lower()
                by_stem.setdefault(stem, full_p)
            if is_root_blend:
                break

    return by_filename, by_stem


def resolve_disk_path(img, texture_dirs, tex_index=None):
    if not img:
        return None
    if isinstance(texture_dirs, str):
        texture_dirs = [texture_dirs]

    blend_dir = bpy.path.abspath("//")
    raw_fp = (img.filepath or "").replace("\\", "/")
    if raw_fp:
        abs_p = bpy.path.abspath(raw_fp)
        if os.path.exists(abs_p) and os.path.isfile(abs_p):
            return abs_p
        if raw_fp.startswith("//") and blend_dir:
            cand_rel = os.path.abspath(os.path.join(blend_dir, raw_fp[2:]))
            if os.path.exists(cand_rel) and os.path.isfile(cand_rel):
                return cand_rel

    by_filename, by_stem = tex_index or build_texture_index(texture_dirs)
    candidates = []
    if raw_fp:
        candidates.append(_clean_path_basename(raw_fp))
    candidates.append(re.sub(r"\.\d{3}$", "", _clean_path_basename(img.name)))

    for cand in candidates:
        if not cand:
            continue
        for td in texture_dirs:
            direct = os.path.join(td, cand)
            if os.path.exists(direct) and os.path.isfile(direct):
                return direct
        hit = by_filename.get(cand.lower())
        if hit:
            return hit

    for cand in candidates:
        stem = os.path.splitext(cand)[0].lower()
        if stem and stem in by_stem:
            return by_stem[stem]

    return None


def image_to_pil_rgba(img_obj, disk_path):
    if disk_path and os.path.exists(disk_path):
        return Image.open(disk_path).convert("RGBA")
    if img_obj and img_obj.has_data and img_obj.size[0] > 0 and img_obj.size[1] > 0:
        w, h = img_obj.size[0], img_obj.size[1]
        px = np.array(img_obj.pixels[:], dtype=np.float32).reshape((h, w, 4))
        px = np.flipud(px)
        return Image.fromarray(
            np.clip(px * 255.0, 0, 255).astype(np.uint8), mode="RGBA"
        )
    return None


def find_emissive_counterpart(disk_path, texture_dirs, tex_index=None):
    if not disk_path or not texture_dirs:
        return None
    if isinstance(texture_dirs, str):
        texture_dirs = [texture_dirs]

    _, by_stem = tex_index or build_texture_index(texture_dirs)
    stem = os.path.splitext(os.path.basename(disk_path))[0]

    candidates_prefix = []
    for suffix in (
        "_D_noalpha2",
        "_D_noalpha",
        "_D1",
        "_D2",
        "_D",
        "_DH",
        "_Dif",
        "_Diffuse",
        "_Albedo",
        "_BaseColor",
    ):
        if stem.lower().endswith(suffix.lower()):
            base_prefix = stem[: -len(suffix)]
            candidates_prefix.extend(
                [
                    f"{base_prefix}_E",
                    f"{base_prefix}_Emissive",
                    f"{base_prefix}_EMI",
                    f"{base_prefix}_Glow",
                    f"{base_prefix}_Illum",
                ]
            )
            break

    if not candidates_prefix:
        candidates_prefix.extend(
            [
                f"{stem}_E",
                f"{stem}_Emissive",
                f"{stem}_EMI",
                f"{stem}_Glow",
                f"{stem}_发光",
                f"{stem}_發光",
            ]
        )

    for cand in candidates_prefix:
        hit = by_stem.get(cand.lower())
        if hit and os.path.exists(hit):
            return hit
    return None


def is_plus_overlay_material(mat_name: str, img_name: str = "") -> bool:
    m = re.sub(r"\.\d{3}$", "", (mat_name or "").strip().lower())
    i = re.sub(r"\.\d{3}$", "", (img_name or "").strip().lower())
    if "+" in m or "+" in i:
        return True
    if re.search(r"_(?:s\d*|sp\d*|dp|w|p|t)$", m) or re.search(
        r"_(?:s\d*|sp\d*|dp)$", os.path.splitext(i)[0]
    ):
        return True
    return False


def is_sclera_material(mat_name: str, img_name: str = "") -> bool:
    m = re.sub(r"\.\d{3}$", "", (mat_name or "").strip().lower())
    i = (img_name or "").lower()
    s = f"{m} {i}"
    if any(
        kw in s
        for kw in ("眼白", "目白", "白目", "yanbai", "sclera", "eyewhite", "eye_white")
    ):
        return True
    # 兼容鸣潮/MMD 常见的拼音简写 "bai" / "bai1" / "eyebai"（不误伤 Face 图集上的 "bai2"）
    if re.match(r"^(?:eye_?|mu_?|yan_?)?bai[01]?$", m):
        return True
    if re.match(r"^bai\d+$", m) and "eye" in i:
        return True
    return False


def get_alpha_policy(role: str, mat_name: str = "", img_name: str = "") -> str:
    if role == "fx_overlay":
        return "fx"
    if role in ("lash_brow", "cutout_cloth", "hair"):
        return "alpha"
    if is_plus_overlay_material(mat_name, img_name):
        return "plus"
    return "opaque"


def sample_material_uv_pixels(mat_name, arr_rgba):
    h, w, _ = arr_rgba.shape
    if h <= 0 or w <= 0:
        return 1.0, 1.0, 0.0, (1.0, 1.0, 1.0)

    us, vs = [], []
    for obj in bpy.data.objects:
        if (
            obj.type != "MESH"
            or not obj.data
            or not obj.data.polygons
            or not obj.data.uv_layers
        ):
            continue
        mesh = obj.data
        slot_indices = {
            idx for idx, m in enumerate(mesh.materials) if m and m.name == mat_name
        }
        if not slot_indices:
            continue
        uv_data = mesh.uv_layers.active.data
        for poly in mesh.polygons:
            if poly.material_index in slot_indices:
                cu = 0.0
                cv = 0.0
                cnt = 0
                for l_idx in poly.loop_indices:
                    u, v = uv_data[l_idx].uv
                    us.append(u)
                    vs.append(v)
                    cu += u
                    cv += v
                    cnt += 1
                if cnt > 0:
                    us.append(cu / cnt)
                    vs.append(cv / cnt)

    if not us:
        return 1.0, 1.0, 0.0, (1.0, 1.0, 1.0)

    step = max(1, len(us) // 1024)
    su = np.mod(np.array(us[::step], dtype=np.float32), 1.0)
    sv = 1.0 - np.mod(np.array(vs[::step], dtype=np.float32), 1.0)
    ix = np.clip((su * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip((sv * (h - 1)).astype(np.int32), 0, h - 1)

    px = arr_rgba[iy, ix]
    a_vals = px[:, 3] / 255.0
    min_a = float(np.min(a_vals))
    mean_a = float(np.mean(a_vals))
    semi_frac = float(np.mean((a_vals > 0.04) & (a_vals < 0.96)))

    vis = a_vals >= 0.04
    rgb_avg = (
        tuple(float(x) for x in (px[vis, :3].mean(axis=0) / 255.0))
        if np.any(vis)
        else tuple(float(x) for x in (px[:, :3].mean(axis=0) / 255.0))
    )
    return min_a, mean_a, semi_frac, rgb_avg


def alpha_bleed_rgba(arr, passes=8, valid_alpha_thresh=16.0):
    alpha = arr[:, :, 3]
    valid = alpha >= valid_alpha_thresh
    if np.all(valid) or not np.any(valid):
        return arr

    out = arr.copy()
    rgb = out[:, :, :3]
    h, w = alpha.shape
    for _ in range(passes):
        need = ~valid
        if not np.any(need):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y_src = slice(max(0, -dy), h - max(0, dy))
            x_src = slice(max(0, -dx), w - max(0, dx))
            y_dst = slice(max(0, dy), h - max(0, -dy))
            x_dst = slice(max(0, dx), w - max(0, -dx))
            v_nb = valid[y_src, x_src]
            acc[y_dst, x_dst][v_nb] += rgb[y_src, x_src][v_nb]
            cnt[y_dst, x_dst][v_nb] += 1.0
        fill = need & (cnt > 0.0)
        if not np.any(fill):
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        valid = valid | fill
    return out


def maybe_synthesize_black_bg_alpha(arr, role, is_additive=False):
    if role != "fx_overlay" and not is_additive:
        return arr
    alpha = arr[:, :, 3]
    opaque_mask = alpha >= 20.0
    if not np.any(opaque_mask):
        return arr

    luma = np.max(arr[:, :, :3], axis=2)
    opaque_luma = luma[opaque_mask]
    opaque_black_ratio = float(np.mean(opaque_luma < 22.0))
    thresh = 0.20 if role == "fx_overlay" else 0.40

    if opaque_black_ratio >= thresh and float(np.max(opaque_luma)) > 50.0:
        luma_alpha = np.clip((luma - 15.0) * (255.0 / 40.0), 0.0, 255.0)
        arr = arr.copy()
        dark_zone = luma < 50.0
        arr[:, :, 3][dark_zone] = np.minimum(alpha[dark_zone], luma_alpha[dark_zone])
    return arr


def is_dead_spa_black_overlay(rgba_arr, role, combined_name, is_plus):
    if role in ("lash_brow", "eye", "mouth_inner", "fx_overlay"):
        return False
    low = combined_name.lower()
    has_spa_hint = is_plus or bool(
        re.search(r"(?:^|[_\s])(?:s\d*|sp\d*|dp)(?:\.\d{3})?(?:\s|\.|_|$)", low)
    )
    if not has_spa_hint:
        return False

    alpha = rgba_arr[:, :, 3]
    trans_ratio = float(np.mean(alpha < 20.0))
    if trans_ratio < 0.50:
        return False

    opaque_mask = alpha >= 20.0
    if not np.any(opaque_mask):
        return True

    opaque_luma = float(np.mean(np.max(rgba_arr[:, :, :3][opaque_mask], axis=1)))
    return opaque_luma < 25.0


def resize_if_needed(pil_img, max_size):
    if max_size <= 0:
        return pil_img
    w, h = pil_img.size
    if max(w, h) <= max_size:
        return pil_img
    scale = max_size / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def run(texture_dir, max_tex_size=1024):
    tex_dirs = normalize_texture_dirs(texture_dir)
    print(
        f">>> [步骤 4] 按 MMD 节点接线 + 原生混合模式烘焙贴图（搜索 {len(tex_dirs)} 个目录 | 上限 {max_tex_size}px）..."
    )
    if not tex_dirs:
        return

    primary_dir = tex_dirs[0]
    temp_dir = os.path.join(primary_dir, "vrm_temp_baked")
    os.makedirs(temp_dir, exist_ok=True)
    tex_index = build_texture_index(tex_dirs)

    raw_pil_cache = {}
    manifest = {}

    for mat in bpy.data.materials:
        if not mat or getattr(mat, "users", 0) == 0:
            continue
        if getattr(mat, "is_grease_pencil", False):
            continue

        wiring = inspect_mmd_material_wiring(mat)
        base_img = wiring["base_img"]
        alpha_img = wiring["alpha_img"]
        emissive_src_img = wiring["emissive_img"]

        if not base_img and wiring["sphere_img"] is not None:
            sph_role = classify_material_role(mat.name, wiring["sphere_img"].name)
            if wiring["sphere_type"] == "3" or sph_role in ("eye", "fx_overlay"):
                base_img = wiring["sphere_img"]

        if not base_img:
            continue

        role = classify_material_role(mat.name, base_img.name)
        is_plus = is_plus_overlay_material(mat.name, base_img.name)
        is_sclera = is_sclera_material(mat.name, base_img.name)

        if base_img.name not in raw_pil_cache:
            dp = resolve_disk_path(base_img, tex_dirs, tex_index=tex_index)
            if (not dp or not os.path.exists(dp)) and not base_img.has_data:
                try:
                    base_img.reload()
                except Exception:
                    pass
            pil_b = image_to_pil_rgba(base_img, dp)
            raw_pil_cache[base_img.name] = (pil_b, dp)
        pil_base, disk_path = raw_pil_cache[base_img.name]
        if pil_base is None:
            continue

        arr_raw = np.array(pil_base, dtype=np.float32)

        if alpha_img is not None:
            if alpha_img.name not in raw_pil_cache:
                adp = resolve_disk_path(alpha_img, tex_dirs, tex_index=tex_index)
                raw_pil_cache[alpha_img.name] = (image_to_pil_rgba(alpha_img, adp), adp)
            pil_a, _ = raw_pil_cache[alpha_img.name]
            if pil_a is not None:
                if pil_a.size != pil_base.size:
                    pil_a = pil_a.resize(pil_base.size, Image.Resampling.BICUBIC)
                arr_a = np.array(pil_a, dtype=np.float32)
                if np.all(arr_a[:, :, 3] >= 250):
                    arr_raw[:, :, 3] = np.mean(arr_a[:, :, :3], axis=2)
                else:
                    arr_raw[:, :, 3] = arr_a[:, :, 3]

        uv_min_a, uv_mean_a, uv_semi_frac, uv_rgb = sample_material_uv_pixels(
            mat.name, arr_raw
        )

        is_explicit_noalpha = (
            "noalpha" in base_img.name.lower()
            and "alpha" not in base_img.name.lower().replace("noalpha", "")
        )
        is_additive = wiring["uses_additive_shader"] or (
            wiring["sphere_type"] == "2" and is_plus
        )
        arr_work = maybe_synthesize_black_bg_alpha(
            arr_raw, role, is_additive=is_additive
        )
        if is_additive:
            uv_min_a, uv_mean_a, uv_semi_frac, uv_rgb = sample_material_uv_pixels(
                mat.name, arr_work
            )

        orig_blend = wiring["blend_method"] or ""
        orig_surf = wiring["surface_method"] or ""
        is_explicit_alpha_wired = (
            alpha_img is not None
            or wiring["uses_transparent_bsdf"]
            or wiring["alpha"] < 0.99
            or is_plus
        )
        if role in ("face", "skin", "mouth_inner") and not is_explicit_alpha_wired:
            blender_wants_alpha = False
        elif role in ("cloth", "metal") and not is_explicit_alpha_wired:
            blender_wants_alpha = orig_blend in ("BLEND", "CLIP", "HASHED")
        else:
            blender_wants_alpha = (
                is_explicit_alpha_wired
                or orig_blend in ("BLEND", "CLIP", "HASHED")
                or orig_surf == "BLENDED"
                or (
                    role in ("fx_overlay", "lash_brow", "cutout_cloth", "eye")
                    and not is_sclera
                )
            )

        if is_sclera:
            uv_has_real_alpha = (
                uv_mean_a < 0.95 or uv_semi_frac > 0.08
            ) and not is_explicit_noalpha
        else:
            uv_thresh = 0.98 if role == "eye" else 0.95
            uv_has_real_alpha = (uv_min_a < uv_thresh) and not is_explicit_noalpha

        if alpha_img is not None or role == "fx_overlay":
            has_alpha = (uv_min_a < 0.98) or (float(np.min(arr_work[:, :, 3])) < 245.0)
        elif blender_wants_alpha and uv_has_real_alpha:
            has_alpha = True
        else:
            has_alpha = False

        if not has_alpha:
            alpha_mode = "OPAQUE"
        elif is_sclera:
            alpha_mode = "MASK" if uv_semi_frac < 0.20 else "BLEND"
        elif role == "lash_brow":
            alpha_mode = "MASK"
        elif (
            orig_blend in ("CLIP", "HASHED")
            and uv_semi_frac < 0.35
            and role not in ("fx_overlay", "eye")
        ):
            # 如 MI_Alpha1 (HASHED, uv_A=[0..0.90]) 必须走 MASK 硬裁剪，避免透明像素写入隐形 Z-buffer 墙
            alpha_mode = "MASK"
        elif (
            role in ("fx_overlay", "eye")
            or orig_blend == "BLEND"
            or wiring["uses_transparent_bsdf"]
            or uv_semi_frac > 0.35
        ):
            alpha_mode = "BLEND"
        else:
            alpha_mode = "MASK"

        dead_spa = is_dead_spa_black_overlay(
            arr_work, role, f"{mat.name} {base_img.name}", is_plus
        )

        a_tag = alpha_img.name if alpha_img else "none"
        job_key = f"{base_img.name}::{a_tag}::{alpha_mode}::{int(is_additive)}"

        if job_key not in manifest:
            try:
                arr_proc = arr_work.copy()
                if np.any(arr_proc[:, :, 3] < 250):
                    if has_alpha:
                        arr_proc = alpha_bleed_rgba(
                            arr_proc, passes=8, valid_alpha_thresh=16.0
                        )
                    else:
                        opaque_thresh = (
                            235.0 if np.any(arr_proc[:, :, 3] >= 235.0) else 128.0
                        )
                        arr_proc = alpha_bleed_rgba(
                            arr_proc, passes=24, valid_alpha_thresh=opaque_thresh
                        )
                        arr_proc[:, :, 3] = 255.0

                pil_out = Image.fromarray(
                    np.clip(arr_proc, 0, 255).astype(np.uint8), mode="RGBA"
                )
                pil_out = resize_if_needed(pil_out, max_tex_size)
                arr_final = np.array(pil_out, dtype=np.float32)
                if has_alpha:
                    arr_final = alpha_bleed_rgba(
                        arr_final, passes=4, valid_alpha_thresh=16.0
                    )

                short_hash = hashlib.md5(job_key.encode("utf-8")).hexdigest()[:6]
                raw_base = os.path.basename(disk_path) if disk_path else base_img.name
                safe_stem = re.sub(
                    r"[^a-zA-Z0-9_\-]", "_", os.path.splitext(raw_base)[0]
                )
                key_prefix = f"ww_{safe_stem}_{alpha_mode.lower()}_{short_hash}"

                if has_alpha:
                    lit_fname = f"{key_prefix}_lit.png"
                    lit_path = os.path.join(temp_dir, lit_fname)
                    Image.fromarray(
                        np.clip(arr_final, 0, 255).astype(np.uint8), mode="RGBA"
                    ).save(lit_path, format="PNG", optimize=True, compress_level=9)
                else:
                    lit_fname = f"{key_prefix}_lit.jpg"
                    lit_path = os.path.join(temp_dir, lit_fname)
                    Image.fromarray(
                        np.clip(arr_final[:, :, :3], 0, 255).astype(np.uint8),
                        mode="RGB",
                    ).save(
                        lit_path,
                        format="JPEG",
                        quality=92,
                        subsampling=0,
                        optimize=True,
                    )

                emi_fname = None
                if emissive_src_img is not None:
                    edp = resolve_disk_path(
                        emissive_src_img, tex_dirs, tex_index=tex_index
                    )
                    pil_e = image_to_pil_rgba(emissive_src_img, edp)
                    if pil_e is not None:
                        pil_e = resize_if_needed(pil_e.convert("RGB"), max_tex_size)
                        emi_fname = f"{key_prefix}_emi.jpg"
                        pil_e.save(
                            os.path.join(temp_dir, emi_fname),
                            format="JPEG",
                            quality=88,
                            subsampling=0,
                            optimize=True,
                        )
                else:
                    emi_disk = find_emissive_counterpart(
                        disk_path, tex_dirs, tex_index=tex_index
                    )
                    if emi_disk and os.path.exists(emi_disk):
                        emi_img = resize_if_needed(
                            Image.open(emi_disk).convert("RGB"), max_tex_size
                        )
                        emi_fname = f"{key_prefix}_emi.jpg"
                        emi_img.save(
                            os.path.join(temp_dir, emi_fname),
                            format="JPEG",
                            quality=88,
                            subsampling=0,
                            optimize=True,
                        )

                manifest[job_key] = {
                    "role": role,
                    "lit": lit_fname,
                    "emissive": emi_fname,
                    "has_alpha": has_alpha,
                    "alpha_mode": alpha_mode,
                    "is_dead_spa_overlay": dead_spa,
                }
                size_kb = os.path.getsize(lit_path) // 1024
                print(
                    f"   ✅ [贴图烘焙] {raw_base} -> {lit_fname} ({size_kb} KB, alpha={alpha_mode})"
                )
            except Exception as e:
                print(f"   ⚠️ 贴图 [{job_key}] 烘焙失败: {e}")

        manifest[f"mat::{mat.name}"] = {
            **manifest.get(job_key, {}),
            "uv_min_a": round(uv_min_a, 3),
            "uv_mean_a": round(uv_mean_a, 3),
            "uv_semi": round(uv_semi_frac, 3),
            "uv_rgb": [round(x, 2) for x in uv_rgb],
        }

    manifest_path = os.path.join(temp_dir, "ww_bake_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("✅ [步骤 4] 按 MMD 真实节点与混合模式烘焙完成！")
