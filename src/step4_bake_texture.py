# --- START OF FILE step4_bake_texture.py ---

import hashlib
import json
import os
import re
import tempfile
import time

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
_SKIP_TEX_DIRS = {
    "vrm_temp_baked",
    "spa",
    "sph",
    "toon",
    "toons",
    "__pycache__",
    ".git",
}

_PRIMARY_TEX_DIR_TOKENS = ("textures", "texture", "tex")
_SECONDARY_TEX_DIR_TOKENS = (
    "other",
    "backup",
    "raw",
    "orig",
    "original",
    "old",
    "unused",
    "extra",
    "source",
)

_DIFFUSE_SUFFIX_RE = re.compile(
    r"_(?:d|diff|diffuse|albedo|basecolor|base_color|bc|col|color|c)$",
    re.IGNORECASE,
)

_EMISSIVE_SUFFIX_CANDS = (
    "_e",
    "_em",
    "_emi",
    "_emissive",
    "_emission",
    "_glow",
    "_il",
    "_illum",
    "_lum",
)

_HINT_EXTRA_SUFFIXES = (
    "_n",
    "_hn",
    "_nm",
    "_normal",
    "_p",
    "_rm",
    "_orm",
    "_rs",
    "_sw_m",
    "_hl_m",
)


def _clean_path_basename(path_or_name: str) -> str:
    norm = (path_or_name or "").replace("\\", "/")
    return os.path.basename(norm)


def _dir_priority_key(dir_name: str):
    """确保 textures/tex 优先于 other tex/backup/raw，防止同名底图被未改版原图覆盖。"""
    low = (dir_name or "").strip().lower()
    if low in _PRIMARY_TEX_DIR_TOKENS:
        return (0, low)
    if any(tok in low for tok in _SECONDARY_TEX_DIR_TOKENS):
        return (2, low)
    return (1, low)


def _is_covered_by_recursive(path, entries):
    norm_p = os.path.normcase(os.path.abspath(path))
    for base_d, rec in entries:
        if not rec:
            continue
        norm_b = os.path.normcase(os.path.abspath(base_d))
        if norm_p == norm_b or norm_p.startswith(norm_b + os.sep):
            return True
    return False


def _add_unique_dir(target_list, seen, path, recursive=True):
    if not path:
        return
    abs_d = os.path.abspath(path)
    if not os.path.isdir(abs_d):
        return
    if os.path.basename(abs_d).lower() in _SKIP_TEX_DIRS:
        return
    norm = os.path.normcase(abs_d)
    if norm in seen:
        return
    if _is_covered_by_recursive(abs_d, target_list):
        return
    seen.add(norm)
    target_list.append((abs_d, recursive))


def discover_texture_scan_entries(texture_dir_or_dirs=None):
    """
    只扫描当前模型作用域内的贴图，绝不向上爬到父级模型库目录：
    1. 当前 .blend 同级目录及其下全部子目录（递归，跳过 vrm_temp_baked / spa / sph / toon / toons）
    2. 可选外部显式传入的目录（未被 .blend 目录覆盖时才追加）
    3. Blender 当前已导入图片（bpy.data.images）指向的外部目录（仅当前层，绝不递归上级目录）
    """
    entries = []
    seen = set()
    blend_dir = bpy.path.abspath("//")
    blend_dir_abs = (
        os.path.abspath(blend_dir) if (blend_dir and os.path.isdir(blend_dir)) else ""
    )

    if blend_dir_abs:
        _add_unique_dir(entries, seen, blend_dir_abs, recursive=True)

    if isinstance(texture_dir_or_dirs, (list, tuple, set)):
        raw_list = [str(x).strip() for x in texture_dir_or_dirs if x and str(x).strip()]
    elif texture_dir_or_dirs:
        raw_list = [x.strip() for x in str(texture_dir_or_dirs).split(";") if x.strip()]
    else:
        raw_list = []

    for raw in raw_list:
        p = (
            raw
            if os.path.isabs(raw)
            else os.path.abspath(os.path.join(blend_dir_abs or ".", raw))
        )
        _add_unique_dir(entries, seen, p, recursive=True)

    for img in bpy.data.images:
        fp = (img.filepath or "").replace("\\", "/")
        if not fp:
            continue
        abs_fp = bpy.path.abspath(fp)
        if fp.startswith("//") and blend_dir_abs:
            cand = os.path.abspath(os.path.join(blend_dir_abs, fp[2:]))
            if os.path.exists(cand):
                abs_fp = cand
        d = os.path.dirname(abs_fp)
        _add_unique_dir(entries, seen, d, recursive=False)

    return entries


def normalize_texture_dirs(texture_dir_or_dirs=None):
    return [d for d, _ in discover_texture_scan_entries(texture_dir_or_dirs)]


def get_baked_temp_dir(texture_dir_or_dirs=None):
    blend_dir = bpy.path.abspath("//")
    if blend_dir and os.path.isdir(blend_dir):
        return os.path.join(os.path.abspath(blend_dir), "vrm_temp_baked")
    dirs = normalize_texture_dirs(texture_dir_or_dirs)
    if dirs:
        return os.path.join(dirs[0], "vrm_temp_baked")
    return os.path.join(tempfile.gettempdir(), "wwmmd2vrm_temp_baked")


def build_texture_index(texture_dirs_or_entries):
    if isinstance(texture_dirs_or_entries, str):
        entries = [(texture_dirs_or_entries, True)]
    elif texture_dirs_or_entries and isinstance(texture_dirs_or_entries[0], tuple):
        entries = texture_dirs_or_entries
    else:
        entries = [(d, True) for d in (texture_dirs_or_entries or [])]

    by_filename = {}
    by_stem = {}

    for base_dir, recursive in entries:
        if not base_dir or not os.path.isdir(base_dir):
            continue
        if recursive:
            for root, dirs, files in os.walk(base_dir):
                dirs[:] = sorted(
                    (
                        d
                        for d in dirs
                        if d.lower() not in _SKIP_TEX_DIRS and not d.startswith(".")
                    ),
                    key=_dir_priority_key,
                )
                for fname in sorted(files):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in _SUPPORTED_EXTS:
                        continue
                    full_p = os.path.join(root, fname)
                    by_filename.setdefault(fname.lower(), full_p)
                    stem = os.path.splitext(fname)[0].lower()
                    by_stem.setdefault(stem, full_p)
        else:
            try:
                for fname in sorted(os.listdir(base_dir)):
                    full_p = os.path.join(base_dir, fname)
                    if not os.path.isfile(full_p):
                        continue
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in _SUPPORTED_EXTS:
                        continue
                    by_filename.setdefault(fname.lower(), full_p)
                    stem = os.path.splitext(fname)[0].lower()
                    by_stem.setdefault(stem, full_p)
            except OSError:
                pass

    return by_filename, by_stem


def _strip_diffuse_suffix(stem_low: str) -> str:
    return _DIFFUSE_SUFFIX_RE.sub("", stem_low)


def find_companion_emissive_path(base_img, base_disk_path, tex_index, role):
    """
    仅在节点树未接自发光时，按精确同 stem + 标准自发光后缀配对：
    如 T_actor_pelica_cloth_01_D.png -> T_actor_pelica_cloth_01_E.png
    绝不跨前缀盲扫公共贴图。
    """
    if role in ("lash_brow", "mouth_inner"):
        return None
    _, by_stem = tex_index
    raw_names = []
    if base_disk_path:
        raw_names.append(os.path.basename(base_disk_path))
    if base_img and base_img.name:
        raw_names.append(re.sub(r"\.\d{3}$", "", _clean_path_basename(base_img.name)))

    checked_bases = set()
    for rn in raw_names:
        stem_low = os.path.splitext(rn)[0].lower()
        if not stem_low:
            continue
        base_stem = _strip_diffuse_suffix(stem_low)
        for cand_base in (base_stem, stem_low):
            if not cand_base or cand_base in checked_bases:
                continue
            checked_bases.add(cand_base)
            for suf in _EMISSIVE_SUFFIX_CANDS:
                hit = by_stem.get(f"{cand_base}{suf}")
                if hit and os.path.isfile(hit):
                    return hit
    return None


def find_unwired_extra_map_names(base_img, base_disk_path, tex_index):
    """仅用于日志诊断：报告磁盘同 stem 存在哪些未接线的附加贴图。"""
    _, by_stem = tex_index
    rn = (
        os.path.basename(base_disk_path)
        if base_disk_path
        else re.sub(
            r"\.\d{3}$", "", _clean_path_basename(base_img.name if base_img else "")
        )
    )
    stem_low = os.path.splitext(rn)[0].lower()
    if not stem_low:
        return []
    base_stem = _strip_diffuse_suffix(stem_low)
    found = []
    for suf in _HINT_EXTRA_SUFFIXES:
        hit = by_stem.get(f"{base_stem}{suf}")
        if hit:
            found.append(os.path.basename(hit))
    return found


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
        px = np.empty(h * w * 4, dtype=np.float32)
        img_obj.pixels.foreach_get(px)
        px = np.flipud(px.reshape((h, w, 4)))
        return Image.fromarray(
            np.clip(px * 255.0, 0, 255).astype(np.uint8), mode="RGBA"
        )
    return None


def _bake_emissive_to_rgb(pil_e_rgba, max_tex_size):
    """将自发光 RGBA 图按 Alpha 预乘黑底（防透明区脏色泄漏），并过滤纯黑废图。"""
    if pil_e_rgba is None:
        return None, "missing"
    pil_e_rgba = resize_if_needed(pil_e_rgba.convert("RGBA"), max_tex_size)
    arr = np.array(pil_e_rgba, dtype=np.float32)
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]
    if np.any(alpha < 245.0):
        rgb = rgb * (alpha[:, :, None] / 255.0)
    luma = np.max(rgb, axis=2)
    max_val = float(np.max(luma))
    lit_ratio = float(np.mean(luma > 20.0))
    if max_val < 30.0 or lit_ratio < 0.0002:
        return None, f"empty_or_dark(max={max_val:.0f}, lit={lit_ratio * 100:.3f}%)"
    pil_rgb = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    return pil_rgb, f"ok(max={max_val:.0f}, lit={lit_ratio * 100:.2f}%)"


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


def build_mesh_uv_cache():
    """一次性使用 foreach_get 向量化提取所有材质的 UV 采样点。"""
    uv_cache = {}
    for obj in bpy.data.objects:
        if (
            obj.type != "MESH"
            or not obj.data
            or not obj.data.polygons
            or not obj.data.uv_layers
        ):
            continue
        mesh = obj.data
        n_polys = len(mesh.polygons)
        n_loops = len(mesh.loops)
        if n_polys == 0 or n_loops == 0:
            continue

        mat_idx = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("material_index", mat_idx)

        loop_start = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", loop_start)

        loop_total = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", loop_total)

        uv_arr = np.empty(n_loops * 2, dtype=np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", uv_arr)
        uv_arr = uv_arr.reshape((n_loops, 2))

        for s_idx, m in enumerate(mesh.materials):
            if not m:
                continue
            mask = mat_idx == s_idx
            if not np.any(mask):
                continue
            ls = loop_start[mask]
            lt = loop_total[mask]
            if len(ls) > 1024:
                step = max(1, len(ls) // 1024)
                ls = ls[::step]
                lt = lt[::step]

            i0 = np.clip(ls, 0, n_loops - 1)
            i1 = np.clip(ls + 1, 0, n_loops - 1)
            i2 = np.clip(ls + np.minimum(2, np.maximum(0, lt - 1)), 0, n_loops - 1)
            c_uv = (uv_arr[i0] + uv_arr[i1] + uv_arr[i2]) * (1.0 / 3.0)
            pts = np.concatenate((uv_arr[i0], c_uv), axis=0)

            if m.name in uv_cache:
                uv_cache[m.name] = np.concatenate((uv_cache[m.name], pts), axis=0)
            else:
                uv_cache[m.name] = pts
    return uv_cache


def sample_material_uv_pixels(mat_name, arr_rgba, uv_cache=None):
    h, w, _ = arr_rgba.shape
    if h <= 0 or w <= 0:
        return 1.0, 1.0, 0.0, (1.0, 1.0, 1.0)

    pts = uv_cache.get(mat_name) if uv_cache is not None else None
    if pts is None or len(pts) == 0:
        return 1.0, 1.0, 0.0, (1.0, 1.0, 1.0)

    su = np.mod(pts[:, 0], 1.0)
    sv = 1.0 - np.mod(pts[:, 1], 1.0)
    ix = np.clip((su * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip((sv * (h - 1)).astype(np.int32), 0, h - 1)

    px = arr_rgba[iy, ix]
    a_vals = px[:, 3] / 255.0
    min_a = float(np.min(a_vals))
    mean_a = float(np.mean(a_vals))

    non_opaque = a_vals < 0.98
    if np.any(non_opaque):
        semi_frac = float(np.sum((a_vals > 0.04) & (a_vals < 0.96))) / max(
            1, int(np.sum(non_opaque))
        )
    else:
        semi_frac = 0.0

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
    return pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def run(texture_dir=None, max_tex_size=1024, compress_textures=True):
    t0 = time.perf_counter()
    scan_entries = discover_texture_scan_entries(texture_dir)
    tex_dirs = [d for d, _ in scan_entries]
    tex_index = build_texture_index(scan_entries)
    temp_dir = get_baked_temp_dir(texture_dir)
    os.makedirs(temp_dir, exist_ok=True)

    size_desc = f"上限 {max_tex_size}px" if max_tex_size > 0 else "原图尺寸(不缩放)"
    comp_desc = "JPG/PNG" if compress_textures else "无损PNG(不压缩)"
    print(
        f">>> [步骤 4] 自动扫描贴图并按 MMD 节点接线烘焙（扫描 {len(tex_dirs)} 个目录, 索引 {len(tex_index[0])} 张磁盘贴图 | {size_desc}, {comp_desc}）..."
    )
    for d, rec in scan_entries:
        print(f"   📁 [贴图扫描目录] {d} ({'递归' if rec else '仅当前层'})")

    uv_cache = build_mesh_uv_cache()
    raw_arr_cache = {}
    reported_extras = set()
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
            print(f"   ⚠️ [跳过贴图] 材质 [{mat.name}] 未检测到有效的 Base 贴图接线")
            continue

        role = classify_material_role(mat.name, base_img.name)
        is_plus = is_plus_overlay_material(mat.name, base_img.name)
        is_sclera = is_sclera_material(mat.name, base_img.name)

        if base_img.name not in raw_arr_cache:
            dp = resolve_disk_path(base_img, tex_dirs, tex_index=tex_index)
            if (not dp or not os.path.exists(dp)) and not base_img.has_data:
                try:
                    base_img.reload()
                except Exception:
                    pass
            pil_b = image_to_pil_rgba(base_img, dp)
            if pil_b is not None:
                pil_b = resize_if_needed(pil_b, max_tex_size)
                arr_b = np.array(pil_b, dtype=np.float32)
            else:
                arr_b = None
            raw_arr_cache[base_img.name] = (arr_b, dp, pil_b.size if pil_b else None)
        arr_cached, disk_path, base_size = raw_arr_cache[base_img.name]
        if arr_cached is None:
            print(
                f"   ⚠️ [跳过贴图] 材质 [{mat.name}] 贴图 [{base_img.name}] 找不到磁盘文件且无内存像素"
            )
            continue

        if alpha_img is not None:
            if alpha_img.name not in raw_arr_cache:
                adp = resolve_disk_path(alpha_img, tex_dirs, tex_index=tex_index)
                pil_a = image_to_pil_rgba(alpha_img, adp)
                if pil_a is not None:
                    pil_a = resize_if_needed(pil_a, max_tex_size)
                    arr_a_c = np.array(pil_a, dtype=np.float32)
                else:
                    arr_a_c = None
                raw_arr_cache[alpha_img.name] = (
                    arr_a_c,
                    adp,
                    pil_a.size if pil_a else None,
                )
            arr_a, _, a_size = raw_arr_cache[alpha_img.name]
            arr_raw = arr_cached.copy()
            if arr_a is not None:
                if a_size != base_size:
                    pil_a_r = Image.fromarray(
                        np.clip(arr_a, 0, 255).astype(np.uint8), mode="RGBA"
                    ).resize(base_size, Image.Resampling.BILINEAR)
                    arr_a = np.array(pil_a_r, dtype=np.float32)
                if np.all(arr_a[:, :, 3] >= 250):
                    arr_raw[:, :, 3] = np.mean(arr_a[:, :, :3], axis=2)
                else:
                    arr_raw[:, :, 3] = arr_a[:, :, 3]
        else:
            arr_raw = arr_cached

        # 自发光贴图来源：优先节点接线，未接线时精确同 stem 匹配 *_E/_EMI/_EMISSIVE/_GLOW/_IL
        emi_disk_path = None
        emi_source_label = "none"
        if emissive_src_img is not None:
            emi_disk_path = resolve_disk_path(
                emissive_src_img, tex_dirs, tex_index=tex_index
            )
            emi_source_label = f"node:{emissive_src_img.name}"
        else:
            comp_emi = find_companion_emissive_path(
                base_img, disk_path, tex_index, role
            )
            if comp_emi is not None:
                emi_disk_path = comp_emi
                emi_source_label = f"stem:{os.path.basename(comp_emi)}"

        uv_min_a, uv_mean_a, uv_semi_frac, uv_rgb = sample_material_uv_pixels(
            mat.name, arr_raw, uv_cache=uv_cache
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
                mat.name, arr_work, uv_cache=uv_cache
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
            blender_wants_alpha = orig_blend == "BLEND"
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
                uv_mean_a < 0.95 or uv_semi_frac > 0.35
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
            alpha_mode = "MASK" if uv_semi_frac < 0.35 else "BLEND"
        elif role == "lash_brow":
            alpha_mode = "MASK"
        elif role in ("fx_overlay", "eye"):
            alpha_mode = "BLEND"
        elif (
            orig_blend == "BLEND"
            and not is_plus
            and uv_semi_frac <= 0.10
            and uv_min_a <= 0.15
        ):
            alpha_mode = "MASK"
        elif orig_blend == "BLEND":
            alpha_mode = "BLEND"
        elif (
            orig_blend in ("CLIP", "HASHED") and uv_mean_a >= 0.55 and uv_min_a <= 0.15
        ):
            alpha_mode = "MASK"
        elif wiring["uses_transparent_bsdf"] or uv_semi_frac > 0.35:
            alpha_mode = "BLEND"
        else:
            alpha_mode = "MASK"

        dead_spa = is_dead_spa_black_overlay(
            arr_work, role, f"{mat.name} {base_img.name}", is_plus
        )

        a_tag = alpha_img.name if alpha_img else "none"
        job_key = (
            f"{base_img.name}::{a_tag}::{emi_source_label}::{alpha_mode}"
            f"::{int(is_additive)}::{max_tex_size}::{int(compress_textures)}"
        )

        if job_key not in manifest:
            try:
                arr_proc = arr_work
                if np.any(arr_proc[:, :, 3] < 250):
                    if has_alpha:
                        arr_proc = alpha_bleed_rgba(
                            arr_proc, passes=6, valid_alpha_thresh=16.0
                        )
                    elif float(np.mean(arr_proc[:, :, 3] < 250)) > 0.0005:
                        opaque_thresh = (
                            235.0 if np.any(arr_proc[:, :, 3] >= 235.0) else 128.0
                        )
                        arr_proc = alpha_bleed_rgba(
                            arr_proc, passes=6, valid_alpha_thresh=opaque_thresh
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
                        np.clip(arr_proc, 0, 255).astype(np.uint8), mode="RGBA"
                    ).save(
                        lit_path,
                        format="PNG",
                        compress_level=4 if compress_textures else 0,
                    )
                elif compress_textures:
                    lit_fname = f"{key_prefix}_lit.jpg"
                    lit_path = os.path.join(temp_dir, lit_fname)
                    Image.fromarray(
                        np.clip(arr_proc[:, :, :3], 0, 255).astype(np.uint8),
                        mode="RGB",
                    ).save(
                        lit_path,
                        format="JPEG",
                        quality=92,
                        subsampling=0,
                    )
                else:
                    lit_fname = f"{key_prefix}_lit.png"
                    lit_path = os.path.join(temp_dir, lit_fname)
                    Image.fromarray(
                        np.clip(arr_proc[:, :, :3], 0, 255).astype(np.uint8),
                        mode="RGB",
                    ).save(
                        lit_path,
                        format="PNG",
                        compress_level=0,
                    )

                emi_fname = None
                emi_note = ""
                if emissive_src_img is not None or emi_disk_path is not None:
                    pil_e_rgba = image_to_pil_rgba(emissive_src_img, emi_disk_path)
                    pil_e_rgb, emi_status = _bake_emissive_to_rgb(
                        pil_e_rgba, max_tex_size
                    )
                    if pil_e_rgb is not None:
                        if compress_textures:
                            emi_fname = f"{key_prefix}_emi.jpg"
                            pil_e_rgb.save(
                                os.path.join(temp_dir, emi_fname),
                                format="JPEG",
                                quality=88,
                                subsampling=0,
                            )
                        else:
                            emi_fname = f"{key_prefix}_emi.png"
                            pil_e_rgb.save(
                                os.path.join(temp_dir, emi_fname),
                                format="PNG",
                                compress_level=0,
                            )
                        emi_note = (
                            f", emi={emi_fname} ({emi_source_label}, {emi_status})"
                        )
                    else:
                        print(
                            f"   ℹ️ [跳过自发光] {raw_base} 候选 {emi_source_label} -> {emi_status}"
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
                    f"   ✅ [贴图烘焙] {raw_base} -> {lit_fname} ({size_kb} KB, alpha={alpha_mode}{emi_note})"
                )

                if base_img.name not in reported_extras:
                    reported_extras.add(base_img.name)
                    extras = find_unwired_extra_map_names(
                        base_img, disk_path, tex_index
                    )
                    if extras:
                        print(
                            f"      ℹ️ [未接线附加图] {raw_base} 同前缀存在: {', '.join(extras)}（MToon 未自动猜通道）"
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

    print(
        f"✅ [步骤 4] 自动扫描并烘焙完成！耗时 {time.perf_counter() - t0:.2f}s | 缓存目录: {temp_dir}"
    )
