# --- START OF FILE step5_mtoon_materials.py ---

import json
import os

import bpy
import numpy as np
from PIL import Image

from step0_mat_map import (
    classify_material_role,
    inspect_mmd_material_wiring,
)
from step4_bake_texture import (
    get_baked_temp_dir,
    is_plus_overlay_material,
    is_sclera_material,
    normalize_texture_dirs,
)

DOUBLE_SIDED_KEYWORDS = (
    "skirt",
    "dress",
    "裙",
    "スカート",
    "裾",
    "下摆",
    "下擺",
    "cape",
    "cloak",
    "マント",
    "披风",
    "披風",
    "斗篷",
    "ribbon",
    "tie",
    "リボン",
    "飘带",
    "飄帶",
    "丝带",
    "絲帶",
    "带",
    "帶",
    "纽",
    "紐",
    "吊带",
    "ストラップ",
    "sleeve",
    "袖",
    "frill",
    "フリル",
    "荷叶边",
    "蕾丝",
    "レース",
    "pant",
    "pan",
    "下着",
    "パンツ",
    "底裤",
    "内裤",
    "安全裤",
    "裤",
    "褲",
    "cloth",
    "衣",
    "饰",
    "飾",
    "链",
    "鏈",
    "穗",
    "佩",
    "挂",
    "掛",
    "羽",
    "翼",
    "hair",
    "bangs",
    "发",
    "髮",
    "髪",
    "piao",
    "飘",
    "ornament",
    "accessory",
    "pendant",
)

ACCESSORY_OVERLAY_KEYWORDS = (
    "饰",
    "飾",
    "带",
    "帶",
    "链",
    "鏈",
    "穗",
    "佩",
    "挂",
    "掛",
    "纽",
    "紐",
    "飘",
    "ribbon",
    "strap",
    "piao",
    "pendant",
    "accessory",
    "ornament",
    "brooch",
    "badge",
    "necklace",
    "earring",
    "ring",
    "charm",
    "tassel",
    "tie",
    "bow",
)

_MAX_FALLBACK_PIXELS = 4096 * 4096


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _clamp_rgb(rgb):
    return (
        _clamp(float(rgb[0]), 0.0, 1.0),
        _clamp(float(rgb[1]), 0.0, 1.0),
        _clamp(float(rgb[2]), 0.0, 1.0),
    )


def _rgb_luma(rgb) -> float:
    r, g, b = _clamp_rgb(rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _rgb_sat(rgb) -> float:
    r, g, b = _clamp_rgb(rgb)
    mx = max(r, g, b)
    mn = min(r, g, b)
    return 0.0 if mx <= 1e-6 else (mx - mn) / mx


def _linear_to_srgb_np(arr: np.ndarray) -> np.ndarray:
    x = np.maximum(arr, 0.0)
    return np.clip(
        np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055),
        0.0,
        1.0,
    )


def _stats_from_rgba_np(rgba: np.ndarray, is_linear: bool = False):
    rgb = rgba[:, :, :3]
    rgb = _linear_to_srgb_np(rgb) if is_linear else np.clip(rgb, 0.0, 1.0)
    alpha = np.clip(rgba[:, :, 3], 0.0, 1.0)

    flat_rgb = rgb.reshape((-1, 3))
    flat_a = alpha.reshape(-1)
    vis_mask = flat_a > 0.1
    vis_rgb = flat_rgb[vis_mask] if np.any(vis_mask) else flat_rgb

    luma = 0.2126 * vis_rgb[:, 0] + 0.7152 * vis_rgb[:, 1] + 0.0722 * vis_rgb[:, 2]
    max_c = np.max(vis_rgb, axis=1)
    min_c = np.min(vis_rgb, axis=1)
    sat = np.where(max_c > 1e-6, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)

    return {
        "mean_luma": float(np.mean(luma)),
        "p50_luma": float(np.percentile(luma, 50)),
        "p90_luma": float(np.percentile(luma, 90)),
        "p99_max": float(np.percentile(max_c, 99)),
        "lit_ratio": float(np.mean(max_c > 0.08)),
        "hot_ratio": float(np.mean(max_c > 0.50)),
        "mean_rgb": tuple(float(x) for x in np.mean(vis_rgb, axis=0)),
        "sat": float(np.mean(sat)),
        "max_a": float(np.max(flat_a)),
        "pct_a_gt_01": float(np.mean(vis_mask)) * 100.0,
    }


def analyze_image_stats(img, cache=None, max_samples=65536):
    """
    内存安全地统计贴图视觉 sRGB 亮度、饱和度与 Alpha：
    1. 优先用 PIL 对磁盘文件做 256px 缩略图统计（毫秒级、<1MB RAM，避免 4K/8K 原图 OOM）；
    2. 无磁盘文件时仅在 <=4K 下安全回退 foreach_get。
    """
    if not img:
        return None
    if cache is not None and img.name in cache:
        return cache[img.name]

    stats = None
    fp = bpy.path.abspath(img.filepath) if img.filepath else ""
    if fp and os.path.isfile(fp):
        try:
            with Image.open(fp) as pil_im:
                orig_w, orig_h = pil_im.size
                pil_rgba = pil_im.convert("RGBA")
                pil_rgba.thumbnail((256, 256), Image.Resampling.BILINEAR)
                rgba = np.asarray(pil_rgba, dtype=np.float32) / 255.0
            stats = _stats_from_rgba_np(rgba, is_linear=False)
            stats["orig_w"] = int(orig_w)
            stats["orig_h"] = int(orig_h)
        except Exception:
            stats = None

    if stats is None and img.has_data and img.size[0] > 0 and img.size[1] > 0:
        w, h = int(img.size[0]), int(img.size[1])
        total_px = w * h
        if total_px <= _MAX_FALLBACK_PIXELS:
            try:
                expected_len = total_px * 4
                if len(img.pixels) == expected_len:
                    buf = np.empty(expected_len, dtype=np.float32)
                    img.pixels.foreach_get(buf)
                    arr = buf.reshape((total_px, 4))
                    step = max(1, total_px // max_samples)
                    sub = arr[::step].reshape((-1, 1, 4))
                    stats = _stats_from_rgba_np(
                        sub, is_linear=bool(getattr(img, "is_float", False))
                    )
                    stats["orig_w"] = w
                    stats["orig_h"] = h
            except Exception:
                stats = None

    if cache is not None:
        cache[img.name] = stats
    return stats


def is_double_sided_material(
    mat_name: str, role: str, is_orig_double_sided: bool
) -> bool:
    """强制对饰品、飘带、挂件、裙子、薄片布料、头发、睫毛等单层网格开启双面渲染"""
    if is_orig_double_sided:
        return True
    if role in ("lash_brow", "fx_overlay", "cutout_cloth", "hair"):
        return True
    low = mat_name.lower()
    return any(kw in low for kw in DOUBLE_SIDED_KEYWORDS)


def _ensure_image_loaded_and_packed(img):
    """在 pack 前强制触发像素解码，避免 Blender 5.x 首次 load 出现 no_data 与视口黑贴图。"""
    if not img:
        return
    try:
        if not img.has_data:
            img.reload()
        _ = img.size[0]
        if not img.packed_file:
            img.pack()
    except Exception:
        pass


def load_baked_img(search_dirs, filename, colorspace="sRGB"):
    if not search_dirs or not filename:
        return None
    if isinstance(search_dirs, str):
        search_dirs = [search_dirs]

    for td in search_dirs:
        for fpath in (
            os.path.join(td, filename),
            os.path.join(td, "vrm_temp_baked", filename),
        ):
            if os.path.exists(fpath):
                bname = os.path.basename(fpath)
                img = bpy.data.images.get(bname)
                if img is not None:
                    if img.filepath != fpath or not img.has_data:
                        if img.filepath != fpath and img.packed_file:
                            try:
                                img.unpack(method="REMOVE")
                            except Exception:
                                pass
                        img.filepath = fpath
                        try:
                            img.reload()
                        except Exception:
                            pass
                else:
                    img = bpy.data.images.load(fpath, check_existing=True)
                try:
                    img.colorspace_settings.name = colorspace
                except Exception:
                    pass
                _ensure_image_loaded_and_packed(img)
                return img
    return None


def resolve_untextured_color(diffuse_rgb, ambient_rgb, role):
    dr, dg, db = _clamp_rgb(diffuse_rgb)
    ar, ag, ab = _clamp_rgb(ambient_rgb)
    d_max = max(dr, dg, db)
    a_max = max(ar, ag, ab)

    if d_max <= 0.02:
        if a_max <= 0.05 or role in ("lash_brow",):
            return (dr, dg, db)
        return (ar, ag, ab)

    # 避免把本来就亮的漫反射再叠加过多 ambient 导致纯色材质过曝
    mix_w = 0.25 if d_max > 0.65 else 0.40
    return (
        _clamp(dr + ar * mix_w, 0.0, 1.0),
        _clamp(dg + ag * mix_w, 0.0, 1.0),
        _clamp(db + ab * mix_w, 0.0, 1.0),
    )


def get_shade_tint_tuple(shading_role):
    if shading_role in ("face", "skin"):
        return (0.93, 0.80, 0.77)
    if shading_role in ("eye", "fx_overlay"):
        return (0.94, 0.93, 0.96)
    if shading_role == "hair":
        return (0.82, 0.80, 0.87)
    if shading_role == "metal":
        return (0.78, 0.80, 0.86)
    if shading_role == "mouth_inner":
        return (0.84, 0.73, 0.73)
    return (0.82, 0.80, 0.86)


def compute_global_exposure_profile(skin_lumas, ref_lumas):
    """
    根据模型整体（优先肤色，结合非黑/非纯白参考材质交叉校验）的亮度分布，
    生成平滑有界的曝光补偿参数：
      exposure_adj < 0 表示模型偏亮（收敛过曝、拉开阴影层次）
      exposure_adj > 0 表示模型偏暗（减少阴影衰减、提亮暗部细节）
    """
    skin_med = float(np.median(skin_lumas)) if skin_lumas else None
    ref_med = float(np.median(ref_lumas)) if ref_lumas else None

    if skin_med is not None:
        if skin_med > 0.82:
            raw_adj = -((skin_med - 0.82) / 0.16)
        elif skin_med < 0.56:
            # 若其余材质整体明亮，大概率是深肤色角色或局部暗 UV，不做全局暴力提亮
            if ref_med is not None and ref_med > 0.62:
                raw_adj = 0.0
            else:
                raw_adj = (
                    (0.56 - skin_med) / 0.30
                    if skin_med < 0.45
                    else (0.56 - skin_med) / 0.45
                )
        else:
            raw_adj = 0.0
    elif ref_med is not None:
        if ref_med > 0.76:
            raw_adj = -((ref_med - 0.76) / 0.20)
        elif ref_med < 0.34:
            raw_adj = (0.34 - ref_med) / 0.24
        else:
            raw_adj = 0.0
    else:
        raw_adj = 0.0

    # 如果参考材质与皮肤趋势明显一致，轻度加强
    if skin_med is not None and ref_med is not None:
        if ref_med > 0.82 and raw_adj <= 0.0:
            raw_adj -= 0.18
        elif ref_med < 0.26 and skin_med < 0.58 and raw_adj >= 0.0:
            raw_adj += 0.20

    exposure_adj = _clamp(raw_adj, -1.0, 1.0)
    if exposure_adj <= -0.20:
        mode = "bright(收敛过曝)"
    elif exposure_adj >= 0.20:
        mode = "dark(提亮暗部)"
    else:
        mode = "balanced(均衡)"

    return {
        "mode": mode,
        "exposure_adj": exposure_adj,
        "skin_med": skin_med,
        "ref_med": ref_med,
        "shift_bias": exposure_adj * 0.16,
        "gi_bias": exposure_adj * 0.14,
        "emi_scale": _clamp(1.0 + exposure_adj * 0.28, 0.65, 1.15),
    }


def resolve_smart_base_color_factor(
    lit_img,
    lit_stats,
    uv_rgb,
    diffuse_rgb,
    ambient_rgb,
    role,
    eff_alpha,
    is_sclera,
    exposure_adj,
):
    """
    智能决定 base_color_factor：
    - 有正常贴图时绝不再被 MMD diffuse=(0,0,0) / ambient=(0.15) 乘成死黑；
    - 仅当底图本身是低饱和白底且 MMD diffuse 明显有色时保留染色意图；
    - 极端过亮贴图或高曝光模型温和压回高亮，避免死白爆光（严格限制在 [0, 1]）。
    """
    if lit_img is None:
        ur, ug, ub = resolve_untextured_color(diffuse_rgb, ambient_rgb, role)
        return (ur, ug, ub, eff_alpha), "untex"

    if uv_rgb is not None:
        ref_rgb = uv_rgb
    elif lit_stats is not None:
        ref_rgb = lit_stats["mean_rgb"]
    else:
        return (1.0, 1.0, 1.0, eff_alpha), "tex_default"

    tex_luma = _rgb_luma(ref_rgb)
    tex_sat = _rgb_sat(ref_rgb)
    img_sat = lit_stats["sat"] if lit_stats is not None else tex_sat
    clamped_diff = _clamp_rgb(diffuse_rgb)
    diff_sat = _rgb_sat(clamped_diff)
    diff_max = max(clamped_diff)

    # 低饱和白底贴图 + 明显彩色的 MMD diffuse -> 保留染色
    if (
        not is_sclera
        and role not in ("face", "skin", "eye", "mouth_inner")
        and tex_luma > 0.80
        and tex_sat < 0.10
        and img_sat < 0.15
        and diff_sat > 0.30
        and diff_max > 0.30
    ):
        return (
            clamped_diff[0],
            clamped_diff[1],
            clamped_diff[2],
            eff_alpha,
        ), "white_tex_tint"

    # 默认保持贴图原色 (1, 1, 1)，绝不让低 diffuse 占位符把贴图乘黑
    gain = 1.0
    reason = "tex_raw"

    p90 = lit_stats["p90_luma"] if lit_stats is not None else tex_luma
    if is_sclera:
        if exposure_adj < -0.15:
            gain = _clamp(1.0 + exposure_adj * 0.10, 0.90, 1.0)
            reason = "sclera_cap"
    elif role in ("face", "skin"):
        if tex_luma > 0.86 or (exposure_adj < -0.20 and tex_luma > 0.78):
            over = max(0.0, tex_luma - 0.80) * 0.45 + max(0.0, -exposure_adj) * 0.08
            gain = _clamp(1.0 - over, 0.84, 1.0)
            reason = "skin_hl_cap"
    elif role not in ("lash_brow", "eye", "fx_overlay", "mouth_inner"):
        if (tex_luma > 0.85 and p90 > 0.92) or (
            exposure_adj < -0.25 and tex_luma > 0.76
        ):
            over = max(0.0, tex_luma - 0.78) * 0.35 + max(0.0, -exposure_adj) * 0.08
            gain = _clamp(1.0 - over, 0.85, 1.0)
            reason = "hl_cap"

    return (gain, gain, gain, eff_alpha), reason


def resolve_smart_emissive(
    emissive_img,
    emi_stats,
    lit_stats,
    role,
    exposure_profile,
    emi_source=None,
):
    """
    智能评估自发光贴图：
    1. 过滤纯黑废图；
    2. 过滤误配的大面积底图 copy / 皮肤整图 / 光照图（保留节点真接与小尺寸专用发光贴图）；
    3. 按发光面积与峰值亮度动态计算强度，彻底避免 (1, 1, 1) 爆白过曝。
    """
    if emissive_img is None or emi_stats is None:
        return None, (0.0, 0.0, 0.0), "none"

    p99 = emi_stats["p99_max"]
    lit_ratio = emi_stats["lit_ratio"]
    hot_ratio = emi_stats["hot_ratio"]
    mean_luma = emi_stats["mean_luma"]
    is_node_wired = emi_source == "node"
    is_small_tex = (
        emi_stats.get("orig_w", 1024) <= 512 and emi_stats.get("orig_h", 1024) <= 512
    )

    if p99 < 0.08 or lit_ratio < 0.0005:
        return None, (0.0, 0.0, 0.0), f"skip_dark(p99={p99:.2f},lit={lit_ratio:.3f})"

    looks_like_albedo_copy = False
    if lit_stats is not None and role not in ("fx_overlay", "eye"):
        luma_diff = abs(mean_luma - lit_stats["mean_luma"])
        rgb_diff = (
            sum(
                abs(emi_stats["mean_rgb"][i] - lit_stats["mean_rgb"][i])
                for i in range(3)
            )
            / 3.0
        )
        if luma_diff < 0.08 and rgb_diff < 0.08 and lit_ratio > 0.35:
            looks_like_albedo_copy = True

    if not is_node_wired:
        if looks_like_albedo_copy:
            return (
                None,
                (0.0, 0.0, 0.0),
                f"skip_albedo_copy(lit={lit_ratio:.2f},luma={mean_luma:.2f})",
            )
        if role in ("face", "skin") and (lit_ratio > 0.18 or mean_luma > 0.15):
            return (
                None,
                (0.0, 0.0, 0.0),
                f"skip_skin_flood(lit={lit_ratio:.2f},luma={mean_luma:.2f})",
            )
        if (
            role not in ("fx_overlay", "eye")
            and not is_small_tex
            and (lit_ratio > 0.50 or hot_ratio > 0.28 or mean_luma > 0.35)
        ):
            return (
                None,
                (0.0, 0.0, 0.0),
                f"skip_flood(lit={lit_ratio:.2f},hot={hot_ratio:.2f},luma={mean_luma:.2f})",
            )

    if role == "eye":
        base_s = 0.45 if lit_ratio <= 0.15 else 0.28
    elif role == "fx_overlay":
        base_s = 0.72 if lit_ratio <= 0.25 else 0.48
    elif is_small_tex and lit_ratio > 0.35:
        base_s = 0.45 if is_node_wired else 0.34
    elif lit_ratio <= 0.05:
        base_s = 0.70 if is_node_wired else 0.62
    elif lit_ratio <= 0.18:
        base_s = 0.48 if is_node_wired else 0.40
    else:
        base_s = 0.30 if is_node_wired else 0.22

    peak_scale = _clamp(1.08 - p99 * 0.22, 0.78, 1.0)
    strength = _clamp(base_s * peak_scale * exposure_profile["emi_scale"], 0.12, 0.80)
    src_flag = "node" if is_node_wired else ("small" if is_small_tex else "stem")
    return (
        emissive_img,
        (strength, strength, strength),
        f"ok[{src_flag}](s={strength:.2f},lit={lit_ratio:.2f},p99={p99:.2f})",
    )


def resolve_smart_mtoon_shading(
    shading_role,
    is_sclera,
    is_shining_add,
    mat_luma,
    exposure_profile,
):
    """
    结合角色语义、材质自身明暗与全局曝光偏移，自适应设置 MToon 阴影色、偏移、卡通度与 GI 均衡度。
    """
    shift_bias = exposure_profile["shift_bias"]
    gi_bias = exposure_profile["gi_bias"]
    exp_adj = exposure_profile["exposure_adj"]

    tint = list(get_shade_tint_tuple(shading_role))

    if is_sclera:
        shift = _clamp(0.28 + shift_bias * 0.6, 0.12, 0.45)
        toony = 0.72
        gi = _clamp(0.78 + gi_bias * 0.4, 0.65, 0.88)
        shade_rgb = (
            _clamp(0.92 + exp_adj * 0.03, 0.86, 0.96),
            _clamp(0.92 + exp_adj * 0.03, 0.86, 0.96),
            _clamp(0.95 + exp_adj * 0.02, 0.90, 0.98),
        )
        return shade_rgb, shift, toony, gi

    if shading_role in ("face", "skin"):
        shift = _clamp(0.02 + shift_bias * 0.9, -0.18, 0.22)
        toony = 0.28
        gi = _clamp(0.72 + gi_bias * 0.9, 0.52, 0.88)
        tint_mul = _clamp(1.0 + exp_adj * 0.06, 0.90, 1.06)
        shade_rgb = tuple(_clamp(c * tint_mul, 0.62, 0.96) for c in tint)
        return shade_rgb, shift, toony, gi

    if shading_role in ("eye", "fx_overlay"):
        shift = _clamp(0.0 + shift_bias * 0.6, -0.12, 0.18)
        toony = 0.22
        gi = _clamp(0.80 + gi_bias * 0.6, 0.62, 0.92)
        shade_rgb = tuple(_clamp(c + exp_adj * 0.03, 0.82, 0.97) for c in tint)
        return shade_rgb, shift, toony, gi

    if shading_role == "mouth_inner":
        shift = _clamp(-0.04 + shift_bias * 0.5, -0.16, 0.12)
        toony = 0.35
        gi = _clamp(0.70 + gi_bias * 0.6, 0.55, 0.85)
        shade_rgb = tuple(_clamp(c + exp_adj * 0.04, 0.65, 0.92) for c in tint)
        return shade_rgb, shift, toony, gi

    if shading_role == "hair":
        base_shift, toony, base_gi = -0.02, 0.50, 0.65
    elif shading_role == "metal":
        base_shift, toony, base_gi = -0.04, 0.58, 0.60
    else:
        base_shift, toony, base_gi = -0.02, 0.40, 0.68

    if is_shining_add:
        base_shift += 0.04
        tint = [_clamp(c + 0.05, 0.0, 0.90) for c in tint]

    local_shift = 0.0
    local_gi = 0.0
    local_tint_mul = 1.0
    if mat_luma is not None and shading_role != "lash_brow":
        if mat_luma < 0.24:
            t = _clamp((0.24 - mat_luma) / 0.20, 0.0, 1.0)
            local_shift += 0.09 * t
            local_gi += 0.10 * t
            local_tint_mul += 0.10 * t
        elif mat_luma > 0.78:
            t = _clamp((mat_luma - 0.78) / 0.20, 0.0, 1.0)
            local_shift -= 0.10 * t
            local_gi -= 0.12 * t
            local_tint_mul -= 0.08 * t

    shift = _clamp(base_shift + shift_bias + local_shift, -0.24, 0.22)
    gi = _clamp(base_gi + gi_bias + local_gi, 0.45, 0.88)
    mul = _clamp(local_tint_mul + exp_adj * 0.06, 0.84, 1.14)
    shade_rgb = tuple(_clamp(c * mul, 0.62, 0.94) for c in tint)
    return shade_rgb, shift, toony, gi


def is_cosmetic_blush_overlay(mat_name: str, img_name: str = "") -> bool:
    s = f"{mat_name} {img_name}".lower()
    return any(
        kw in s
        for kw in (
            "颜赤",
            "顔赤",
            "顏赤",
            "赤面",
            "腮红",
            "腮紅",
            "红晕",
            "紅暈",
            "脸红",
            "臉紅",
            "cheek",
            "blush",
            "颜+",
            "顔+",
            "顏+",
        )
    )


def describe_original_nodes(mat):
    if not mat or not mat.use_nodes or not mat.node_tree:
        return "no_nodes"
    parts = []
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE":
            vec_src = ""
            v_inp = n.inputs.get("Vector")
            if v_inp and v_inp.is_linked:
                lk = v_inp.links[0]
                vec_src = f"<-{lk.from_node.name}.{lk.from_socket.name}"
            outs = []
            for out_s in n.outputs:
                for lk in out_s.links:
                    outs.append(f"{out_s.name}->{lk.to_node.name}.{lk.to_socket.name}")
            out_str = f" [{';'.join(outs)}]" if outs else ""
            parts.append(
                f"IMG[{n.name}:{n.image.name if n.image else 'None'}{vec_src}{out_str}]"
            )
    return ", ".join(parts) or "empty"


def inspect_img_alpha_stats(img, stats_cache=None):
    st = analyze_image_stats(img, stats_cache)
    if st is None:
        return "no_data"
    return f"maxA={st['max_a']:.2f}, pct(A>0.1)={st['pct_a_gt_01']:.1f}%"


def sync_active_render_uvs():
    """确保多 UV 层网格的 active 与 active_render 一致，防止导出错绑 TEXCOORD_0。"""
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.data and obj.data.uv_layers:
            uvs = obj.data.uv_layers
            if uvs.active is not None:
                uvs.active.active_render = True


def collect_mesh_slot_stats():
    stats = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data or not obj.data.polygons:
            continue
        mesh = obj.data
        uv_names = [uv.name for uv in mesh.uv_layers] if mesh.uv_layers else []
        has_cn = hasattr(mesh, "corner_normals")
        cn_list = mesh.corner_normals if has_cn else None

        for s_idx, m in enumerate(mesh.materials):
            if not m:
                continue
            f_cnt = 0
            flip_cnt = 0
            sum_y = 0.0
            sum_ny = 0.0
            min_y = 1e9
            max_y = -1e9
            min_ny = 1e9
            max_ny = -1e9
            for poly in mesh.polygons:
                if poly.material_index != s_idx:
                    continue
                f_cnt += 1
                cy = poly.center.y
                sum_y += cy
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                p_no = poly.normal
                ny = p_no.y
                sum_ny += ny
                if ny < min_ny:
                    min_ny = ny
                if ny > max_ny:
                    max_ny = ny
                if cn_list is not None and p_no.length_squared > 1e-12:
                    for l_idx in poly.loop_indices:
                        if p_no.dot(cn_list[l_idx].vector) < -0.1:
                            flip_cnt += 1
                            break
            prev = stats.get(
                m.name,
                {
                    "faces": 0,
                    "flips": 0,
                    "uvs": uv_names,
                    "sum_y": 0.0,
                    "sum_ny": 0.0,
                    "min_y": 1e9,
                    "max_y": -1e9,
                    "min_ny": 1e9,
                    "max_ny": -1e9,
                },
            )
            prev["faces"] += f_cnt
            prev["flips"] += flip_cnt
            prev["sum_y"] += sum_y
            prev["sum_ny"] += sum_ny
            prev["min_y"] = min(prev["min_y"], min_y)
            prev["max_y"] = max(prev["max_y"], max_y)
            prev["min_ny"] = min(prev["min_ny"], min_ny)
            prev["max_ny"] = max(prev["max_ny"], max_ny)
            stats[m.name] = prev

    for st in stats.values():
        denom = max(1, st["faces"])
        st["avg_y"] = st["sum_y"] / denom
        st["avg_ny"] = st["sum_ny"] / denom
        if st["faces"] == 0:
            st["min_y"] = st["max_y"] = st["min_ny"] = st["max_ny"] = 0.0
    return stats


def _empty_mesh_stat():
    return {
        "faces": 0,
        "flips": 0,
        "uvs": [],
        "avg_y": 0.0,
        "avg_ny": 0.0,
        "min_y": 0.0,
        "max_y": 0.0,
        "min_ny": 0.0,
        "max_ny": 0.0,
    }


def run(texture_dir=None):
    print(">>> [步骤 5] 根据 MMD 真实节点接线并自适应曝光绑定 VRM MToon 1.0 材质...")
    sync_active_render_uvs()

    temp_dir = get_baked_temp_dir(texture_dir)
    tex_dirs = normalize_texture_dirs(texture_dir)
    search_dirs = [temp_dir] + [d for d in tex_dirs if d != temp_dir]

    manifest = {}
    for base in search_dirs:
        for fname in ("ww_bake_manifest.json", "zzz_bake_manifest.json"):
            for m_path in (
                os.path.join(base, fname),
                os.path.join(base, "vrm_temp_baked", fname),
            ):
                if os.path.exists(m_path):
                    with open(m_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    break
            if manifest:
                break
        if manifest:
            break

    mesh_stats = collect_mesh_slot_stats()
    loaded_cache = {}
    img_stats_cache = {}

    # Pass 1: 收集所有材质的接线与贴图像素亮度统计，构建模型全局曝光基线
    prepared = []
    skin_lumas = []
    ref_lumas = []

    for mat in bpy.data.materials:
        if not mat or getattr(mat, "users", 0) == 0:
            continue
        if getattr(mat, "is_grease_pencil", False):
            continue

        orig_nodes_desc = describe_original_nodes(mat)
        orig_overlap = getattr(
            mat, "use_transparency_overlap", getattr(mat, "show_transparent_back", None)
        )
        wiring = inspect_mmd_material_wiring(mat)
        orig_img = wiring["base_img"]
        sphere_type = wiring["sphere_type"]
        sphere_img = wiring["sphere_img"]
        if not orig_img and sphere_img is not None:
            sph_role = classify_material_role(mat.name, sphere_img.name)
            if sphere_type == "3" or sph_role in ("eye", "fx_overlay"):
                orig_img = sphere_img

        orig_img_name = orig_img.name if orig_img else ""
        diffuse_rgb = wiring["diffuse"]
        ambient_rgb = wiring["ambient"]
        mat_alpha = wiring["alpha"]
        is_double_sided = wiring["double_sided"]
        orig_blend = wiring["blend_method"] or wiring["surface_method"] or "None"
        sph_img_name = sphere_img.name if sphere_img else "None"

        role = classify_material_role(mat.name, orig_img_name)
        shading_role = "face" if role in ("face", "skin") else role

        info = manifest.get(f"mat::{mat.name}", {})
        st = mesh_stats.get(mat.name, _empty_mesh_stat())
        is_dead_spa = bool(info.get("is_dead_spa_overlay", False))
        is_plus = is_plus_overlay_material(mat.name, orig_img_name)
        is_sclera = is_sclera_material(mat.name, orig_img_name)
        is_accessory = any(
            kw in f"{mat.name} {orig_img_name}".lower()
            for kw in ACCESSORY_OVERLAY_KEYWORDS
        )
        is_blush = is_cosmetic_blush_overlay(mat.name, orig_img_name)

        lit_fname = info.get("lit")
        if lit_fname:
            if lit_fname not in loaded_cache:
                loaded_cache[lit_fname] = load_baked_img(search_dirs, lit_fname, "sRGB")
            lit_img = loaded_cache[lit_fname]
        else:
            lit_img = None

        if lit_img is None and orig_img is not None:
            _ensure_image_loaded_and_packed(orig_img)
            if orig_img.has_data and orig_img.size[0] > 0 and orig_img.size[1] > 0:
                if orig_img.colorspace_settings.name != "sRGB":
                    try:
                        orig_img.colorspace_settings.name = "sRGB"
                    except Exception:
                        pass
                lit_img = orig_img

        emi_fname = info.get("emissive")
        if emi_fname:
            if emi_fname not in loaded_cache:
                loaded_cache[emi_fname] = load_baked_img(search_dirs, emi_fname, "sRGB")
            emissive_img = loaded_cache[emi_fname]
        else:
            emissive_img = None

        lit_stats = analyze_image_stats(lit_img, img_stats_cache) if lit_img else None
        emi_stats = (
            analyze_image_stats(emissive_img, img_stats_cache) if emissive_img else None
        )

        # 过滤 step4 在 uv_cache 未命中时返回的假白默认值 (1.0, 1.0, 1.0)
        uv_rgb_raw = info.get("uv_rgb")
        uv_rgb = None
        if (
            st["faces"] > 0
            and isinstance(uv_rgb_raw, (list, tuple))
            and len(uv_rgb_raw) == 3
        ):
            cand_uv = _clamp_rgb(uv_rgb_raw)
            is_fake_default = (
                min(cand_uv) >= 0.999
                and lit_stats is not None
                and lit_stats["p90_luma"] < 0.88
            )
            if not is_fake_default:
                uv_rgb = cand_uv

        if uv_rgb is not None:
            mat_luma = _rgb_luma(uv_rgb)
        elif lit_stats is not None:
            mat_luma = lit_stats["p50_luma"]
        else:
            mat_luma = None

        uv_mean_a = float(info.get("uv_mean_a", 1.0))
        is_mmd_hidden = (mat_alpha <= 0.001) and not is_blush and role != "fx_overlay"
        # 仅当无真实可见底图（或叠加壳层本身全透/全黑）时才视作废加色壳层，避免误杀 sph=2 的正常材质
        has_visible_base = (
            lit_img is not None
            and (mat_luma is None or mat_luma >= 0.04)
            and not (is_plus and uv_mean_a < 0.05)
        )
        is_black_add_shell = (
            sphere_type == "2"
            and sphere_img is not None
            and max(diffuse_rgb) <= 0.05
            and max(ambient_rgb) <= 0.05
            and not has_visible_base
            and not (role in ("eye", "fx_overlay") and orig_img is not None)
        )
        is_no_tex_plus_spa = is_plus and (orig_img is None)
        hide_overlay = (
            is_dead_spa or is_mmd_hidden or is_black_add_shell or is_no_tex_plus_spa
        )

        if (
            not hide_overlay
            and st["faces"] > 0
            and lit_img is not None
            and mat_luma is not None
        ):
            if shading_role in ("face", "skin") and not is_blush:
                skin_lumas.append(mat_luma)
            elif (
                not is_plus
                and not is_sclera
                and role not in ("lash_brow", "fx_overlay", "mouth_inner")
                and 0.06 <= mat_luma <= 0.96
            ):
                ref_lumas.append(mat_luma)

        prepared.append(
            {
                "mat": mat,
                "st": st,
                "orig_nodes_desc": orig_nodes_desc,
                "orig_overlap": orig_overlap,
                "wiring": wiring,
                "orig_img_name": orig_img_name,
                "sphere_type": sphere_type,
                "sphere_img": sphere_img,
                "sph_img_name": sph_img_name,
                "diffuse_rgb": diffuse_rgb,
                "ambient_rgb": ambient_rgb,
                "mat_alpha": mat_alpha,
                "is_double_sided": is_double_sided,
                "orig_blend": orig_blend,
                "role": role,
                "shading_role": shading_role,
                "info": info,
                "is_plus": is_plus,
                "is_sclera": is_sclera,
                "is_accessory": is_accessory,
                "is_blush": is_blush,
                "hide_overlay": hide_overlay,
                "lit_img": lit_img,
                "lit_stats": lit_stats,
                "emissive_img": emissive_img,
                "emi_stats": emi_stats,
                "uv_rgb": uv_rgb,
                "mat_luma": mat_luma,
            }
        )

    exposure_profile = compute_global_exposure_profile(skin_lumas, ref_lumas)
    skin_str = (
        f"{exposure_profile['skin_med']:.2f}"
        if exposure_profile["skin_med"] is not None
        else "N/A"
    )
    ref_str = (
        f"{exposure_profile['ref_med']:.2f}"
        if exposure_profile["ref_med"] is not None
        else "N/A"
    )
    print(
        f"   ⚖️ [自适应曝光] 模式={exposure_profile['mode']} | "
        f"adj={exposure_profile['exposure_adj']:+.2f} | "
        f"skin_med={skin_str}, ref_med={ref_str} | "
        f"shift_bias={exposure_profile['shift_bias']:+.2f}, gi_bias={exposure_profile['gi_bias']:+.2f}, "
        f"emi_scale={exposure_profile['emi_scale']:.2f}"
    )

    # Pass 2: 根据全局曝光基线 + 单材质像素统计绑定 MToon 1.0
    converted = 0
    total = len(prepared)

    for rec in prepared:
        mat = rec["mat"]
        st = rec["st"]
        wiring = rec["wiring"]
        orig_img_name = rec["orig_img_name"]
        sphere_type = rec["sphere_type"]
        sphere_img = rec["sphere_img"]
        sph_img_name = rec["sph_img_name"]
        diffuse_rgb = rec["diffuse_rgb"]
        ambient_rgb = rec["ambient_rgb"]
        mat_alpha = rec["mat_alpha"]
        is_double_sided = rec["is_double_sided"]
        orig_blend = rec["orig_blend"]
        role = rec["role"]
        shading_role = rec["shading_role"]
        info = rec["info"]
        is_plus = rec["is_plus"]
        is_sclera = rec["is_sclera"]
        is_accessory = rec["is_accessory"]
        is_blush = rec["is_blush"]
        hide_overlay = rec["hide_overlay"]
        lit_img = rec["lit_img"]
        lit_stats = rec["lit_stats"]
        emissive_img = rec["emissive_img"]
        emi_stats = rec["emi_stats"]
        uv_rgb = rec["uv_rgb"]
        mat_luma = rec["mat_luma"]
        orig_overlap = rec["orig_overlap"]
        orig_nodes_desc = rec["orig_nodes_desc"]

        if (
            not hide_overlay
            and is_blush
            and info.get("has_alpha", False)
            and mat_alpha <= 0.05
        ):
            eff_alpha = 1.0
        else:
            eff_alpha = 0.0 if hide_overlay else mat_alpha

        ext = getattr(mat, "vrm_addon_extension", None)
        if ext is None or not hasattr(ext, "mtoon1"):
            print(f"   ⚠️ 材质 [{mat.name}] 未找到 vrm_addon_extension.mtoon1")
            continue

        mat.use_nodes = True
        gltf = ext.mtoon1
        if gltf.enabled and mat.node_tree and mat.node_tree.nodes.get("mmd_shader"):
            gltf.enabled = False
        gltf.enabled = True

        final_double_sided = is_double_sided_material(mat.name, role, is_double_sided)
        gltf.double_sided = final_double_sided
        if hasattr(mat, "use_backface_culling"):
            mat.use_backface_culling = not final_double_sided

        if hide_overlay:
            gltf.pbr_metallic_roughness.base_color_factor = (0.0, 0.0, 0.0, 0.0)
            gltf.pbr_metallic_roughness.base_color_texture.index.source = None
            bc_tag = "hidden"
        else:
            bc_factor, bc_tag = resolve_smart_base_color_factor(
                lit_img=lit_img,
                lit_stats=lit_stats,
                uv_rgb=uv_rgb,
                diffuse_rgb=diffuse_rgb,
                ambient_rgb=ambient_rgb,
                role=role,
                eff_alpha=eff_alpha,
                is_sclera=is_sclera,
                exposure_adj=exposure_profile["exposure_adj"],
            )
            gltf.pbr_metallic_roughness.base_color_factor = bc_factor
            if lit_img:
                _ensure_image_loaded_and_packed(lit_img)
                gltf.pbr_metallic_roughness.base_color_texture.index.source = lit_img
            else:
                gltf.pbr_metallic_roughness.base_color_texture.index.source = None

        if not hide_overlay and emissive_img is not None:
            emi_use, emi_factor, emi_tag = resolve_smart_emissive(
                emissive_img=emissive_img,
                emi_stats=emi_stats,
                lit_stats=lit_stats,
                role=role,
                exposure_profile=exposure_profile,
                emi_source=info.get("emi_source"),
            )
            if emi_use is not None:
                _ensure_image_loaded_and_packed(emi_use)
                gltf.emissive_texture.index.source = emi_use
                gltf.emissive_factor = emi_factor
            else:
                gltf.emissive_texture.index.source = None
                gltf.emissive_factor = (0.0, 0.0, 0.0)
        else:
            gltf.emissive_texture.index.source = None
            gltf.emissive_factor = (0.0, 0.0, 0.0)
            emi_tag = "none"

        suggested_alpha = info.get("alpha_mode", "OPAQUE")
        uv_min_a = info.get("uv_min_a", 1.0)
        uv_mean_a = info.get("uv_mean_a", 1.0)
        uv_semi = info.get("uv_semi", 0.0)
        uv_has_alpha = bool(info.get("has_alpha", False)) and (uv_min_a < 0.98)

        if hide_overlay:
            gltf.alpha_mode = "MASK"
            gltf.alpha_cutoff = 0.5
        elif is_sclera and eff_alpha >= 0.99 and uv_mean_a >= 0.95 and uv_semi <= 0.35:
            gltf.alpha_mode = "OPAQUE"
        elif (
            eff_alpha < 0.99
            or is_blush
            or (suggested_alpha == "BLEND" and uv_has_alpha)
            or (wiring["uses_transparent_bsdf"] and uv_has_alpha)
        ):
            gltf.alpha_mode = "BLEND"
        elif (role in ("lash_brow", "cutout_cloth") or is_accessory) and (
            suggested_alpha == "MASK" and uv_has_alpha
        ):
            gltf.alpha_mode = "MASK"
            gltf.alpha_cutoff = 0.5
        elif suggested_alpha == "MASK" and uv_has_alpha:
            gltf.alpha_mode = "MASK"
            gltf.alpha_cutoff = 0.5
        else:
            gltf.alpha_mode = "OPAQUE"

        mtoon = gltf.extensions.vrmc_materials_mtoon
        is_shining_add = (
            (sphere_type == "2" and sphere_img is not None)
            or wiring["uses_additive_shader"]
        ) and not hide_overlay
        is_ultra_transparent_plus = is_plus and (uv_mean_a < 0.05)

        if gltf.alpha_mode == "BLEND":
            mtoon.transparent_with_z_write = (
                not hide_overlay
                and not is_blush
                and not is_ultra_transparent_plus
                and role not in ("fx_overlay", "eye")
                and eff_alpha > 0.05
            )
            eye_comb = f"{mat.name} {orig_img_name}".lower()
            if mtoon.transparent_with_z_write:
                if is_accessory or role in ("cutout_cloth", "lash_brow"):
                    mtoon.render_queue_offset_number = 3
                elif is_shining_add or is_plus:
                    mtoon.render_queue_offset_number = 2
                else:
                    mtoon.render_queue_offset_number = 1
            else:
                if role == "fx_overlay" or is_blush:
                    mtoon.render_queue_offset_number = 0
                elif role == "eye" and any(k in eye_comb for k in ("目2", "eye2")):
                    mtoon.render_queue_offset_number = -1
                elif role == "eye" and any(
                    k in eye_comb for k in ("瞳", "iris", "hitomi")
                ):
                    mtoon.render_queue_offset_number = -2
                else:
                    mtoon.render_queue_offset_number = -3
        else:
            mtoon.transparent_with_z_write = False
            mtoon.render_queue_offset_number = 0

        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = (
                "BLENDED" if gltf.alpha_mode == "BLEND" else "DITHERED"
            )
        if gltf.alpha_mode == "BLEND" and not mtoon.transparent_with_z_write:
            if hasattr(mat, "use_transparency_overlap"):
                mat.use_transparency_overlap = True
            if hasattr(mat, "show_transparent_back"):
                mat.show_transparent_back = True

        shade_rgb, sh_shift, sh_toony, sh_gi = resolve_smart_mtoon_shading(
            shading_role=shading_role,
            is_sclera=is_sclera,
            is_shining_add=is_shining_add,
            mat_luma=mat_luma,
            exposure_profile=exposure_profile,
        )

        if hide_overlay:
            mtoon.shade_multiply_texture.index.source = None
            mtoon.shade_color_factor = (0.0, 0.0, 0.0)
        elif lit_img:
            mtoon.shade_multiply_texture.index.source = lit_img
            mtoon.shade_color_factor = shade_rgb
        else:
            ur, ug, ub = resolve_untextured_color(diffuse_rgb, ambient_rgb, role)
            mtoon.shade_multiply_texture.index.source = None
            mtoon.shade_color_factor = (
                _clamp(ur * shade_rgb[0], 0.0, 1.0),
                _clamp(ug * shade_rgb[1], 0.0, 1.0),
                _clamp(ub * shade_rgb[2], 0.0, 1.0),
            )

        mtoon.shading_shift_factor = sh_shift
        mtoon.shading_toony_factor = sh_toony
        mtoon.gi_equalization_factor = sh_gi
        mtoon.outline_width_mode = "none"
        if mat.node_tree:
            mat.node_tree.update_tag()

        bcf = gltf.pbr_metallic_roughness.base_color_factor
        luma_str = f"{mat_luma:.2f}" if mat_luma is not None else "N/A"
        print(
            f"   🎨 [MMD诊断] {mat.name}({role}) | img={orig_img_name or 'None'}, sph={sphere_type}({sph_img_name}), hide={hide_overlay}(a={mat_alpha:.2f}) | "
            f"luma={luma_str}, bc=({bcf[0]:.2f},{bcf[1]:.2f},{bcf[2]:.2f})[{bc_tag}], emi={emi_tag} | "
            f"sh=(s={sh_shift:+.2f},t={sh_toony:.2f},g={sh_gi:.2f},sc=({shade_rgb[0]:.2f},{shade_rgb[1]:.2f},{shade_rgb[2]:.2f})) | "
            f"orig_b={orig_blend}, mmd_ds={is_double_sided}, acc={is_accessory}, sclera={is_sclera}, add={is_shining_add} | "
            f"uv_A=[{uv_min_a:.2f}..{uv_mean_a:.2f}], semi={uv_semi:.2f}, faces={st['faces']}, flips={st['flips']} -> "
            f"{gltf.alpha_mode}(z={mtoon.transparent_with_z_write}, q={mtoon.render_queue_offset_number})"
        )
        if role in ("eye", "fx_overlay") or is_sclera:
            px_stat = inspect_img_alpha_stats(lit_img, img_stats_cache)
            print(
                f"      👁️ [眼部深检] {mat.name} | orig_overlap={orig_overlap} | baked_px=({px_stat}) | "
                f"y=[{st['min_y']:.5f}..{st['max_y']:.5f}] avg={st['avg_y']:.5f} | {orig_nodes_desc}"
            )
        converted += 1

    for img in list(bpy.data.images):
        if not img.has_data or img.size[0] <= 0 or img.size[1] <= 0:
            try:
                bpy.data.images.remove(img, do_unlink=True)
            except Exception:
                pass

    try:
        bpy.ops.outliner.orphans_purge(
            do_local_ids=True, do_linked_ids=True, do_recursive=True
        )
    except Exception:
        pass
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)

    print(f"✅ [步骤 5] MToon 1.0 材质转换完成：{converted}/{total} 个材质。")
