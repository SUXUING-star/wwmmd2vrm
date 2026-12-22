# --- START OF FILE step5_mtoon_materials.py ---

import json
import os

import bpy
import numpy as np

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
    dr, dg, db = diffuse_rgb
    ar, ag, ab = ambient_rgb
    if max(dr, dg, db) <= 0.02:
        if max(ar, ag, ab) <= 0.05 or role in ("lash_brow",):
            return (dr, dg, db)
        return (min(1.0, ar), min(1.0, ag), min(1.0, ab))

    return (
        min(1.0, dr + ar * 0.5),
        min(1.0, dg + ag * 0.5),
        min(1.0, db + ab * 0.5),
    )


def get_shade_tint_tuple(shading_role):
    if shading_role in ("face", "skin"):
        return (0.92, 0.76, 0.74)
    if shading_role in ("eye", "fx_overlay"):
        return (0.95, 0.94, 0.97)
    if shading_role == "hair":
        return (0.80, 0.78, 0.85)
    if shading_role == "metal":
        return (0.76, 0.78, 0.85)
    if shading_role == "mouth_inner":
        return (0.86, 0.75, 0.75)
    return (0.80, 0.78, 0.85)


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


def inspect_img_alpha_stats(img):
    if not img or not img.has_data or img.size[0] <= 0 or img.size[1] <= 0:
        return "no_data"
    try:
        arr = np.array(img.pixels[:], dtype=np.float32).reshape((-1, 4))
        a = arr[:, 3]
        return f"maxA={float(np.max(a)):.2f}, pct(A>0.1)={float(np.mean(a > 0.1)) * 100:.1f}%"
    except Exception:
        return "err"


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


def run(texture_dir=None):
    print(">>> [步骤 5] 根据 MMD 真实节点接线绑定 VRM MToon 1.0 材质...")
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
    converted = 0
    total = 0
    loaded_cache = {}

    for mat in bpy.data.materials:
        if not mat or getattr(mat, "users", 0) == 0:
            continue
        if getattr(mat, "is_grease_pencil", False):
            continue
        total += 1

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
        is_dead_spa = bool(info.get("is_dead_spa_overlay", False))
        is_plus = is_plus_overlay_material(mat.name, orig_img_name)
        is_sclera = is_sclera_material(mat.name, orig_img_name)
        is_accessory = any(
            kw in f"{mat.name} {orig_img_name}".lower()
            for kw in ACCESSORY_OVERLAY_KEYWORDS
        )

        is_blush = is_cosmetic_blush_overlay(mat.name, orig_img_name)
        is_mmd_hidden = (mat_alpha <= 0.001) and not is_blush and role != "fx_overlay"
        is_black_add_shell = (
            sphere_type == "2"
            and sphere_img is not None
            and max(diffuse_rgb) <= 0.05
            and max(ambient_rgb) <= 0.05
            and not (role in ("eye", "fx_overlay") and orig_img is not None)
        )
        is_no_tex_plus_spa = is_plus and (orig_img is None)
        hide_overlay = (
            is_dead_spa or is_mmd_hidden or is_black_add_shell or is_no_tex_plus_spa
        )

        if (
            not hide_overlay
            and is_blush
            and info.get("has_alpha", False)
            and mat_alpha <= 0.05
        ):
            eff_alpha = 1.0
        else:
            eff_alpha = 0.0 if hide_overlay else mat_alpha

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
                lit_img = orig_img

        emi_fname = info.get("emissive")
        if emi_fname:
            if emi_fname not in loaded_cache:
                loaded_cache[emi_fname] = load_baked_img(search_dirs, emi_fname, "sRGB")
            emissive_img = loaded_cache[emi_fname]
        else:
            emissive_img = None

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
        elif lit_img:
            _ensure_image_loaded_and_packed(lit_img)
            if (
                role in ("face", "skin", "eye", "mouth_inner")
                or max(diffuse_rgb) > 0.05
            ):
                gltf.pbr_metallic_roughness.base_color_factor = (
                    1.0,
                    1.0,
                    1.0,
                    eff_alpha,
                )
            else:
                ur, ug, ub = resolve_untextured_color(diffuse_rgb, ambient_rgb, role)
                factor = 1.0 if max(ur, ug, ub) <= 0.05 else max(ur, ug, ub)
                gltf.pbr_metallic_roughness.base_color_factor = (
                    factor,
                    factor,
                    factor,
                    eff_alpha,
                )
            gltf.pbr_metallic_roughness.base_color_texture.index.source = lit_img
        else:
            ur, ug, ub = resolve_untextured_color(diffuse_rgb, ambient_rgb, role)
            gltf.pbr_metallic_roughness.base_color_factor = (ur, ug, ub, eff_alpha)
            gltf.pbr_metallic_roughness.base_color_texture.index.source = None

        if emissive_img and not hide_overlay:
            _ensure_image_loaded_and_packed(emissive_img)
            gltf.emissive_texture.index.source = emissive_img
            gltf.emissive_factor = (1.0, 1.0, 1.0)
        else:
            gltf.emissive_texture.index.source = None
            gltf.emissive_factor = (0.0, 0.0, 0.0)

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
        # 必须存在真实球面贴图或显式 Add Shader 才视作加色高光，杜绝 sph=2(None) 冲淡所有材质阴影色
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

        tint = get_shade_tint_tuple(shading_role)
        if hide_overlay:
            mtoon.shade_multiply_texture.index.source = None
            mtoon.shade_color_factor = (0.0, 0.0, 0.0)
        elif lit_img:
            mtoon.shade_multiply_texture.index.source = lit_img
            mtoon.shade_color_factor = (0.94, 0.92, 0.92) if is_shining_add else tint
        else:
            ur, ug, ub = resolve_untextured_color(diffuse_rgb, ambient_rgb, role)
            mtoon.shade_multiply_texture.index.source = None
            mtoon.shade_color_factor = (ur * tint[0], ug * tint[1], ub * tint[2])

        if is_sclera and not hide_overlay:
            mtoon.shade_color_factor = (0.98, 0.98, 0.99)
            mtoon.shading_shift_factor = 1.0
            mtoon.shading_toony_factor = 0.90
            mtoon.gi_equalization_factor = 1.0
        elif shading_role in ("face", "skin"):
            mtoon.shading_shift_factor = 0.12
            mtoon.shading_toony_factor = 0.22
            mtoon.gi_equalization_factor = 0.90
        elif shading_role in ("eye", "fx_overlay"):
            mtoon.shading_shift_factor = 0.0
            mtoon.shading_toony_factor = 0.15
            mtoon.gi_equalization_factor = 0.95
        elif shading_role == "hair":
            mtoon.shading_shift_factor = 0.0
            mtoon.shading_toony_factor = 0.55
            mtoon.gi_equalization_factor = 0.75
        elif shading_role == "metal" or is_shining_add:
            mtoon.shading_shift_factor = 0.0
            mtoon.shading_toony_factor = 0.60
            mtoon.gi_equalization_factor = 0.70
        else:
            mtoon.shading_shift_factor = 0.05
            mtoon.shading_toony_factor = 0.38
            mtoon.gi_equalization_factor = 0.80

        mtoon.outline_width_mode = "none"
        if mat.node_tree:
            mat.node_tree.update_tag()

        st = mesh_stats.get(
            mat.name,
            {
                "faces": 0,
                "flips": 0,
                "uvs": [],
                "avg_y": 0.0,
                "avg_ny": 0.0,
                "min_y": 0.0,
                "max_y": 0.0,
                "min_ny": 0.0,
                "max_ny": 0.0,
            },
        )
        print(
            f"   🎨 [MMD诊断] {mat.name}({role}) | img={orig_img_name or 'None'}, sph={sphere_type}({sph_img_name}), hide={hide_overlay}(a={mat_alpha:.2f}) | "
            f"diff=({diffuse_rgb[0]:.2f},{diffuse_rgb[1]:.2f},{diffuse_rgb[2]:.2f}), amb=({ambient_rgb[0]:.2f},{ambient_rgb[1]:.2f},{ambient_rgb[2]:.2f}) | "
            f"orig_b={orig_blend}, mmd_ds={is_double_sided}, acc={is_accessory}, sclera={is_sclera}, add={is_shining_add} | "
            f"uv_RGB={info.get('uv_rgb')}, uv_A=[{info.get('uv_min_a', 1):.2f}..{info.get('uv_mean_a', 1):.2f}], semi={uv_semi:.2f} | "
            f"faces={st['faces']}, flips={st['flips']}, uvs={st['uvs']} -> {gltf.alpha_mode}(z={mtoon.transparent_with_z_write}, q={mtoon.render_queue_offset_number})"
        )
        if role in ("eye", "fx_overlay") or is_sclera:
            px_stat = inspect_img_alpha_stats(lit_img)
            print(
                f"      👁️ [眼部深检] {mat.name} | sh=({mtoon.shading_shift_factor:.2f},{mtoon.shading_toony_factor:.2f},{mtoon.gi_equalization_factor:.2f}) | "
                f"orig_overlap={orig_overlap} | baked_px=({px_stat}) | "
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
