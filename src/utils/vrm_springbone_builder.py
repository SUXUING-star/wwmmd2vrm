# --- utils/vrm_springbone_builder.py ---

import math
import time

import bpy
from mathutils import Matrix, Vector

from utils.spring_solver import solve_chain_spring_params
from utils.spring_utils import (
    classify_spring_part,
    collect_weighted_bones,
    create_vrm1_collider_entry,
    ensure_uuid,
    get_bound_meshes,
    get_sb1,
    is_ancestor,
    point_segment_distance,
    probe_bone_collider_basis,
    set_enum_ci,
)
from utils.vrm_skirt_rig import (
    build_vrm1_body_colliders,
    ensure_spring_tip_bones,
    rebuild_skirt_rig_to_hip_roots,
)


def _compute_vrm_physics_params(part: str, seg_lens):
    """VRM 1.0 快速跑动高阻尼防甩动参数。"""
    m = len(seg_lens)
    denom = max(1, m - 1)
    chain_density = (float(m) / 2.0) ** 0.45

    if part == "hair":
        base_k, k_min, k_max, base_d, base_g = 0.85, 0.50, 1.30, 0.52, 0.015
    elif part == "bangs":
        base_k, k_min, k_max, base_d, base_g = 1.60, 1.00, 2.20, 0.58, 0.005
    elif part == "bust":
        base_k, k_min, k_max, base_d, base_g = 3.20, 2.20, 4.50, 0.68, 0.000
    elif part == "strap_accessory":
        base_k, k_min, k_max, base_d, base_g = 2.50, 1.60, 3.50, 0.65, 0.000
    elif part in ("front_skirt", "side_skirt", "skirt"):
        base_k, k_min, k_max, base_d, base_g = 1.25, 0.60, 1.80, 0.58, 0.060
    elif part == "sleeve":
        base_k, k_min, k_max, base_d, base_g = 1.10, 0.50, 1.60, 0.55, 0.020
    else:  # other
        base_k, k_min, k_max, base_d, base_g = 1.20, 0.50, 1.80, 0.58, 0.010

    out = []
    for i, l_i in enumerate(seg_lens):
        t = i / denom if m > 1 else 0.0
        k_taper = 1.12 - 0.30 * t
        d_taper = 0.95 + 0.10 * t

        len_factor = max(0.65, min(1.35, (l_i / 0.065) ** 0.35))
        raw_k = base_k * chain_density * len_factor * k_taper

        final_k = max(k_min, min(k_max, raw_k))
        final_d = max(0.40, min(0.75, base_d * d_taper))
        final_g = base_g
        out.append((final_k, final_d, final_g))

    return out + [out[-1]]


def _verify_skirt_leg_lift_response(
    bones, arm_mat, avg_arm_scale, body_specs, built_spring_data
):
    if "UpperLegL" not in bones:
        return
    leg_piv = arm_mat @ bones["UpperLegL"].head_local
    rot_fwd_75 = Matrix.Rotation(math.radians(-75.0), 4, "X")
    rot_3x3 = rot_fwd_75.to_3x3()

    leg_specs_l = [sp for sp in body_specs if sp["bone"] == "UpperLegL"]
    rot_cols = []
    for sp in leg_specs_l:
        pa_r = leg_piv + (rot_fwd_75 @ (sp["p_a"] - leg_piv))
        pb_r = leg_piv + (rot_fwd_75 @ (sp["p_b"] - leg_piv))
        rot_cols.append((sp["is_cap"], pa_r, pb_r, sp["r_world"]))

    dt = 1.0 / 60.0
    lifted_results = []
    front_diag = []

    for ch, joint_params in built_spring_data:
        cat = ch["part"]
        if cat not in ("front_skirt", "side_skirt", "skirt"):
            continue
        rb = bones[ch["joints"][0]["bone"]]
        p_name = rb.parent.name if rb.parent else "None"
        front_diag.append(f"{cat}:{rb.name}(p={p_name})")

        pts_rest = [arm_mat @ bones[j["bone"]].head_local for j in ch["joints"]]
        m = len(pts_rest) - 1
        if m < 1:
            continue

        seg_lens = [(pts_rest[i + 1] - pts_rest[i]).length for i in range(m)]
        rest_dirs_base = [
            (pts_rest[i + 1] - pts_rest[i]).normalized()
            if (pts_rest[i + 1] - pts_rest[i]).length > 1e-6
            else Vector((0.0, 0.0, -1.0))
            for i in range(m)
        ]

        follow_leg_l = p_name == "UpperLegL"
        root_pos = (
            leg_piv + (rot_fwd_75 @ (pts_rest[0] - leg_piv))
            if follow_leg_l
            else pts_rest[0].copy()
        )
        target_rest_dirs = [
            (rot_3x3 @ d) if follow_leg_l else d.copy() for d in rest_dirs_base
        ]

        curr_t = [p.copy() for p in pts_rest[1:]]
        prev_t = [p.copy() for p in pts_rest[1:]]
        grav_dir = Vector((0.0, 0.0, -1.0))

        for _ in range(30):
            h = root_pos.copy()
            for i in range(m):
                hit_r, k_i, d_i, g_i = joint_params[i]
                l_i = seg_lens[i]
                local_rest = target_rest_dirs[i]
                if i > 0:
                    q = target_rest_dirs[i - 1].rotation_difference(
                        (
                            curr_t[i - 1] - (root_pos if i == 1 else curr_t[i - 2])
                        ).normalized()
                    )
                    local_rest = q @ target_rest_dirs[i]
                nxt = (
                    curr_t[i]
                    + (curr_t[i] - prev_t[i]) * (1.0 - d_i)
                    + local_rest * (k_i * dt)
                    + grav_dir * (g_i * dt)
                )
                nxt = h + (nxt - h).normalized() * l_i
                hit_r_w = hit_r * avg_arm_scale
                for is_cap, pa_r, pb_r, r_c in rot_cols:
                    if is_cap:
                        ab = pb_r - pa_r
                        t = max(
                            0.0,
                            min(
                                1.0,
                                (nxt - pa_r).dot(ab) / max(1e-10, ab.length_squared),
                            ),
                        )
                        closest = pa_r + ab * t
                    else:
                        closest = pa_r
                    diff = nxt - closest
                    dist = diff.length
                    min_d = r_c + hit_r_w
                    if dist < min_d and dist > 1e-7:
                        nxt = closest + (diff / dist) * min_d
                        nxt = h + (nxt - h).normalized() * l_i
                prev_t[i] = curr_t[i]
                curr_t[i] = nxt
                h = nxt

        v_rest = (pts_rest[-1] - pts_rest[0]).normalized()
        v_sim = (curr_t[-1] - root_pos).normalized()
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, v_rest.dot(v_sim)))))
        lifted_results.append(f"{rb.name}({ang_deg:.1f}°)")

    print(f"   🔎 [裙骨父级映射] {' | '.join(front_diag)}")
    print(f"   🦵 [75°前抬左腿 VRM 1.0 原生随动实测] {', '.join(lifted_results)}")


def build_vrm1_spring_bones(
    armature_obj, snapshot_data, rename_map=None, overwrite=True
):
    """VRM 1.0 SpringBone 独立构建器。"""
    ext = getattr(armature_obj.data, "vrm_addon_extension", None)
    if not ext or not hasattr(ext, "spring_bone1"):
        return 0, 0

    rename_map = rename_map or {}
    bones = armature_obj.data.bones
    ext.spec_version = "1.0"
    sb1 = get_sb1(armature_obj)
    if overwrite:
        sb1.springs.clear()
        sb1.collider_groups.clear()
        sb1.colliders.clear()

    try:
        bpy.context.view_layer.objects.active = armature_obj
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass

    def resolve_bone(bname):
        return rename_map.get(bname, bname)

    bound_meshes = get_bound_meshes(armature_obj)

    # 1. 整理快照链
    pre_chains = []
    dropped_zero_joints = 0
    for idx, sp_spec in enumerate(snapshot_data.get("springs", [])):
        valid_joints = []
        seen_b = set()
        for j_spec in sp_spec.get("joints", []):
            bname = resolve_bone(j_spec["bone"])
            if bname not in bones or bname in seen_b:
                continue
            if valid_joints:
                prev_b = bones[valid_joints[-1]["bone"]]
                curr_b = bones[bname]
                if (curr_b.head_local - prev_b.head_local).length < 0.005:
                    dropped_zero_joints += 1
                    continue
            seen_b.add(bname)
            valid_joints.append({"bone": bname})

        if not valid_joints:
            continue
        pre_chains.append(
            {
                "idx": idx,
                "part": sp_spec.get("part")
                or classify_spring_part(valid_joints[0]["bone"]),
                "joints": valid_joints,
            }
        )

    # 2. 裙骨重塑
    pre_chains = rebuild_skirt_rig_to_hip_roots(armature_obj, pre_chains, bound_meshes)

    # 3. 补全末端 Tip 骨
    tip_map = ensure_spring_tip_bones(armature_obj, pre_chains)
    bones = armature_obj.data.bones
    for ch in pre_chains:
        last_b = ch["joints"][-1]["bone"]
        if last_b in tip_map:
            ch["joints"].append({"bone": tip_map[last_b]})

    valid_chains = [ch for ch in pre_chains if len(ch["joints"]) >= 2]
    if tip_map:
        print(f"   🌱 [SpringBone Tip 补全] 为 {len(tip_map)} 条链末端新增 AuxTip 骨")

    weighted_map = collect_weighted_bones(armature_obj)
    skirt_diag = [
        f"{ch['part']}:{ch['joints'][0]['bone']}({weighted_map.get(ch['joints'][0]['bone'], 0)}v)"
        for ch in valid_chains
        if ch["part"] in ("front_skirt", "side_skirt", "skirt")
    ]
    if skirt_diag:
        print(f"   🧵 [大腿根裙骨权重] {', '.join(skirt_diag)}")

    # 4. 构建网格拟合碰撞体
    body_specs, avg_arm_scale = build_vrm1_body_colliders(armature_obj, bound_meshes)
    basis_cache = {}
    col_count = 0

    def instantiate_collider(bname, is_cap, p_a_w, p_b_w, r_arm):
        nonlocal col_count
        col = create_vrm1_collider_entry(armature_obj, bname)
        o0, basis_inv = probe_bone_collider_basis(
            col, armature_obj, bname, is_cap, basis_cache
        )
        off_a = basis_inv @ (p_a_w - o0)
        if is_cap:
            off_b = basis_inv @ (p_b_w - o0)
            set_enum_ci(col, "shape_type", "Capsule")
            col.shape.capsule.offset = (float(off_a.x), float(off_a.y), float(off_a.z))
            col.shape.capsule.tail = (float(off_b.x), float(off_b.y), float(off_b.z))
            col.shape.capsule.radius = r_arm
        else:
            set_enum_ci(col, "shape_type", "Sphere")
            col.shape.sphere.offset = (float(off_a.x), float(off_a.y), float(off_a.z))
            col.shape.sphere.radius = r_arm
        col_count += 1
        return ensure_uuid(col), getattr(col, "name", "")

    sb1 = get_sb1(armature_obj)
    base_cg_by_tag = {}
    spec_by_tag = {}
    tags_by_region = {}

    for sp in body_specs:
        tag = sp["tag"]
        bname = sp["bone"]
        c_uuid, c_name = instantiate_collider(
            bname, sp["is_cap"], sp["p_a"], sp["p_b"], sp["r_arm"]
        )
        cg = sb1.collider_groups.add()
        cg_uuid = ensure_uuid(cg)
        cg_name = f"VRM_Col_{tag}"
        if hasattr(cg, "vrm_name"):
            cg.vrm_name = cg_name
        elif hasattr(cg, "name"):
            cg.name = cg_name
        ref = cg.colliders.add()
        if hasattr(ref, "collider_uuid"):
            ref.collider_uuid = c_uuid
        elif hasattr(ref, "collider_name"):
            ref.collider_name = c_name

        base_cg_by_tag[tag] = (cg_uuid, cg_name)
        spec_by_tag[tag] = sp
        tags_by_region.setdefault(sp["region"], []).append(tag)

    fitted_cache = {}
    fitted_leg_cnt = 0
    skipped_static_cnt = 0
    rest_penetration_warnings = 0

    def get_safe_cg_for_chain(tag, moving_pts, cat):
        nonlocal fitted_leg_cnt, skipped_static_cnt, rest_penetration_warnings
        sp = spec_by_tag[tag]
        bname = sp["bone"]
        reg = sp["region"]
        is_leg = reg in ("upper_leg", "lower_leg")
        is_bulge = reg == "thigh_bulge"

        safe_gap_w = 0.004 if cat == "side_skirt" else 0.002
        min_clear_r_w = sp["r_world"]
        need_adjust = False
        for pt_w, j_hit_r in moving_pts:
            d_w = (
                point_segment_distance(pt_w, sp["p_a"], sp["p_b"])
                if sp["is_cap"]
                else (pt_w - sp["p_a"]).length
            )
            if d_w < sp["r_world"] + j_hit_r + safe_gap_w:
                need_adjust = True
            min_clear_r_w = min(min_clear_r_w, d_w - j_hit_r - safe_gap_w)

        if not need_adjust:
            return base_cg_by_tag[tag]

        if is_bulge or is_leg:
            min_r = 0.044 if reg == "upper_leg" else (0.048 if is_bulge else 0.036)
            best_r_arm = max(
                min_r,
                min(
                    sp["r_arm"],
                    math.floor((min_clear_r_w / avg_arm_scale) / 0.003) * 0.003,
                ),
            )
            for pt_w, j_hit_r in moving_pts:
                d_w = (
                    point_segment_distance(pt_w, sp["p_a"], sp["p_b"])
                    if sp["is_cap"]
                    else (pt_w - sp["p_a"]).length
                )
                if d_w < best_r_arm * avg_arm_scale + j_hit_r - 0.003:
                    rest_penetration_warnings += 1
                    break
            key = (tag, round(best_r_arm, 3))
            if key in fitted_cache:
                return fitted_cache[key]
            c_uuid, c_name = instantiate_collider(
                bname, sp["is_cap"], sp["p_a"], sp["p_b"], best_r_arm
            )
            fitted_leg_cnt += 1
            cg = sb1.collider_groups.add()
            cg_uuid = ensure_uuid(cg)
            cg_name = f"VRM_LegFit_{tag}_{len(fitted_cache)}"
            if hasattr(cg, "vrm_name"):
                cg.vrm_name = cg_name
            elif hasattr(cg, "name"):
                cg.name = cg_name
            ref = cg.colliders.add()
            if hasattr(ref, "collider_uuid"):
                ref.collider_uuid = c_uuid
            elif hasattr(ref, "collider_name"):
                ref.collider_name = c_name
            fitted_cache[key] = (cg_uuid, cg_name)
            return fitted_cache[key]

        r_fit_arm = math.floor((min_clear_r_w / avg_arm_scale) / 0.004) * 0.004
        if r_fit_arm < 0.025:
            skipped_static_cnt += 1
            return None
        r_fit_arm = min(sp["r_arm"], r_fit_arm)
        key = (tag, round(r_fit_arm, 3))
        if key in fitted_cache:
            return fitted_cache[key]
        c_uuid, c_name = instantiate_collider(
            bname, sp["is_cap"], sp["p_a"], sp["p_b"], r_fit_arm
        )
        cg = sb1.collider_groups.add()
        cg_uuid = ensure_uuid(cg)
        cg_name = f"VRM_Fit_{tag}_{len(fitted_cache)}"
        if hasattr(cg, "vrm_name"):
            cg.vrm_name = cg_name
        elif hasattr(cg, "name"):
            cg.name = cg_name
        ref = cg.colliders.add()
        if hasattr(ref, "collider_uuid"):
            ref.collider_uuid = c_uuid
        elif hasattr(ref, "collider_name"):
            ref.collider_name = c_name
        fitted_cache[key] = (cg_uuid, cg_name)
        return fitted_cache[key]

    # 5. 写入 springs[]
    t_solve_start = time.perf_counter()
    arm_mat = armature_obj.matrix_world

    cat_counts = {}
    created_springs = 0
    total_joints = 0
    built_spring_data = []

    for ch in valid_chains:
        cat = ch["part"]
        v_joints = ch["joints"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        seg_lens_chain = [
            (
                bones[v_joints[i + 1]["bone"]].head_local
                - bones[v_joints[i]["bone"]].head_local
            ).length
            for i in range(len(v_joints) - 1)
        ]

        solved_params = _compute_vrm_physics_params(cat, seg_lens_chain)

        is_skirt = cat in ("front_skirt", "side_skirt", "skirt")
        joint_param_list = []
        for idx_j in range(len(v_joints)):
            k_i, d_i, g_i = solved_params[idx_j]
            if ch.get("is_hip_skirt"):
                hit_r = 0.022
                if idx_j == 0:
                    k_i = 1.45 if cat == "front_skirt" else 1.25
                    d_i = 0.58
                    g_i = 0.05
                else:
                    k_i = 0.65
                    d_i = 0.55
                    g_i = 0.08
            elif is_skirt:
                hit_r = 0.020 if idx_j == 0 else 0.028
            elif cat in ("hair", "bangs"):
                hit_r = 0.003
            else:
                hit_r = 0.015
            joint_param_list.append((hit_r, k_i, d_i, g_i))

        moving_pts = []
        for idx_j in range(1, len(v_joints)):
            jb = bones[v_joints[idx_j]["bone"]]
            j_hit_r = joint_param_list[idx_j - 1][0] * avg_arm_scale
            moving_pts.append((arm_mat @ jb.head_local, j_hit_r))

        sp = sb1.springs.add()
        sp_name = f"Spring_{v_joints[0]['bone']}_{ch['idx']}"
        if hasattr(sp, "vrm_name"):
            sp.vrm_name = sp_name
        elif hasattr(sp, "name"):
            sp.name = sp_name

        root_bone_obj = bones[v_joints[0]["bone"]]
        valid_center = ""
        if is_skirt and not ch.get("is_hip_skirt"):
            for cand_c in ("Hips", "Pelvis", "Root"):
                if cand_c in bones:
                    valid_center = cand_c
                    break

        if hasattr(sp, "center") and hasattr(sp.center, "bone_name"):
            sp.center.bone_name = valid_center

        sp.joints.clear()
        for idx_j, j_info in enumerate(v_joints):
            j = sp.joints.add()
            if hasattr(j, "node") and hasattr(j.node, "bone_name"):
                j.node.bone_name = j_info["bone"]
            hit_r, k_i, d_i, g_i = joint_param_list[idx_j]
            if hasattr(j, "hit_radius"):
                j.hit_radius = hit_r
            if hasattr(j, "stiffness"):
                j.stiffness = k_i
            if hasattr(j, "drag_force"):
                j.drag_force = d_i
            if hasattr(j, "gravity_power"):
                j.gravity_power = g_i
            if hasattr(j, "gravity_dir"):
                j.gravity_dir = (0.0, 0.0, -1.0)
            total_joints += 1

        target_tags = []
        if is_skirt:
            target_tags.extend(tags_by_region.get("upper_leg", []))
            target_tags.extend(tags_by_region.get("thigh_bulge", []))
            target_tags.extend(tags_by_region.get("lower_leg", []))
            target_tags.extend(tags_by_region.get("hips", []))
        elif cat == "sleeve":
            target_tags.extend(tags_by_region.get("arms", []))
            target_tags.extend(tags_by_region.get("torso", []))
        elif cat == "bangs":
            target_tags.extend(tags_by_region.get("head", []))
        elif cat == "hair":
            target_tags.extend(tags_by_region.get("head", []))
            if "UpperChest" in tags_by_region.get("torso", []):
                target_tags.append("UpperChest")
        elif cat == "bust":
            pass
        else:
            target_tags.extend(tags_by_region.get("torso", []))

        sp.collider_groups.clear()
        added_uuids = set()
        for tag in target_tags:
            if tag not in spec_by_tag:
                continue
            cg_ref = get_safe_cg_for_chain(tag, moving_pts, cat=cat)
            if cg_ref and cg_ref[0] not in added_uuids:
                added_uuids.add(cg_ref[0])
                ref = sp.collider_groups.add()
                if hasattr(ref, "collider_group_uuid"):
                    ref.collider_group_uuid = cg_ref[0]
                elif hasattr(ref, "collider_group_name"):
                    ref.collider_group_name = cg_ref[1]

        built_spring_data.append((ch, joint_param_list))
        created_springs += 1

    _verify_skirt_leg_lift_response(
        bones, arm_mat, avg_arm_scale, body_specs, built_spring_data
    )

    print(
        f"   🧮 [VRM SpringBone 构建] 耗时 {time.perf_counter() - t_solve_start:.2f}s | "
        f"springs={created_springs} 条（joints={total_joints}, 过滤零长={dropped_zero_joints}, 分布={cat_counts}）"
    )
    print(
        f"   🛡️ [VRM 网格碰撞体] 身体/四肢基础={len(base_cg_by_tag)} 组, "
        f"腿部贴合派生={fitted_leg_cnt} 个, 非腿部避让={skipped_static_cnt} 次, "
        f"静止微穿透告警={rest_penetration_warnings} 条 | 总 colliders={col_count}"
    )
    return created_springs, col_count
