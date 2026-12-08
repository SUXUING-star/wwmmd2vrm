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
)


def build_vrm1_spring_bones(
    armature_obj, snapshot_data, rename_map=None, overwrite=True
):
    """VRM 1.0 SpringBone 构建器"""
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

    # 1. 整理快照链（100% 忠实保留原作者骨骼链拓扑）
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

    # 2. 补全末端朝向 Tip（无变形权重，不影响模型）
    tip_map = ensure_spring_tip_bones(armature_obj, pre_chains)
    bones = armature_obj.data.bones
    for ch in pre_chains:
        last_b = ch["joints"][-1]["bone"]
        if last_b in tip_map:
            ch["joints"].append({"bone": tip_map[last_b]})

    valid_chains = [ch for ch in pre_chains if len(ch["joints"]) >= 2]

    # 3. 构建网格拟合碰撞体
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
        # 跳过重叠大球
        if sp["region"] == "thigh_bulge":
            continue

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

    # 4. 写入 springs[]
    t_solve_start = time.perf_counter()
    arm_mat = armature_obj.matrix_world

    cat_counts = {}
    created_springs = 0
    total_joints = 0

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

        solved_res = solve_chain_spring_params(cat, seg_lens_chain)
        solved_params = solved_res[0] if isinstance(solved_res, tuple) else solved_res

        is_skirt = cat in ("front_skirt", "side_skirt", "skirt")
        joint_param_list = []
        for idx_j in range(len(v_joints)):
            k_i, d_i, g_i = solved_params[idx_j]
            if is_skirt:
                hit_r = 0.018
            elif cat in ("hair", "bangs"):
                hit_r = 0.003
            elif cat == "bust":
                hit_r = 0.005
            elif cat == "sleeve":
                hit_r = 0.015
            else:
                hit_r = 0.012
            joint_param_list.append((hit_r, k_i, d_i, g_i))

        sp = sb1.springs.add()
        sp_name = f"Spring_{v_joints[0]['bone']}_{ch['idx']}"
        if hasattr(sp, "vrm_name"):
            sp.vrm_name = sp_name
        elif hasattr(sp, "name"):
            sp.name = sp_name

        # ---------------------------------------------------------
        # 强制全部设置为 None ("")！不绑定任何参考骨，完全按参数解算
        # ---------------------------------------------------------
        if hasattr(sp, "center") and hasattr(sp.center, "bone_name"):
            sp.center.bone_name = ""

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

        # ---------------------------------------------------------
        # 碰撞体关联（左右腿分离）
        # ---------------------------------------------------------
        target_tags = []
        first_bone_name = v_joints[0]["bone"]
        root_bone = bones.get(first_bone_name)

        if is_skirt:
            is_left = False
            is_right = False
            b_name_low = first_bone_name.lower()
            if any(k in b_name_low for k in ("_l", "left", "左")):
                is_left = True
            elif any(k in b_name_low for k in ("_r", "right", "右")):
                is_right = True
            elif root_bone:
                if root_bone.head_local.x > 0.02:
                    is_left = True
                elif root_bone.head_local.x < -0.02:
                    is_right = True

            if is_left:
                target_tags.append("UpperLegL")
                target_tags.append("LowerLegL")
            elif is_right:
                target_tags.append("UpperLegR")
                target_tags.append("LowerLegR")
            else:
                target_tags.append("UpperLegL")
                target_tags.append("UpperLegR")

            if "Hips" in spec_by_tag:
                target_tags.append("Hips")

        elif cat == "sleeve":
            target_tags.extend(tags_by_region.get("arms", []))
            target_tags.extend(tags_by_region.get("torso", []))
        elif cat in ("hair", "bangs"):
            target_tags.extend(tags_by_region.get("head", []))
            if cat == "hair" and "UpperChest" in tags_by_region.get("torso", []):
                target_tags.append("UpperChest")
        elif cat == "bust":
            pass
        else:
            target_tags.extend(tags_by_region.get("torso", []))

        sp.collider_groups.clear()
        added_uuids = set()
        for tag in target_tags:
            if tag not in base_cg_by_tag:
                continue
            cg_uuid, cg_name = base_cg_by_tag[tag]
            if cg_uuid not in added_uuids:
                added_uuids.add(cg_uuid)
                ref = sp.collider_groups.add()
                if hasattr(ref, "collider_group_uuid"):
                    ref.collider_group_uuid = cg_uuid
                elif hasattr(ref, "collider_group_name"):
                    ref.collider_group_name = cg_name

        created_springs += 1

    print(
        f"   🧮 [VRM SpringBone 解算完成] 耗时 {time.perf_counter() - t_solve_start:.2f}s | "
        f"springs={created_springs} 条 (center均强制为None, 纯参数解算)"
    )
    return created_springs, col_count
