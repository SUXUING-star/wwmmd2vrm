import json

import bpy
from mathutils import Vector

from step1_bone_map import is_physics_or_spring_bone
from utils.spring_solver import solve_chain_spring_params
from utils.spring_utils import (
    SNAPSHOT_PROP,
    classify_chain_part_spatial,
    classify_spring_part,
    collect_extra_weighted_bust_chains,
    collect_linear_chains,
    collect_weighted_bones,
    detect_model_forward_axis,
    is_ancestor,
    is_bust_bone_name,
    is_excluded_from_spring,
)

_classify_spring_part = classify_spring_part


def _deduplicate_overlapping_bones(pre_chains):
    """仅剔除已被其他链占用的重叠骨骼，保留挂在胸/衣/裙上的独立饰品旁支链（如 Bone_Piao）。"""
    # 优先保留较长的主链，再保留旁支链，避免同骨被多条 Spring 同时驱动
    ordered = sorted(pre_chains, key=lambda x: (-len(x[2]), x[0]))
    used_bones = set()
    cleaned = []

    for idx, cat, v_bones in ordered:
        fresh = [bn for bn in v_bones if bn not in used_bones]
        if not fresh:
            continue
        used_bones.update(fresh)
        cleaned.append((idx, cat, fresh))

    cleaned.sort(key=lambda x: x[0])
    return cleaned


def _ensure_single_bone_tips(armature_obj, pre_chains):
    """仅为 1 节单骨弹簧链补 1 个末端 AuxTip_（已有 >=2 节的链不乱加骨，防止顶爆 max_bones）。"""
    bones = armature_obj.data.bones
    need_tip_bases = []
    seen = set()

    for _, _, v_bones in pre_chains:
        if len(v_bones) != 1:
            continue
        last_name = v_bones[0]
        if last_name in seen or last_name not in bones:
            continue
        last_b = bones[last_name]
        # 若已有有效直系子骨，直接复用子骨而不新建骨骼
        valid_ch = next(
            (
                ch.name
                for ch in last_b.children
                if (ch.head_local - last_b.head_local).length >= 0.005
            ),
            None,
        )
        if valid_ch:
            v_bones.append(valid_ch)
            continue
        seen.add(last_name)
        need_tip_bases.append(last_name)

    if not need_tip_bases:
        return {}

    prev_active = bpy.context.view_layer.objects.active
    tip_map = {}
    try:
        bpy.context.view_layer.objects.active = armature_obj
        if bpy.context.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        eb = armature_obj.data.edit_bones
        existing = {b.name for b in eb}

        for base_name in need_tip_bases:
            base_eb = eb.get(base_name)
            if not base_eb:
                continue
            tail_vec = base_eb.tail - base_eb.head
            if tail_vec.length >= 0.005:
                dir_u = tail_vec.normalized()
                tip_head = base_eb.tail.copy()
            else:
                dir_u = Vector((0.0, -1.0, 0.0))
                tip_head = base_eb.head + dir_u * 0.04

            tip_tail = tip_head + dir_u * 0.02
            cand = f"AuxTip_{base_name}"
            idx = 1
            while cand in existing:
                cand = f"AuxTip_{base_name}_{idx}"
                idx += 1
            existing.add(cand)

            tip_eb = eb.new(cand)
            tip_eb.head = tip_head
            tip_eb.tail = tip_tail
            tip_eb.parent = base_eb
            tip_eb.use_connect = True
            tip_eb.use_deform = False
            tip_map[base_name] = cand
    finally:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if prev_active and prev_active.name in bpy.data.objects:
            bpy.context.view_layer.objects.active = prev_active

    return tip_map


def build_vrm1_spring_bones(
    armature_obj, snapshot_data, rename_map=None, overwrite=True
):
    """VRM 1.0 SpringBone 构建器（零碰撞体，严格不误删旁支饰品链，不乱生 AuxTip 顶爆骨数）"""
    ext = getattr(armature_obj.data, "vrm_addon_extension", None)
    if not ext or not hasattr(ext, "spring_bone1"):
        return 0, 0

    rename_map = rename_map or {}
    bones = armature_obj.data.bones
    ext.spec_version = "1.0"
    sb1 = ext.spring_bone1

    if overwrite:
        sb1.springs.clear()
        sb1.collider_groups.clear()
        sb1.colliders.clear()

    springs_spec = snapshot_data.get("springs", [])
    if not springs_spec:
        return 0, 0

    # 1. 整理快照链：校验父子血缘并过滤 <5mm 零长关节
    pre_chains = []
    for idx, sp_spec in enumerate(springs_spec):
        valid_bones = []
        seen = set()
        for j in sp_spec.get("joints", []):
            bname = rename_map.get(j.get("bone"), j.get("bone"))
            if not bname or bname not in bones or bname in seen:
                continue
            if valid_bones:
                prev_b = bones[valid_bones[-1]]
                curr_b = bones[bname]
                if not is_ancestor(curr_b, prev_b):
                    continue
                if (curr_b.head_local - prev_b.head_local).length < 0.005:
                    continue
            seen.add(bname)
            valid_bones.append(bname)

        if not valid_bones:
            continue
        cat = sp_spec.get("part") or classify_spring_part(valid_bones[0])
        if any(is_bust_bone_name(b) for b in valid_bones):
            cat = "bust"
        pre_chains.append((idx, cat, valid_bones))

    pre_chains = _deduplicate_overlapping_bones(pre_chains)

    # 2. 仅为单骨链补齐末端节点（已有 >=2 节的链绝不额外加骨）
    tip_map = _ensure_single_bone_tips(armature_obj, pre_chains)
    bones = armature_obj.data.bones
    for _, _, v_bones in pre_chains:
        if len(v_bones) == 1 and v_bones[0] in tip_map:
            v_bones.append(tip_map[v_bones[0]])

    valid_chains = [(idx, cat, vb) for idx, cat, vb in pre_chains if len(vb) >= 2]

    created = 0
    for idx, cat, valid_bones in valid_chains:
        seg_lens = [
            (
                bones[valid_bones[i + 1]].head_local - bones[valid_bones[i]].head_local
            ).length
            for i in range(len(valid_bones) - 1)
        ]

        solved_res = solve_chain_spring_params(cat, seg_lens)
        solved_params = solved_res[0] if isinstance(solved_res, tuple) else solved_res

        sp = sb1.springs.add()
        sp_name = f"Spring_{valid_bones[0]}_{idx}"
        if hasattr(sp, "vrm_name"):
            sp.vrm_name = sp_name
        elif hasattr(sp, "name"):
            sp.name = sp_name

        if hasattr(sp, "center") and hasattr(sp.center, "bone_name"):
            sp.center.bone_name = ""

        sp.joints.clear()
        for i, bname in enumerate(valid_bones):
            j = sp.joints.add()
            if hasattr(j, "node") and hasattr(j.node, "bone_name"):
                j.node.bone_name = bname

            k_i, d_i, g_i = (
                solved_params[i] if i < len(solved_params) else solved_params[-1]
            )
            if hasattr(j, "hit_radius"):
                j.hit_radius = 0.0
            if hasattr(j, "stiffness"):
                j.stiffness = k_i
            if hasattr(j, "drag_force"):
                j.drag_force = d_i
            if hasattr(j, "gravity_power"):
                j.gravity_power = g_i
            if hasattr(j, "gravity_dir"):
                j.gravity_dir = (0.0, 0.0, -1.0)

        created += 1

    return created, 0


def snapshot_mmd_physics_to_armature(armature_obj=None, overwrite=True):
    armature_obj = armature_obj or next(
        (o for o in bpy.data.objects if o.type == "ARMATURE"), None
    )
    if not armature_obj:
        return False

    if SNAPSHOT_PROP in armature_obj:
        try:
            del armature_obj[SNAPSHOT_PROP]
        except Exception:
            pass

    bones = armature_obj.data.bones
    fwd_dir = detect_model_forward_axis(bones)
    center_bone = next(
        (
            bones[c]
            for c in (
                "Hips",
                "下半身",
                "腰",
                "Root",
                "全ての親",
                "全ての亲",
                "Position",
            )
            if c in bones
        ),
        None,
    )
    center_bone_name = center_bone.name if center_bone else ""

    rigid_bodies = [
        o for o in bpy.data.objects if getattr(o, "mmd_type", "NONE") == "RIGID_BODY"
    ]

    if not rigid_bodies:
        physics_bones = {
            b.name
            for b in bones
            if (is_physics_or_spring_bone(b.name) or is_bust_bone_name(b.name))
            and not is_excluded_from_spring(b.name)
        }
        if not physics_bones:
            return False

        roots = [
            b
            for b in bones
            if b.name in physics_bones
            and (b.parent is None or b.parent.name not in physics_bones)
        ]
        chains = collect_linear_chains(roots, physics_bones)
        springs = []
        for idx, ch in enumerate(chains):
            part = classify_chain_part_spatial(ch, bones, fwd_dir)
            j_list = [{"bone": b.name} for b in ch]
            springs.append(
                {
                    "name": f"Spring_{ch[0].name}_{idx}",
                    "part": part,
                    "joints": j_list,
                }
            )
        snap = {
            "mode": "heuristic",
            "center_bone": center_bone_name,
            "springs": springs,
        }
        armature_obj[SNAPSHOT_PROP] = json.dumps(snap, ensure_ascii=False)
        return True

    weighted_bones = collect_weighted_bones(armature_obj)
    bone_to_rigid = {}

    for rb_obj in rigid_bodies:
        mmd_rb = getattr(rb_obj, "mmd_rigid", None)
        if not mmd_rb:
            continue
        raw_bone_name = getattr(mmd_rb, "bone", "")
        if not raw_bone_name or raw_bone_name not in bones:
            continue
        rb_type = str(getattr(mmd_rb, "type", "0"))
        if rb_type == "0":
            continue
        prev = bone_to_rigid.get(raw_bone_name)
        if prev is None or (
            str(getattr(prev.mmd_rigid, "type", "1")) == "1" and rb_type == "2"
        ):
            bone_to_rigid[raw_bone_name] = rb_obj

    physics_bones = {b for b in bone_to_rigid if not is_excluded_from_spring(b)}
    roots = [
        b
        for b in bones
        if b.name in physics_bones
        and (b.parent is None or b.parent.name not in physics_bones)
    ]
    chains = collect_linear_chains(roots, physics_bones)

    already_in_chains = {b.name for ch in chains for b in ch}
    extra_bust_chains = collect_extra_weighted_bust_chains(
        bones, weighted_bones, already_in_chains
    )
    chains.extend(extra_bust_chains)

    springs = []
    total_joints = 0
    cat_counts = {}
    for idx, ch in enumerate(chains):
        part = classify_chain_part_spatial(ch, bones, fwd_dir)
        cat_counts[part] = cat_counts.get(part, 0) + 1
        joint_specs = [{"bone": b.name} for b in ch]
        total_joints += len(joint_specs)
        springs.append(
            {
                "name": f"Spring_{ch[0].name}_{idx}",
                "part": part,
                "joints": joint_specs,
            }
        )

    snap = {
        "mode": "mmd_pure_topology",
        "center_bone": center_bone_name,
        "springs": springs,
    }
    armature_obj[SNAPSHOT_PROP] = json.dumps(snap, ensure_ascii=False)
    print(
        f"   🌸 [SpringBone 快照] 提取 {len(springs)} 条纯拓扑弹簧链（{total_joints} 个关节, 分布={cat_counts}）。"
    )
    return True


def get_snapshot_spring_bone_names(armature_obj):
    if not armature_obj or SNAPSHOT_PROP not in armature_obj:
        return set()
    try:
        snap = json.loads(armature_obj[SNAPSHOT_PROP])
    except Exception:
        return set()

    names = set()
    if snap.get("center_bone"):
        names.add(snap["center_bone"])
    for sp in snap.get("springs", []):
        for j in sp.get("joints", []):
            if j.get("bone"):
                names.add(j["bone"])
    return names


def get_snapshot_spring_roots_and_colliders(armature_obj):
    if not armature_obj or SNAPSHOT_PROP not in armature_obj:
        return set()
    try:
        snap = json.loads(armature_obj[SNAPSHOT_PROP])
    except Exception:
        return set()

    names = set()
    for sp in snap.get("springs", []):
        joints = sp.get("joints", [])
        if joints and joints[0].get("bone"):
            names.add(joints[0]["bone"])
    return names


def apply_mmd_spring_snapshot_to_vrm(armature_obj, rename_map=None, overwrite=True):
    if not armature_obj or SNAPSHOT_PROP not in armature_obj:
        return 0, 0
    try:
        snap = json.loads(armature_obj[SNAPSHOT_PROP])
    except Exception:
        return 0, 0

    created_springs, col_count = build_vrm1_spring_bones(
        armature_obj, snap, rename_map=rename_map, overwrite=overwrite
    )
    try:
        del armature_obj[SNAPSHOT_PROP]
    except Exception:
        pass
    return created_springs, col_count


def extract_mmd_spring_bones_to_vrm(armature_obj=None, overwrite=False):
    armature_obj = armature_obj or next(
        (o for o in bpy.data.objects if o.type == "ARMATURE"), None
    )
    if not armature_obj:
        return 0, 0
    ext = getattr(armature_obj.data, "vrm_addon_extension", None)
    if not ext or not hasattr(ext, "spring_bone1"):
        return 0, 0
    if not overwrite and len(getattr(ext.spring_bone1, "springs", [])) > 0:
        return len(ext.spring_bone1.springs), 0

    if snapshot_mmd_physics_to_armature(armature_obj, overwrite=overwrite):
        return apply_mmd_spring_snapshot_to_vrm(armature_obj, overwrite=overwrite)
    return 0, 0
