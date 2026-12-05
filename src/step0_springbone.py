# --- step0_springbone.py ---

import json

import bpy
from utils.vrm_springbone_builder import build_vrm1_spring_bones

from step1_bone_map import is_physics_or_spring_bone
from utils.spring_utils import (
    SNAPSHOT_PROP,
    classify_chain_part_spatial,
    classify_spring_part,
    collect_extra_weighted_bust_chains,
    collect_linear_chains,
    collect_weighted_bones,
    detect_model_forward_axis,
    extract_mmd_joint_hints,
    is_bust_bone_name,
    is_excluded_from_spring,
)

_classify_spring_part = classify_spring_part


def snapshot_mmd_physics_to_armature(armature_obj=None, overwrite=False):
    armature_obj = armature_obj or next(
        (o for o in bpy.data.objects if o.type == "ARMATURE"), None
    )
    if not armature_obj:
        return False
    if not overwrite and SNAPSHOT_PROP in armature_obj:
        return True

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
    joints = [o for o in bpy.data.objects if getattr(o, "mmd_type", "NONE") == "JOINT"]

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
            j_list = []
            for b in ch:
                hit_r, sp_norm = extract_mmd_joint_hints(None, None, part=part)
                j_list.append({"bone": b.name, "hit_radius": hit_r, "sp_norm": sp_norm})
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
    joint_by_rigid = {}
    for j_obj in joints:
        rbc = getattr(j_obj, "rigid_body_constraint", None)
        if rbc and rbc.object2:
            joint_by_rigid[rbc.object2] = j_obj

    bone_to_rigid = {}
    skipped_mmd_cols = 0

    for rb_obj in rigid_bodies:
        mmd_rb = getattr(rb_obj, "mmd_rigid", None)
        if not mmd_rb:
            continue
        raw_bone_name = getattr(mmd_rb, "bone", "")
        if not raw_bone_name or raw_bone_name not in bones:
            continue
        rb_type = str(getattr(mmd_rb, "type", "0"))
        if rb_type == "0":
            # 直接丢弃 MMD 空气身体刚体，后续完全按 VRM 骨架 + 网格重建碰撞体
            skipped_mmd_cols += 1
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
        joint_specs = []
        part = classify_chain_part_spatial(ch, bones, fwd_dir)
        cat_counts[part] = cat_counts.get(part, 0) + 1
        for b in ch:
            rb_obj = bone_to_rigid.get(b.name)
            j_obj = joint_by_rigid.get(rb_obj) if rb_obj else None
            hit_r, sp_norm = extract_mmd_joint_hints(rb_obj, j_obj, part=part)
            joint_specs.append(
                {"bone": b.name, "hit_radius": hit_r, "sp_norm": sp_norm}
            )
        total_joints += len(joint_specs)
        springs.append(
            {
                "name": f"Spring_{ch[0].name}_{idx}",
                "part": part,
                "joints": joint_specs,
            }
        )

    snap = {
        "mode": "mmd_topology_only",
        "center_bone": center_bone_name,
        "springs": springs,
    }
    armature_obj[SNAPSHOT_PROP] = json.dumps(snap, ensure_ascii=False)
    print(
        f"   🌸 [SpringBone 快照] 提取 {len(springs)} 条弹簧链（{total_joints} 个关节, 分布={cat_counts}, 补全胸链={len(extra_bust_chains)}），"
        f"已丢弃 {skipped_mmd_cols} 个原 MMD 静态刚体（改由 VRM 网格重算）。"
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
        return len(ext.spring_bone1.springs), len(
            getattr(ext.spring_bone1, "colliders", [])
        )

    if snapshot_mmd_physics_to_armature(armature_obj, overwrite=overwrite):
        return apply_mmd_spring_snapshot_to_vrm(armature_obj, overwrite=overwrite)
    return 0, 0
