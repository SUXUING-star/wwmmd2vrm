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


def _deduplicate_chains_by_hierarchy(pre_chains, armature_obj):
    """
    仅剔除完全是另一条长链真子集的冗余片段，
    绝对保留从同一个分叉根（如 Bone_Piao061_M）分出的所有左、右、中对称独立分支！
    """
    bones = armature_obj.data.bones
    valid_entries = []
    for idx, cat, valid_bones in pre_chains:
        if len(valid_bones) >= 2 and all(b in bones for b in valid_bones):
            valid_entries.append((idx, cat, valid_bones, tuple(valid_bones)))

    keep = []
    all_tuples = [e[3] for e in valid_entries]

    for i, (idx, cat, valid_bones, b_tup) in enumerate(valid_entries):
        is_strict_subset = False
        for j, other_tup in enumerate(all_tuples):
            if i != j and len(other_tup) > len(b_tup):
                # 检查 b_tup 是否是 other_tup 的子切片
                for start_k in range(len(other_tup) - len(b_tup) + 1):
                    if other_tup[start_k : start_k + len(b_tup)] == b_tup:
                        is_strict_subset = True
                        break
            if is_strict_subset:
                break
        if not is_strict_subset:
            keep.append((idx, cat, valid_bones))

    return keep


def build_vrm1_spring_bones(
    armature_obj, snapshot_data, rename_map=None, overwrite=True
):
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

        if len(valid_bones) < 2:
            continue
        cat = sp_spec.get("part") or classify_spring_part(valid_bones[0])
        if any(is_bust_bone_name(b) for b in valid_bones):
            cat = "bust"
        pre_chains.append((idx, cat, valid_bones))

    valid_chains = _deduplicate_chains_by_hierarchy(pre_chains, armature_obj)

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
        sp_name = f"Spring_{valid_bones[0]}_{valid_bones[-1]}_{idx}"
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
                    "name": f"Spring_{ch[0].name}_{ch[-1].name}_{idx}",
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
                "name": f"Spring_{ch[0].name}_{ch[-1].name}_{idx}",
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


def get_snapshot_priority_spring_roots(armature_obj):
    if not armature_obj or SNAPSHOT_PROP not in armature_obj:
        return set()
    try:
        snap = json.loads(armature_obj[SNAPSHOT_PROP])
    except Exception:
        return set()

    names = set()
    for sp in snap.get("springs", []):
        part = sp.get("part", "")
        joints = sp.get("joints", [])
        if not joints:
            continue
        root_b = joints[0].get("bone")
        if not root_b:
            continue
        r_low = root_b.lower()
        if part in ("bust", "front_skirt", "side_skirt", "skirt") or any(
            k in r_low
            for k in (
                "skirt",
                "qun",
                "dress",
                "piao",
                "飘",
                "gown",
                "robe",
                "cloak",
                "apron",
                "liusu",
                "流苏",
                "bust",
                "boob",
                "oppai",
                "裙",
                "胸",
            )
        ):
            names.add(root_b)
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
