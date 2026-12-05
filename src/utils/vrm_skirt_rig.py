# --- utils/vrm_skirt_rig.py ---

import math

import bpy
from mathutils import Vector

from utils.spring_utils import (
    _collect_bone_armature_verts,
    _orthonormal_perp_basis,
    _percentile,
    detect_model_forward_axis,
    measure_bone_mesh_capsule,
    measure_bone_mesh_capsule_centered,
    measure_bone_mesh_sphere,
)


def _measure_skirt_radial_and_hem(armature_obj, old_skirt_bones, bound_meshes, z_hip):
    """测量原有裙摆网格在胯高到真实下摆之间的前/侧/后径距与网格最低点 Z（100% 保持原始裙长）。"""
    arm_inv = armature_obj.matrix_world.inverted()
    bones = armature_obj.data.bones
    leg_l = bones.get("UpperLegL")
    leg_r = bones.get("UpperLegR")
    cx = 0.5 * (leg_l.head_local.x + leg_r.head_local.x)
    cy = 0.5 * (leg_l.head_local.y + leg_r.head_local.y)

    fwd_dir = detect_model_forward_axis(bones)
    fwd_2d = Vector((fwd_dir.x, fwd_dir.y)).normalized()
    left_2d = Vector((-fwd_2d.y, fwd_2d.x))

    old_set = set(old_skirt_bones)
    front_dists, side_dists, back_dists, hem_zs = [], [], [], []

    for obj in bound_meshes:
        vg_idxs = {vg.index for vg in obj.vertex_groups if vg.name in old_set}
        if not vg_idxs:
            continue
        to_arm = arm_inv @ obj.matrix_world
        for v in obj.data.vertices:
            w = sum(g.weight for g in v.groups if g.group in vg_idxs)
            if w < 0.20:
                continue
            p = to_arm @ v.co
            hem_zs.append(p.z)
            if z_hip - 0.20 <= p.z <= z_hip + 0.02:
                d2 = Vector((p.x - cx, p.y - cy))
                r_xy = d2.length
                if r_xy < 0.03:
                    continue
                ang = abs(math.atan2(d2.dot(left_2d), d2.dot(fwd_2d)))
                if ang <= math.radians(50.0):
                    front_dists.append(r_xy)
                elif ang <= math.radians(125.0):
                    side_dists.append(r_xy)
                else:
                    back_dists.append(r_xy)

    z_hem = min(hem_zs) if hem_zs else (z_hip - 0.25)

    r_front = _percentile(front_dists, 0.72) if len(front_dists) >= 8 else 0.130
    r_side = _percentile(side_dists, 0.72) if len(side_dists) >= 8 else 0.150
    r_back = _percentile(back_dists, 0.72) if len(back_dists) >= 8 else 0.140

    r_front = max(0.125, min(0.250, r_front))
    r_side = max(0.145, min(0.280, r_side))
    r_back = max(0.125, min(0.250, r_back))
    return cx, cy, fwd_2d, left_2d, r_front, r_side, r_back, z_hem


def rebuild_skirt_rig_to_hip_roots(armature_obj, pre_chains, bound_meshes):
    """将裙骨重塑为 6 条【3 段式柔性布料链（3 节变形骨 b0/b1/b2 + 1 节 AuxTip，共 4 节点）】。"""
    skirt_indices = [
        i
        for i, ch in enumerate(pre_chains)
        if ch["part"] in ("front_skirt", "side_skirt", "skirt")
    ]
    if not skirt_indices:
        return pre_chains

    bones = armature_obj.data.bones
    leg_l = bones.get("UpperLegL")
    leg_r = bones.get("UpperLegR")
    if not leg_l or not leg_r:
        return pre_chains

    pelvis_name = (
        "Pelvis" if "Pelvis" in bones else ("Hips" if "Hips" in bones else "Root")
    )
    z_hip = 0.5 * (leg_l.head_local.z + leg_r.head_local.z)
    z_root = z_hip + 0.022

    old_skirt_bones = []
    for i in skirt_indices:
        for j in pre_chains[i]["joints"]:
            if j["bone"] not in old_skirt_bones:
                old_skirt_bones.append(j["bone"])

    cx, cy, fwd_2d, left_2d, r_front, r_side, r_back, z_hem = (
        _measure_skirt_radial_and_hem(
            armature_obj, old_skirt_bones, bound_meshes, z_hip
        )
    )

    def _polar_xy(radius, deg_from_fwd):
        rad = math.radians(deg_from_fwd)
        v = fwd_2d * (math.cos(rad) * radius) + left_2d * (math.sin(rad) * radius)
        return cx + v.x, cy + v.y

    r_root_front = min(0.078, r_front * 0.58)
    r_root_side = min(0.095, r_side * 0.62)
    r_root_back = min(0.082, r_back * 0.58)

    z_m1 = z_root - 0.35 * (z_root - z_hem)
    z_m2 = z_root - 0.70 * (z_root - z_hem)

    r_m1_front = 0.67 * r_root_front + 0.33 * r_front
    r_m1_side = 0.67 * r_root_side + 0.33 * r_side
    r_m1_back = 0.67 * r_root_back + 0.33 * r_back

    r_m2_front = 0.33 * r_root_front + 0.67 * r_front
    r_m2_side = 0.33 * r_root_side + 0.67 * r_side
    r_m2_back = 0.33 * r_root_back + 0.67 * r_back

    fh_lx, fh_ly = _polar_xy(r_root_front, +26.0)
    fh_rx, fh_ry = _polar_xy(r_root_front, -26.0)
    sh_lx, sh_ly = _polar_xy(r_root_side, +85.0)
    sh_rx, sh_ry = _polar_xy(r_root_side, -85.0)
    bh_lx, bh_ly = _polar_xy(r_root_back, +148.0)
    bh_rx, bh_ry = _polar_xy(r_root_back, -148.0)

    fm1_lx, fm1_ly = _polar_xy(r_m1_front, +26.0)
    fm1_rx, fm1_ry = _polar_xy(r_m1_front, -26.0)
    sm1_lx, sm1_ly = _polar_xy(r_m1_side, +85.0)
    sm1_rx, sm1_ry = _polar_xy(r_m1_side, -85.0)
    bm1_lx, bm1_ly = _polar_xy(r_m1_back, +148.0)
    bm1_rx, bm1_ry = _polar_xy(r_m1_back, -148.0)

    fm2_lx, fm2_ly = _polar_xy(r_m2_front, +26.0)
    fm2_rx, fm2_ry = _polar_xy(r_m2_front, -26.0)
    sm2_lx, sm2_ly = _polar_xy(r_m2_side, +85.0)
    sm2_rx, sm2_ry = _polar_xy(r_m2_side, -85.0)
    bm2_lx, bm2_ly = _polar_xy(r_m2_back, +148.0)
    bm2_rx, bm2_ry = _polar_xy(r_m2_back, -148.0)

    ft_lx, ft_ly = _polar_xy(r_front, +26.0)
    ft_rx, ft_ry = _polar_xy(r_front, -26.0)
    st_lx, st_ly = _polar_xy(r_side, +85.0)
    st_rx, st_ry = _polar_xy(r_side, -85.0)
    bt_lx, bt_ly = _polar_xy(r_back, +148.0)
    bt_rx, bt_ry = _polar_xy(r_back, -148.0)

    new_specs = [
        (
            "Skirt_Front_L_0",
            "Skirt_Front_L_1",
            "Skirt_Front_L_2",
            "front_skirt",
            leg_l.name,
            Vector((fh_lx, fh_ly, z_root)),
            Vector((fm1_lx, fm1_ly, z_m1)),
            Vector((fm2_lx, fm2_ly, z_m2)),
            Vector((ft_lx, ft_ly, z_hem)),
        ),
        (
            "Skirt_Front_R_0",
            "Skirt_Front_R_1",
            "Skirt_Front_R_2",
            "front_skirt",
            leg_r.name,
            Vector((fh_rx, fh_ry, z_root)),
            Vector((fm1_rx, fm1_ry, z_m1)),
            Vector((fm2_rx, fm2_ry, z_m2)),
            Vector((ft_rx, ft_ry, z_hem)),
        ),
        (
            "Skirt_Side_L_0",
            "Skirt_Side_L_1",
            "Skirt_Side_L_2",
            "side_skirt",
            leg_l.name,
            Vector((sh_lx, sh_ly, z_root)),
            Vector((sm1_lx, sm1_ly, z_m1)),
            Vector((sm2_lx, sm2_ly, z_m2)),
            Vector((st_lx, st_ly, z_hem)),
        ),
        (
            "Skirt_Side_R_0",
            "Skirt_Side_R_1",
            "Skirt_Side_R_2",
            "side_skirt",
            leg_r.name,
            Vector((sh_rx, sh_ry, z_root)),
            Vector((sm1_rx, sm1_ry, z_m1)),
            Vector((sm2_rx, sm2_ry, z_m2)),
            Vector((st_rx, st_ry, z_hem)),
        ),
        (
            "Skirt_Back_L_0",
            "Skirt_Back_L_1",
            "Skirt_Back_L_2",
            "skirt",
            pelvis_name,
            Vector((bh_lx, bh_ly, z_root)),
            Vector((bm1_lx, bm1_ly, z_m1)),
            Vector((bm2_lx, bm2_ly, z_m2)),
            Vector((bt_lx, bt_ly, z_hem)),
        ),
        (
            "Skirt_Back_R_0",
            "Skirt_Back_R_1",
            "Skirt_Back_R_2",
            "skirt",
            pelvis_name,
            Vector((bh_rx, bh_ry, z_root)),
            Vector((bm1_rx, bm1_ry, z_m1)),
            Vector((bm2_rx, bm2_ry, z_m2)),
            Vector((bt_rx, bt_ry, z_hem)),
        ),
    ]

    ring_angles = []
    for b0_name, _, _, _, _, head_co, _, _, _ in new_specs:
        d = Vector((head_co.x - cx, head_co.y - cy))
        ang = math.atan2(d.dot(left_2d), d.dot(fwd_2d))
        ring_angles.append((ang, b0_name))
    ring_angles.sort(key=lambda x: x[0])

    old_set = set(old_skirt_bones)
    arm_inv = armature_obj.matrix_world.inverted()
    z_waist_lock = z_root
    z_skirt_full = z_root - 0.040
    n_ring = len(ring_angles)

    for obj in bound_meshes:
        old_vgs = [vg for vg in obj.vertex_groups if vg.name in old_set]
        if not old_vgs:
            continue
        old_idx_set = {vg.index for vg in old_vgs}
        parent_vg = obj.vertex_groups.get(pelvis_name) or obj.vertex_groups.new(
            name=pelvis_name
        )

        b0_vgs = {
            b0: (obj.vertex_groups.get(b0) or obj.vertex_groups.new(name=b0))
            for b0, _, _, _, _, _, _, _, _ in new_specs
        }
        b1_vgs = {
            b1: (obj.vertex_groups.get(b1) or obj.vertex_groups.new(name=b1))
            for _, b1, _, _, _, _, _, _, _ in new_specs
        }
        b2_vgs = {
            b2: (obj.vertex_groups.get(b2) or obj.vertex_groups.new(name=b2))
            for _, _, b2, _, _, _, _, _, _ in new_specs
        }

        spec_map1 = {b0: b1 for b0, b1, _, _, _, _, _, _, _ in new_specs}
        spec_map2 = {b0: b2 for b0, _, b2, _, _, _, _, _, _ in new_specs}

        to_arm = arm_inv @ obj.matrix_world

        for v in obj.data.vertices:
            w_total = 0.0
            for g in v.groups:
                if g.group in old_idx_set:
                    w_total += g.weight
            if w_total <= 1e-6:
                continue

            p = to_arm @ v.co
            if p.z >= z_waist_lock:
                t_skirt = 0.0
            elif p.z <= z_skirt_full:
                t_skirt = 1.0
            else:
                t_skirt = (z_waist_lock - p.z) / max(1e-5, z_waist_lock - z_skirt_full)

            if t_skirt < 0.999:
                parent_vg.add([v.index], w_total * (1.0 - t_skirt), "ADD")

            if t_skirt > 0.001:
                w_sk = w_total * t_skirt
                d2 = Vector((p.x - cx, p.y - cy))
                ang_v = (
                    math.atan2(d2.dot(left_2d), d2.dot(fwd_2d))
                    if d2.length > 1e-5
                    else 0.0
                )
                prev_i = n_ring - 1
                next_i = 0
                for k in range(n_ring):
                    if ring_angles[k][0] >= ang_v:
                        next_i = k
                        prev_i = (k - 1) % n_ring
                        break
                a_p, b0_p = ring_angles[prev_i]
                a_n, b0_n = ring_angles[next_i]
                b1_p = spec_map1[b0_p]
                b1_n = spec_map1[b0_n]
                b2_p = spec_map2[b0_p]
                b2_n = spec_map2[b0_n]

                dp = (ang_v - a_p) % (2.0 * math.pi)
                dn = (a_n - ang_v) % (2.0 * math.pi)
                denom = max(1e-5, dp + dn)
                r_p = dn / denom
                r_n = dp / denom

                if p.z >= z_m1:
                    wb0, wb1, wb2 = 1.0, 0.0, 0.0
                elif p.z >= z_m2:
                    frac = (z_m1 - p.z) / max(1e-5, z_m1 - z_m2)
                    wb0, wb1, wb2 = 1.0 - 0.70 * frac, 0.70 * frac, 0.0
                else:
                    frac = (z_m2 - p.z) / max(1e-5, z_m2 - z_hem)
                    wb0, wb1, wb2 = (
                        0.30 * (1.0 - frac),
                        0.70 * (1.0 - frac) + 0.30 * frac,
                        0.70 * frac,
                    )

                b0_vgs[b0_p].add([v.index], w_sk * r_p * wb0, "ADD")
                b0_vgs[b0_n].add([v.index], w_sk * r_n * wb0, "ADD")
                b1_vgs[b1_p].add([v.index], w_sk * r_p * wb1, "ADD")
                b1_vgs[b1_n].add([v.index], w_sk * r_n * wb1, "ADD")
                b2_vgs[b2_p].add([v.index], w_sk * r_p * wb2, "ADD")
                b2_vgs[b2_n].add([v.index], w_sk * r_n * wb2, "ADD")

        for vg in old_vgs:
            obj.vertex_groups.remove(vg)

    non_skirt_protected = {
        j["bone"]
        for i, ch in enumerate(pre_chains)
        if i not in set(skirt_indices)
        for j in ch["joints"]
    }
    prev_active = bpy.context.view_layer.objects.active
    created_chains = []

    try:
        bpy.context.view_layer.objects.active = armature_obj
        if bpy.context.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        eb = armature_obj.data.edit_bones

        for bn in old_skirt_bones:
            if bn in eb and bn not in non_skirt_protected:
                p = eb[bn].parent
                for ch_b in list(eb[bn].children):
                    ch_b.parent = p
                eb.remove(eb[bn])

        for idx_s, (
            b0_name,
            b1_name,
            b2_name,
            part,
            p_bone_name,
            p0,
            p1,
            p2,
            p3,
        ) in enumerate(new_specs):
            p_eb = eb.get(p_bone_name)

            nb0 = eb.new(b0_name)
            nb0.head = p0
            nb0.tail = p1
            nb0.parent = p_eb
            nb0.use_connect = False
            nb0.use_deform = True

            nb1 = eb.new(b1_name)
            nb1.head = p1
            nb1.tail = p2
            nb1.parent = nb0
            nb1.use_connect = True
            nb1.use_deform = True

            nb2 = eb.new(b2_name)
            nb2.head = p2
            nb2.tail = p3
            nb2.parent = nb1
            nb2.use_connect = True
            nb2.use_deform = True

            created_chains.append(
                {
                    "idx": 900 + idx_s,
                    "part": part,
                    "is_hip_skirt": True,
                    "parent_bone": p_bone_name,
                    "joints": [
                        {"bone": b0_name, "hit_radius": 0.022, "sp_norm": 0.35},
                        {"bone": b1_name, "hit_radius": 0.026, "sp_norm": 0.35},
                        {"bone": b2_name, "hit_radius": 0.028, "sp_norm": 0.35},
                    ],
                }
            )
    finally:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if prev_active and prev_active.name in bpy.data.objects:
            bpy.context.view_layer.objects.active = prev_active

    skirt_set = set(skirt_indices)
    out_chains = []
    inserted = False
    for i, ch in enumerate(pre_chains):
        if i in skirt_set:
            if not inserted:
                out_chains.extend(created_chains)
                inserted = True
        else:
            out_chains.append(ch)

    print(
        f"   🦴 [100% 原始裙长重塑] 6 条【3 段式柔性布料链（3 节变形骨 + 1 AuxTip = 4 节点）】"
        f"（枢轴 z={z_root:.3f}->中段 z={z_m1:.3f}->下段 z={z_m2:.3f}->下摆 z={z_hem:.3f}）"
    )
    return out_chains


def ensure_spring_tip_bones(armature_obj, resolved_chains):
    bones = armature_obj.data.bones
    need_tip_bases = []
    seen = set()

    for sp_info in resolved_chains:
        j_list = sp_info["joints"]
        if not j_list:
            continue
        last_name = j_list[-1]["bone"]
        if last_name in seen or last_name not in bones:
            continue
        last_b = bones[last_name]
        has_valid_child = any(
            (ch.head_local - last_b.head_local).length >= 0.005
            for ch in last_b.children
        )
        if not has_valid_child:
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

            is_hip_skirt = base_name.startswith("Skirt_") or base_name.startswith(
                "SkirtHip_"
            )
            parent_vec = (
                (base_eb.head - base_eb.parent.head)
                if base_eb.parent is not None
                else Vector((0.0, 0.0, 0.0))
            )
            tail_vec = base_eb.tail - base_eb.head

            if is_hip_skirt and tail_vec.length >= 0.02:
                tip_head = base_eb.tail.copy()
                dir_u = tail_vec.normalized()
            elif parent_vec.length >= 0.005:
                p_dir = parent_vec.normalized()
                if tail_vec.length >= 0.005 and tail_vec.normalized().dot(p_dir) > 0.4:
                    dir_u = tail_vec.normalized()
                    tip_len = max(0.035, min(0.070, tail_vec.length))
                else:
                    dir_u = p_dir
                    tip_len = max(0.035, min(0.065, parent_vec.length))
                tip_head = base_eb.tail.copy()
            elif tail_vec.length >= 0.005:
                dir_u = tail_vec.normalized()
                tip_head = base_eb.tail.copy()
            else:
                continue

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


def _measure_upper_thigh_bulge_sphere(
    armature_obj, bone_name, child_cands, bound_meshes, t_lo=0.14, t_hi=0.38
):
    bones = armature_obj.data.bones
    bone = bones.get(bone_name)
    if not bone:
        return None
    ch_b = next((bones[c] for c in child_cands if c in bones), None)
    if not ch_b and bone.children:
        ch_b = bone.children[0]

    p_a = bone.head_local.copy()
    p_b = ch_b.head_local.copy() if ch_b else bone.tail_local.copy()
    axis = p_b - p_a
    seg_len = axis.length
    if seg_len < 0.04:
        return None
    axis_u = axis / seg_len
    v1, v2 = _orthonormal_perp_basis(axis_u)

    pts = _collect_bone_armature_verts(armature_obj, (bone_name,), bound_meshes)
    band_pts = []
    u_vals, w_vals, t_vals = [], [], []
    for p in pts:
        d = p - p_a
        t_proj = d.dot(axis_u) / seg_len
        if t_lo <= t_proj <= t_hi:
            band_pts.append(p)
            u_vals.append(d.dot(v1))
            w_vals.append(d.dot(v2))
            t_vals.append(t_proj)

    if len(band_pts) < 12:
        return p_a.lerp(p_b, 0.24), 0.056

    c_u = 0.5 * (min(u_vals) + max(u_vals))
    c_w = 0.5 * (min(w_vals) + max(w_vals))
    t_mid = 0.5 * (t_lo + t_hi)
    c_arm = p_a + axis_u * (t_mid * seg_len) + v1 * c_u + v2 * c_w

    radial_dists = []
    for p, t_p in zip(band_pts, t_vals):
        ring_c = p_a + axis_u * (t_p * seg_len) + v1 * c_u + v2 * c_w
        d = (p - ring_c).length
        if 0.015 <= d <= 0.14:
            radial_dists.append(d)

    r_skin = _percentile(radial_dists, 0.80) if len(radial_dists) >= 8 else 0.060
    r_arm = max(0.050, min(0.060, r_skin - 0.004))
    return c_arm, float(r_arm)


def build_vrm1_body_colliders(armature_obj, bound_meshes):
    bones = armature_obj.data.bones
    arm_mat = armature_obj.matrix_world
    arm_scale = arm_mat.to_scale()
    avg_arm_scale = max(
        1e-5, (abs(arm_scale.x) + abs(arm_scale.y) + abs(arm_scale.z)) / 3.0
    )

    specs = []

    if "Head" in bones:
        res = measure_bone_mesh_sphere(
            armature_obj,
            "Head",
            bound_meshes,
            extra_bone_names=("LeftEye", "RightEye"),
            default_offset=(0.0, 0.0, 0.08),
            percentile=0.82,
            default_radius=0.082,
            min_radius=0.062,
            max_radius=0.105,
        )
        if res:
            c_arm, r_arm = res
            specs.append(
                {
                    "tag": "Head",
                    "region": "head",
                    "bone": "Head",
                    "is_cap": False,
                    "p_a": arm_mat @ c_arm,
                    "p_b": arm_mat @ c_arm,
                    "r_arm": max(0.055, r_arm - 0.006),
                }
            )

    torso_top = (
        "UpperChest"
        if "UpperChest" in bones
        else ("Chest" if "Chest" in bones else None)
    )
    if torso_top:
        res = measure_bone_mesh_capsule(
            armature_obj,
            torso_top,
            ("Neck", "Head"),
            bound_meshes,
            t_start=0.0,
            t_end=0.85,
            percentile=0.72,
            default_radius=0.056,
            min_radius=0.044,
            max_radius=0.060,
        )
        if res:
            pa, pb, r_arm = res
            specs.append(
                {
                    "tag": torso_top,
                    "region": "torso",
                    "bone": torso_top,
                    "is_cap": True,
                    "p_a": arm_mat @ pa,
                    "p_b": arm_mat @ pb,
                    "r_arm": min(0.056, max(0.044, r_arm - 0.006)),
                }
            )

    if "Spine" in bones:
        res = measure_bone_mesh_capsule(
            armature_obj,
            "Spine",
            ("Chest", "UpperChest"),
            bound_meshes,
            t_start=0.0,
            t_end=0.90,
            percentile=0.70,
            default_radius=0.054,
            min_radius=0.042,
            max_radius=0.058,
        )
        if res:
            pa, pb, r_arm = res
            specs.append(
                {
                    "tag": "Spine",
                    "region": "torso",
                    "bone": "Spine",
                    "is_cap": True,
                    "p_a": arm_mat @ pa,
                    "p_b": arm_mat @ pb,
                    "r_arm": min(0.054, max(0.042, r_arm - 0.006)),
                }
            )

    if "Hips" in bones:
        res = measure_bone_mesh_sphere(
            armature_obj,
            "Hips",
            bound_meshes,
            default_offset=(0.0, 0.0, 0.02),
            percentile=0.65,
            default_radius=0.050,
            min_radius=0.038,
            max_radius=0.056,
        )
        if res:
            c_arm, r_arm = res
            specs.append(
                {
                    "tag": "Hips",
                    "region": "hips",
                    "bone": "Hips",
                    "is_cap": False,
                    "p_a": arm_mat @ c_arm,
                    "p_b": arm_mat @ c_arm,
                    "r_arm": min(0.052, max(0.038, r_arm - 0.006)),
                }
            )

    limb_defs = (
        (
            "UpperLegL",
            "upper_leg",
            "UpperLegL",
            ("LowerLegL",),
            0.25,
            0.90,
            0.80,
            0.052,
            0.046,
            0.056,
        ),
        (
            "UpperLegR",
            "upper_leg",
            "UpperLegR",
            ("LowerLegR",),
            0.25,
            0.90,
            0.80,
            0.052,
            0.046,
            0.056,
        ),
        (
            "LowerLegL",
            "lower_leg",
            "LowerLegL",
            ("FootL",),
            0.08,
            0.90,
            0.82,
            0.042,
            0.036,
            0.050,
        ),
        (
            "LowerLegR",
            "lower_leg",
            "LowerLegR",
            ("FootR",),
            0.08,
            0.90,
            0.82,
            0.042,
            0.036,
            0.050,
        ),
        (
            "UpperArmL",
            "arms",
            "UpperArmL",
            ("LowerArmL",),
            0.15,
            0.92,
            0.80,
            0.034,
            0.026,
            0.044,
        ),
        (
            "UpperArmR",
            "arms",
            "UpperArmR",
            ("LowerArmR",),
            0.15,
            0.92,
            0.80,
            0.034,
            0.026,
            0.044,
        ),
        (
            "LowerArmL",
            "arms",
            "LowerArmL",
            ("HandL",),
            0.08,
            0.92,
            0.80,
            0.026,
            0.022,
            0.038,
        ),
        (
            "LowerArmR",
            "arms",
            "LowerArmR",
            ("HandR",),
            0.08,
            0.92,
            0.80,
            0.026,
            0.022,
            0.038,
        ),
    )

    for tag, reg, bname, ch_cands, m_t0, m_t1, pct, r_def, r_min, r_max in limb_defs:
        if bname not in bones:
            continue
        res = measure_bone_mesh_capsule_centered(
            armature_obj,
            bname,
            ch_cands,
            bound_meshes,
            t_start=0.0,
            t_end=1.0,
            rad_t_start=m_t0,
            rad_t_end=m_t1,
            percentile=pct,
            default_radius=r_def,
            min_radius=r_min,
            max_radius=r_max,
        )
        if not res:
            continue
        pa_cen, pb_cen, r_arm = res
        if (pb_cen - pa_cen).length < 0.02:
            continue

        specs.append(
            {
                "tag": tag,
                "region": reg,
                "bone": bname,
                "is_cap": True,
                "p_a": arm_mat @ pa_cen,
                "p_b": arm_mat @ pb_cen,
                "r_arm": max(r_min, min(r_max, r_arm - 0.002)),
            }
        )

    for side_tag, leg_b, leg_ch in (
        ("UpperLegL_Bulge", "UpperLegL", ("LowerLegL",)),
        ("UpperLegR_Bulge", "UpperLegR", ("LowerLegR",)),
    ):
        if leg_b not in bones:
            continue
        b_res = _measure_upper_thigh_bulge_sphere(
            armature_obj, leg_b, leg_ch, bound_meshes, t_lo=0.14, t_hi=0.38
        )
        if b_res:
            c_arm, r_arm = b_res
            specs.append(
                {
                    "tag": side_tag,
                    "region": "thigh_bulge",
                    "bone": leg_b,
                    "is_cap": False,
                    "p_a": arm_mat @ c_arm,
                    "p_b": arm_mat @ c_arm,
                    "r_arm": r_arm,
                }
            )

    for sp in specs:
        sp["r_world"] = sp["r_arm"] * avg_arm_scale
    return specs, avg_arm_scale
