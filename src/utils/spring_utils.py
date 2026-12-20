# --- utils/spring_utils.py ---

import math
import re
import uuid

import bpy
import numpy as np
from mathutils import Matrix, Vector

SNAPSHOT_PROP = "ww_mmd_spring_snapshot"

BODY_COLLIDER_KEYWORDS = (
    "head",
    "neck",
    "chest",
    "upperchest",
    "spine",
    "hips",
    "pelvis",
    "shoulder",
    "upperarm",
    "lowerarm",
    "hand",
    "upperleg",
    "lowerleg",
    "foot",
    "頭",
    "头",
    "首",
    "上半身",
    "下半身",
    "腰",
    "胸",
    "肩",
    "腕",
    "ひじ",
    "手首",
    "足",
    "ひざ",
    "足首",
)

NON_SPRING_LIMB_KEYWORDS = (
    "hips",
    "spine",
    "chest",
    "upperchest",
    "neck",
    "head",
    "pelvis",
    "root",
    "全ての親",
    "全ての亲",
    "センター",
    "腰",
    "下半身",
    "上半身",
    "首",
    "頭",
    "头",
    "目",
    "指",
    "腕",
    "ひじ",
    "手首",
    "shoulder",
    "arm",
    "hand",
    "足",
    "ひざ",
    "足首",
    "つま先",
    "leg",
    "foot",
    "toe",
    "ankle",
    "shoe",
    "boot",
    "heel",
    "sock",
    "stocking",
    "knee",
    "thigh",
    "calf",
    "靴",
    "鞋",
    "袜",
)

BUST_KEYWORDS = (
    "bust",
    "boob",
    "oppai",
    "breast",
    "mune",
    "乳",
    "おっぱい",
)

_BUST_DECOR_EXCLUSIONS = (
    "饰",
    "飾",
    "花",
    "带",
    "帯",
    "链",
    "鎖",
    "铃",
    "鈴",
    "扣",
    "纽",
    "紐",
    "甲",
    "铠",
    "鎧",
    "衣",
    "服",
    "襟",
    "领",
    "領",
    "结",
    "結",
    "リボン",
    "フリル",
    "ribbon",
    "brooch",
    "pin",
    "bow",
    "tie",
    "charm",
    "bell",
    "lace",
    "frill",
    "collar",
    "armor",
    "cloth",
    "gem",
    "skirt",
    "sleeve",
    "調整",
    "调整",
    "制御",
    "控制",
    "adjust",
    "ctrl",
    "control",
)

_PINYIN_SPRING_REGEX = re.compile(
    r"(?:^|[_\-\s\.\d])(?:qun|piao|liusu|xiu|liuhai|toufa|fa)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)


def is_ancestor(bone, maybe_ancestor):
    cur = bone.parent
    while cur:
        if cur == maybe_ancestor:
            return True
        cur = cur.parent
    return False


def is_bust_bone_name(bone_name: str) -> bool:
    low = bone_name.lower()
    if any(ex in low for ex in _BUST_DECOR_EXCLUSIONS):
        return False
    if any(k in low for k in BUST_KEYWORDS):
        return True
    if "胸" in low:
        if low in (
            "胸部",
            "上半身",
            "上半身2",
            "上半身3",
            "spine",
            "chest",
            "upperchest",
        ):
            return False
        return True
    if re.search(r"(^|[_\.\-\s])chest[_\.\-\s]*(l|r|left|right)($|[_\.\-\s\d])", low):
        return True
    if re.search(r"(^|[_\.\-\s])(left|right|l|r)[_\.\-\s]+chest($|[_\.\-\s\d])", low):
        return True
    return False


def is_bust_bone_spatial(bone, bones_dict):
    if is_bust_bone_name(bone.name):
        return True
    chest = next(
        (
            bones_dict[c]
            for c in ("UpperChest", "Chest", "上半身2", "上半身")
            if c in bones_dict
        ),
        None,
    )
    if not chest:
        return False
    if bone.parent and (bone.parent == chest or is_ancestor(bone, chest)):
        dy = bone.head_local.y - chest.head_local.y
        dz = abs(bone.head_local.z - chest.head_local.z)
        if dy < -0.015 and dz < 0.18:
            b_low = bone.name.lower()
            if not any(ex in b_low for ex in _BUST_DECOR_EXCLUSIONS):
                return True
    return False


def is_excluded_from_spring(bone_name: str) -> bool:
    low = bone_name.lower()
    if is_bust_bone_name(bone_name):
        return False
    if any(
        sk in low
        for sk in (
            "skirt",
            "スカート",
            "裙",
            "飘",
            "流苏",
            "tassel",
            "cape",
            "マント",
            "披风",
            "cloth",
            "coat",
            "cloak",
            "dress",
            "gown",
            "robe",
            "hem",
            "drape",
            "veil",
            "sash",
            "apron",
            "エプロン",
            "裾",
            "腰布",
            "前垂",
            "前掛",
            "ribbon",
            "リボン",
            "frill",
            "フリル",
            "sleeve",
            "袖",
            "earring",
            "headband",
            "armlet",
            "hair",
            "bangs",
            "ahoge",
            "twintail",
            "ponytail",
            "braid",
            "sideburn",
            "髪",
            "髮",
            "发",
            "アホ毛",
            "もみあげ",
            "ツイン",
            "ポニ",
            "刘海",
            "劉海",
            "马尾",
            "馬尾",
            "辫",
            "辮",
            "鬓",
            "鬢",
            "毛",
            "吊带",
            "strap",
            "胸针",
            "tail",
            "wing",
        )
    ) or bool(_PINYIN_SPRING_REGEX.search(low)):
        return False
    if re.search(
        r"(?:^|[_\.\-\s])(thumb|index|middle|ring|little)(?:finger|[_\.\-\s\d]|$)", low
    ):
        return True
    if re.search(r"(?:^|[_\.\-\s])eye(?:[_\.\-\s\d]|$)", low):
        return True
    return any(kw in low for kw in NON_SPRING_LIMB_KEYWORDS)


def classify_spring_part(name: str) -> str:
    if is_bust_bone_name(name):
        return "bust"
    low = name.lower()
    if any(
        k in low
        for k in (
            "吊带",
            "strap",
            "胸针",
            "brooch",
            "徽章",
            "badge",
            "项链",
            "necklace",
            "挂件",
        )
    ):
        return "strap_accessory"
    if any(k in low for k in ("袖", "sleeve", "sode", "cuff")) or re.search(
        r"(?:^|[_\-\s\.\d])xiu(?:$|[_\-\s\.\d])", low
    ):
        return "sleeve"
    if any(
        k in low
        for k in (
            "前髪",
            "刘海",
            "bangs",
            "ahoge",
            "アホ毛",
            "sideburn",
            "もみあげ",
        )
    ) or re.search(r"(?:^|[_\-\s\.\d])liuhai(?:$|[_\-\s\.\d])", low):
        return "bangs"
    if any(
        k in low
        for k in (
            "髪",
            "髮",
            "发",
            "hair",
            "twin",
            "pony",
            "braid",
            "ツイン",
            "ポニ",
            "辮",
            "辫",
        )
    ) or re.search(r"(?:^|[_\-\s\.\d])(?:toufa|fa)(?:$|[_\-\s\.\d])", low):
        return "hair"
    if any(
        k in low
        for k in (
            "スカート",
            "skirt",
            "飘",
            "流苏",
            "tassel",
            "マント",
            "cape",
            "cloak",
            "裾",
            "裙",
            "cloth",
            "dress",
            "gown",
            "robe",
            "coat",
            "hem",
            "drape",
            "veil",
            "sash",
            "apron",
            "エプロン",
            "frill",
            "フリル",
            "披风",
            "腰布",
            "前垂",
        )
    ) or re.search(r"(?:^|[_\-\s\.\d])(?:qun|piao|liusu)(?:$|[_\-\s\.\d])", low):
        return "skirt"
    return "other"


def detect_model_forward_axis(bones):
    head = next((bones[c] for c in ("Head", "頭", "头") if c in bones), None)
    eyes = [
        bones[c]
        for c in ("LeftEye", "RightEye", "Eye_L", "Eye_R", "左目", "右目")
        if c in bones
    ]
    if head and eyes:
        avg_eye = sum((e.head_local for e in eyes), Vector((0.0, 0.0, 0.0))) / len(eyes)
        v = Vector((avg_eye.x - head.head_local.x, avg_eye.y - head.head_local.y, 0.0))
        if v.length > 0.005:
            return v.normalized()

    foot = next((bones[c] for c in ("FootL", "左足首D", "左足首") if c in bones), None)
    toe = next(
        (bones[c] for c in ("ToesL", "左つま先", "左足先", "左つま先D") if c in bones),
        None,
    )
    if foot and toe:
        v = Vector(
            (
                toe.head_local.x - foot.head_local.x,
                toe.head_local.y - foot.head_local.y,
                0.0,
            )
        )
        if v.length > 0.005:
            return v.normalized()

    return Vector((0.0, -1.0, 0.0))


def classify_chain_part_spatial(chain_bones, bones, fwd_dir):
    root_b = chain_bones[0]

    if is_bust_bone_spatial(root_b, bones) or any(
        is_bust_bone_name(b.name) for b in chain_bones
    ):
        return "bust"

    base_semantic = classify_spring_part(root_b.name)
    if base_semantic in ("bust", "sleeve", "strap_accessory"):
        return base_semantic

    names_low = " ".join(b.name.lower() for b in chain_bones)
    p_mid = sum((b.head_local for b in chain_bones), Vector((0.0, 0.0, 0.0))) / len(
        chain_bones
    )

    head_b = next(
        (bones[c] for c in ("Head", "頭", "头", "Neck", "首") if c in bones), None
    )
    hips_b = next(
        (bones[c] for c in ("Hips", "下半身", "腰", "Pelvis") if c in bones), None
    )
    spine_b = next(
        (bones[c] for c in ("Spine", "上半身", "Chest", "UpperChest") if c in bones),
        None,
    )

    is_head_ancestor = False
    cur = root_b.parent
    while cur:
        if cur == head_b or any(
            k in cur.name.lower() for k in ("head", "neck", "頭", "头", "首")
        ):
            is_head_ancestor = True
            break
        cur = cur.parent

    if is_head_ancestor or base_semantic in ("hair", "bangs"):
        if (
            base_semantic == "bangs"
            or any(
                k in names_low
                for k in ("front", "mae", "前_", "_前", "前髪", "髪_前", "刘海", "bang")
            )
            or re.search(r"(?:^|[_\-\s\.\d])liuhai(?:$|[_\-\s\.\d])", names_low)
        ):
            return "bangs"
        if head_b:
            fwd_off = (p_mid.x - head_b.head_local.x) * fwd_dir.x + (
                p_mid.y - head_b.head_local.y
            ) * fwd_dir.y
            if fwd_off > 0.015:
                return "bangs"
        return "hair"

    is_waist_ancestor = False
    cur = root_b.parent
    while cur:
        c_low = cur.name.lower()
        if cur in (hips_b, spine_b) or any(
            k in c_low for k in ("hips", "pelvis", "spine", "腰", "下半身", "上半身")
        ):
            is_waist_ancestor = True
            break
        cur = cur.parent

    is_skirt_candidate = base_semantic == "skirt" or (
        is_waist_ancestor
        and hips_b
        and chain_bones[-1].head_local.z < hips_b.head_local.z + 0.15
        and root_b.head_local.z >= chain_bones[-1].head_local.z - 0.05
    )

    if is_skirt_candidate:
        if any(
            k in names_low
            for k in (
                "front",
                "mae",
                "前_",
                "_前",
                "前裙",
                "前垂",
                "qun_0_0",
                "qun_0_1",
            )
        ):
            return "front_skirt"
        if any(
            k in names_low
            for k in ("back", "ushiro", "後", "后", "后裙", "披风", "cape", "マント")
        ):
            return "skirt"
        if hips_b:
            fwd_off = (p_mid.x - hips_b.head_local.x) * fwd_dir.x + (
                p_mid.y - hips_b.head_local.y
            ) * fwd_dir.y
            if fwd_off > 0.025:
                return "front_skirt"
            if fwd_off >= -0.025:
                return "side_skirt"
        return "skirt"

    return base_semantic


def call_vrm_op(op_name, **kwargs):
    op_ns = getattr(bpy.ops, "vrm", None)
    op = getattr(op_ns, op_name, None) if op_ns else None
    if op is None:
        return False
    try:
        valid_props = {p.identifier for p in op.get_rna_type().properties}
        filtered = {k: v for k, v in kwargs.items() if k in valid_props}
        return op("EXEC_DEFAULT", False, **filtered) == {"FINISHED"}
    except Exception:
        return False


def get_sb1(armature_obj):
    return armature_obj.data.vrm_addon_extension.spring_bone1


def set_enum_ci(prop_owner, prop_name, target):
    if not prop_owner or not hasattr(prop_owner, prop_name):
        return
    try:
        prop = prop_owner.bl_rna.properties.get(prop_name)
        if prop and prop.type == "ENUM":
            t_low = target.lower()
            for item in prop.enum_items:
                if item.identifier.lower() == t_low:
                    setattr(prop_owner, prop_name, item.identifier)
                    return
    except Exception:
        pass
    try:
        setattr(prop_owner, prop_name, target)
    except Exception:
        pass


def ensure_uuid(item):
    if hasattr(item, "uuid"):
        cur = getattr(item, "uuid", "")
        if not cur:
            item.uuid = uuid.uuid4().hex
        return item.uuid
    return ""


def get_bound_meshes(armature_obj):
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data or not obj.vertex_groups:
            continue
        bound = obj.parent == armature_obj or any(
            m.type == "ARMATURE" and m.object == armature_obj for m in obj.modifiers
        )
        if bound:
            meshes.append(obj)
    return meshes


def collect_weighted_bones(armature_obj):
    weighted = {}
    for obj in get_bound_meshes(armature_obj):
        idx_to_name = {vg.index: vg.name for vg in obj.vertex_groups}
        for v in obj.data.vertices:
            for g in v.groups:
                if g.weight > 0.0001 and g.group in idx_to_name:
                    bname = idx_to_name[g.group]
                    weighted[bname] = weighted.get(bname, 0) + 1
    return weighted


def _collect_bone_armature_verts(
    armature_obj, bone_names, bound_meshes, weight_thresh=0.45
):
    arm_inv = armature_obj.matrix_world.inverted()
    target_set = set(bone_names)
    pts = []
    for obj in bound_meshes:
        vg_indices = {vg.index for vg in obj.vertex_groups if vg.name in target_set}
        if not vg_indices:
            continue
        to_arm = arm_inv @ obj.matrix_world
        for v in obj.data.vertices:
            w_sum = 0.0
            for g in v.groups:
                if g.group in vg_indices:
                    w_sum += g.weight
            if w_sum >= weight_thresh:
                pts.append(to_arm @ v.co)
    return pts


def _percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def measure_bone_mesh_sphere(
    armature_obj,
    bone_name,
    bound_meshes,
    extra_bone_names=(),
    default_offset=(0.0, 0.0, 0.08),
    percentile=0.85,
    default_radius=0.085,
    min_radius=0.065,
    max_radius=0.110,
):
    bone = armature_obj.data.bones.get(bone_name)
    if not bone:
        return None

    pts = _collect_bone_armature_verts(
        armature_obj, (bone_name, *extra_bone_names), bound_meshes
    )
    if len(pts) >= 12:
        x_sym = bone.head_local.x
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        c_y = 0.5 * (min(ys) + max(ys))
        c_z = 0.5 * (min(zs) + max(zs))
        center = Vector((x_sym, c_y, c_z))

        dists = [
            (p - center).length for p in pts if (p - center).length <= max_radius * 1.5
        ]
        r_skin = _percentile(dists, percentile) if len(dists) >= 8 else default_radius
        radius = max(min_radius, min(max_radius, r_skin))
        return center, float(radius)

    center = bone.head_local + Vector(default_offset)
    center.x = bone.head_local.x
    return center, float(default_radius)


def measure_bone_mesh_capsule(
    armature_obj,
    bone_name,
    child_cands,
    bound_meshes,
    t_start=0.0,
    t_end=1.0,
    percentile=0.88,
    default_radius=0.045,
    min_radius=0.025,
    max_radius=0.14,
):
    bones = armature_obj.data.bones
    bone = bones.get(bone_name)
    if not bone:
        return None

    ch_b = next((bones[c] for c in child_cands if c in bones), None)
    if not ch_b and bone.children:
        ch_b = bone.children[0]

    p_a_raw = bone.head_local.copy()
    p_b_raw = ch_b.head_local.copy() if ch_b else bone.tail_local.copy()
    axis = p_b_raw - p_a_raw
    seg_len = axis.length
    if seg_len < 0.02:
        return None
    axis_u = axis / seg_len

    p_a = p_a_raw.lerp(p_b_raw, t_start)
    p_b = p_a_raw.lerp(p_b_raw, t_end)

    pts = _collect_bone_armature_verts(armature_obj, (bone_name,), bound_meshes)
    perp_dists = []
    for p in pts:
        v = p - p_a_raw
        t_proj = v.dot(axis_u) / seg_len
        if t_start - 0.06 <= t_proj <= t_end + 0.06:
            proj = p_a_raw + axis_u * (t_proj * seg_len)
            d = (p - proj).length
            if 0.005 <= d <= max_radius * 1.4:
                perp_dists.append(d)

    if len(perp_dists) >= 8:
        r_skin = _percentile(perp_dists, percentile)
        radius = max(min_radius, min(max_radius, r_skin))
    else:
        radius = default_radius

    return p_a, p_b, float(radius)


def _orthonormal_perp_basis(axis_u: Vector):
    ref = Vector((1.0, 0.0, 0.0)) if abs(axis_u.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    v1 = axis_u.cross(ref).normalized()
    v2 = axis_u.cross(v1).normalized()
    return v1, v2


def measure_bone_mesh_capsule_centered(
    armature_obj,
    bone_name,
    child_cands,
    bound_meshes,
    t_start=0.0,
    t_end=1.0,
    rad_t_start=0.15,
    rad_t_end=0.90,
    percentile=0.84,
    default_radius=0.048,
    min_radius=0.032,
    max_radius=0.12,
):
    bones = armature_obj.data.bones
    bone = bones.get(bone_name)
    if not bone:
        return None

    ch_b = next((bones[c] for c in child_cands if c in bones), None)
    if not ch_b and bone.children:
        ch_b = bone.children[0]

    p_a_raw = bone.head_local.copy()
    p_b_raw = ch_b.head_local.copy() if ch_b else bone.tail_local.copy()
    axis = p_b_raw - p_a_raw
    seg_len = axis.length
    if seg_len < 0.02:
        return None
    axis_u = axis / seg_len
    v1, v2 = _orthonormal_perp_basis(axis_u)

    pts = _collect_bone_armature_verts(armature_obj, (bone_name,), bound_meshes)
    if len(pts) < 12:
        return (
            p_a_raw.lerp(p_b_raw, t_start),
            p_a_raw.lerp(p_b_raw, t_end),
            float(default_radius),
        )

    def _band_bbox_center(t_lo, t_hi, fallback_t):
        u_vals = []
        w_vals = []
        for p in pts:
            d = p - p_a_raw
            t_p = d.dot(axis_u) / seg_len
            if t_lo <= t_p <= t_hi:
                u_vals.append(d.dot(v1))
                w_vals.append(d.dot(v2))
        if len(u_vals) < 6:
            return p_a_raw.lerp(p_b_raw, fallback_t)
        c_u = 0.5 * (min(u_vals) + max(u_vals))
        c_w = 0.5 * (min(w_vals) + max(w_vals))
        return p_a_raw + axis_u * (fallback_t * seg_len) + v1 * c_u + v2 * c_w

    c_lo_t = max(0.05, min(0.45, rad_t_start))
    c_hi_t = max(c_lo_t + 0.15, min(0.95, rad_t_end))
    c_top = _band_bbox_center(max(0.0, c_lo_t - 0.10), min(1.0, c_lo_t + 0.15), c_lo_t)
    c_bot = _band_bbox_center(max(0.0, c_hi_t - 0.15), min(1.0, c_hi_t + 0.10), c_hi_t)

    c_axis = c_bot - c_top
    if c_axis.length < 0.02:
        c_top = p_a_raw
        c_bot = p_b_raw

    t_top_on_bone = (c_top - p_a_raw).dot(axis_u) / seg_len
    t_bot_on_bone = (c_bot - p_a_raw).dot(axis_u) / seg_len
    span = max(0.05, t_bot_on_bone - t_top_on_bone)

    def _eval_center_at(t_bone):
        alpha = (t_bone - t_top_on_bone) / span
        return c_top.lerp(c_bot, alpha)

    p_a = _eval_center_at(t_start)
    p_b = _eval_center_at(t_end)

    perp_dists = []
    for p in pts:
        t_p = (p - p_a_raw).dot(axis_u) / seg_len
        if rad_t_start <= t_p <= rad_t_end:
            proj = _eval_center_at(t_p)
            d = (p - proj).length
            if 0.008 <= d <= max_radius * 1.4:
                perp_dists.append(d)

    if len(perp_dists) >= 8:
        r_skin = _percentile(perp_dists, percentile)
        radius = max(min_radius, min(max_radius, r_skin))
    else:
        radius = default_radius

    return p_a, p_b, float(radius)


def extract_mmd_joint_hints(rb_obj, joint_obj, part="other"):
    if part in ("front_skirt", "side_skirt", "skirt"):
        hit_radius = 0.022
    elif part == "sleeve":
        hit_radius = 0.015
    elif part in ("bangs", "hair"):
        hit_radius = 0.003
    elif part == "bust":
        hit_radius = 0.008
    else:
        hit_radius = 0.015

    mmd_sp = 0.0
    if joint_obj is not None:
        mmd_j = getattr(joint_obj, "mmd_joint", None)
        if mmd_j and hasattr(mmd_j, "spring_angular"):
            mmd_sp = sum(abs(float(x)) for x in mmd_j.spring_angular) / 3.0

    sp_norm = min(1.0, math.log10(1.0 + mmd_sp) / 2.5) if mmd_sp > 0.0 else 0.35
    return float(hit_radius), float(sp_norm)


def collect_linear_chains(roots, physics_bones):
    """
    分叉树遍历（深度优先全路径收集）：
    遇到分叉骨（如 Bone_Piao061_M 下同时有左枝和右枝），每一条路径都完整保留为独立弹簧链！
    绝不断尾，也绝不把右边扔掉导致只有左边会飘！
    """
    chains = []

    def explore(bone, path):
        current_path = path + [bone]
        phys_children = [ch for ch in bone.children if ch.name in physics_bones]

        if not phys_children:
            # 尝试接续 1 节无刚体的末端骨（如果有）
            tip_children = [
                ch
                for ch in bone.children
                if ch.name not in physics_bones and not ch.children
            ]
            if tip_children:
                for tip in tip_children:
                    chains.append(current_path + [tip])
            else:
                chains.append(current_path)
            return

        for ch in phys_children:
            explore(ch, current_path)

    for r in roots:
        explore(r, [])

    # 规范化：去重完全相同的整链
    unique_chains = []
    seen = set()
    for ch in chains:
        key = tuple(b.name for b in ch)
        if key not in seen:
            seen.add(key)
            unique_chains.append(ch)

    return unique_chains


def collect_extra_weighted_bust_chains(bones, weighted_bones, already_in_chains):
    torso_and_limb_tips = [
        bones[c]
        for c in (
            "Head",
            "Neck",
            "頭",
            "头",
            "首",
            "左腕",
            "右腕",
            "UpperArmL",
            "UpperArmR",
        )
        if c in bones
    ]
    bust_cands = set()
    for b in bones:
        if b.name in already_in_chains:
            continue
        if weighted_bones.get(b.name, 0) <= 0:
            continue
        if not (is_bust_bone_spatial(b, bones) or is_bust_bone_name(b.name)):
            continue
        if any(is_ancestor(tip, b) or tip == b for tip in torso_and_limb_tips):
            continue
        bust_cands.add(b.name)

    if not bust_cands:
        return []

    roots = [
        bones[bn]
        for bn in bust_cands
        if bones[bn].parent is None or bones[bn].parent.name not in bust_cands
    ]
    return collect_linear_chains(roots, bust_cands)


def point_segment_distance(p, a, b):
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length


def create_vrm1_collider_entry(armature_obj, bone_name):
    sb1 = get_sb1(armature_obj)
    before_len = len(sb1.colliders)
    ok = call_vrm_op(
        "add_spring_bone1_collider",
        armature_object_name=armature_obj.name,
        armature_name=armature_obj.name,
        bone_name=bone_name,
    )
    sb1 = get_sb1(armature_obj)
    col = (
        sb1.colliders[-1]
        if (ok and len(sb1.colliders) > before_len)
        else sb1.colliders.add()
    )
    ensure_uuid(col)

    if hasattr(col, "bpy_object") and col.bpy_object is None:
        empty = bpy.data.objects.new(f"VRM_Collider_{bone_name}", None)
        empty.empty_display_type = "SPHERE"
        empty.hide_render = True
        bpy.context.scene.collection.objects.link(empty)
        empty.parent = armature_obj
        empty.parent_type = "BONE"
        empty.parent_bone = bone_name
        col.bpy_object = empty

    if hasattr(col, "node") and hasattr(col.node, "bone_name"):
        col.node.bone_name = bone_name
    return col


def probe_bone_collider_basis(col, armature_obj, bone_name, is_capsule, cache):
    key = (bone_name, "Capsule" if is_capsule else "Sphere")
    if key in cache:
        return cache[key]

    if not hasattr(col, "bpy_object") or col.bpy_object is None:
        bone = armature_obj.data.bones.get(bone_name)
        bw = armature_obj.matrix_world @ bone.matrix_local
        res = (bw.translation.copy(), bw.to_3x3().inverted())
        cache[key] = res
        return res

    vl = bpy.context.view_layer
    if is_capsule:
        set_enum_ci(col, "shape_type", "Capsule")
        col.shape.capsule.offset = (0.0, 0.0, 0.0)
        col.shape.capsule.tail = (0.0, 0.0, 0.05)
    else:
        set_enum_ci(col, "shape_type", "Sphere")
        col.shape.sphere.offset = (0.0, 0.0, 0.0)
    vl.update()
    o0 = col.bpy_object.matrix_world.translation.copy()

    cols_mat = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        if is_capsule:
            col.shape.capsule.offset = axis
        else:
            col.shape.sphere.offset = axis
        vl.update()
        cols_mat.append(col.bpy_object.matrix_world.translation - o0)

    basis = Matrix((cols_mat[0], cols_mat[1], cols_mat[2])).transposed()
    if abs(basis.determinant()) < 1e-8:
        bone = armature_obj.data.bones.get(bone_name)
        basis_inv = (armature_obj.matrix_world @ bone.matrix_local).to_3x3().inverted()
    else:
        basis_inv = basis.inverted()

    cache[key] = (o0, basis_inv)
    return o0, basis_inv


def reset_rest_pose_and_ground(armature_obj, bound_meshes=None, ground_to_zero=True):
    if not armature_obj or armature_obj.type != "ARMATURE":
        return 0.0

    if armature_obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    if bound_meshes is None:
        bound_meshes = [
            o
            for o in bpy.data.objects
            if o.type == "MESH"
            and o.data
            and (
                o.parent == armature_obj
                or any(
                    m.type == "ARMATURE" and m.object == armature_obj
                    for m in o.modifiers
                )
            )
        ]

    if armature_obj.pose:
        for pb in armature_obj.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)

    target_objs = [armature_obj] + bound_meshes
    for obj in target_objs:
        obj.hide_viewport = False
        obj.hide_select = False
        obj.select_set(True)
        if obj.type == "MESH" and obj.data and obj.data.users > 1:
            obj.data = obj.data.copy()

    bpy.context.view_layer.objects.active = armature_obj
    try:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception:
        pass

    for obj in target_objs:
        obj.select_set(False)

    if not ground_to_zero or not bound_meshes:
        print(
            "   👟 [Rest Pose 重置] 已应用 Transform，保持原始坐标不进行 Z 轴抬升/下沉。"
        )
        return 0.0

    bones = armature_obj.data.bones
    foot_nodes = []
    foot_cands = (
        "FootL",
        "FootR",
        "Foot_L",
        "Foot_R",
        "Foot.L",
        "Foot.R",
        "foot_l",
        "foot_r",
        "foot.L",
        "foot.R",
        "左足首D",
        "右足首D",
        "足首D.L",
        "足首D.R",
        "左足首",
        "右足首",
        "足首.L",
        "足首.R",
        "左足D",
        "右足D",
        "足D.L",
        "足D.R",
        "左足",
        "右足",
        "足.L",
        "足.R",
        "AnkleL",
        "AnkleR",
        "ankle_l",
        "ankle_r",
        "Bip001 L Foot",
        "Bip001 R Foot",
    )
    for fname in foot_cands:
        b = bones.get(fname)
        if b:
            head_w = armature_obj.matrix_world @ b.head_local
            foot_nodes.append(head_w)

    arm_inv = armature_obj.matrix_world.inverted()
    candidate_zs = []

    for m in bound_meshes:
        m_name_low = m.name.lower()
        if any(k in m_name_low for k in ("shadow", "影", "dummy", "ground", "floor")):
            continue

        n = len(m.data.vertices)
        if n == 0:
            continue
        co = np.empty(n * 3, dtype=np.float32)
        m.data.vertices.foreach_get("co", co)
        pts = co.reshape(-1, 3)

        mat_arm = np.array(arm_inv @ m.matrix_world, dtype=np.float32)
        pts_arm = pts @ mat_arm[:3, :3].T + mat_arm[:3, 3]

        if foot_nodes:
            shoe_mask = np.zeros(n, dtype=bool)
            for f_pos in foot_nodes:
                dx = pts_arm[:, 0] - f_pos.x
                dy = pts_arm[:, 1] - f_pos.y
                dz_f = pts_arm[:, 2] - f_pos.z
                near_foot = (
                    (dx * dx + dy * dy <= 0.15 * 0.15)
                    & (dz_f >= -0.20)
                    & (dz_f <= 0.05)
                )
                shoe_mask |= near_foot

            shoe_zs = pts_arm[shoe_mask, 2]
            if len(shoe_zs) > 0:
                candidate_zs.append(float(np.min(shoe_zs)))
        else:
            candidate_zs.append(float(np.min(pts_arm[:, 2])))

    if not candidate_zs:
        return 0.0

    shoe_min_z = min(candidate_zs)
    dz = -shoe_min_z

    if abs(dz) < 0.002:
        print("   👟 [精准接地] 真实鞋底已完美踩在 Z=0.0 地面，无视背部披纱。")
        return 0.0

    world_shift = Vector((0.0, 0.0, dz))

    arm_shift = armature_obj.matrix_world.inverted().to_3x3() @ world_shift
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in armature_obj.data.edit_bones:
        eb.head += arm_shift
        eb.tail += arm_shift
    bpy.ops.object.mode_set(mode="OBJECT")

    for m in bound_meshes:
        n = len(m.data.vertices)
        if n == 0:
            continue
        local_shift = m.matrix_world.inverted().to_3x3() @ world_shift
        shift_arr = np.array(
            [local_shift.x, local_shift.y, local_shift.z], dtype=np.float32
        )

        co = np.empty(n * 3, dtype=np.float32)
        m.data.vertices.foreach_get("co", co)
        co.reshape(-1, 3)[:] += shift_arr
        m.data.vertices.foreach_set("co", co)

        if m.data.shape_keys:
            for kb in m.data.shape_keys.key_blocks:
                k_co = np.empty(n * 3, dtype=np.float32)
                kb.data.foreach_get("co", k_co)
                k_co.reshape(-1, 3)[:] += shift_arr
                kb.data.foreach_set("co", k_co)

        m.data.update()

    print(
        f"   👟 [精准鞋底接地] 已过滤背后拖地披纱，将真实鞋底最低点 ({shoe_min_z:+.4f}m) 精准对齐 Z=0.0"
    )
    return dz
