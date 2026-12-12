import math
import re

import bpy
from mathutils import Vector

from step2_shapekey import get_armature_and_shape_meshes
from utils.skeleton_utils import collect_weighted_bone_names, get_bound_meshes


def is_mouth_key(name: str) -> bool:
    low = name.lower()
    return any(
        kw in low for kw in ["mouth", "lip", "talk", "口", "嘴", "歯", "牙", "舌"]
    )


def is_eye_closing_key(name: str) -> bool:
    low = name.lower()
    return any(
        kw in low
        for kw in [
            "close",
            "blink",
            "wink",
            "smile",
            "まばたき",
            "ウィンク",
            "ウインク",
            "笑い",
            "にこり",
            "眨眼",
            "闭眼",
            "閉眼",
        ]
    )


def get_key_weight(key_name: str, is_vrm0: bool) -> float:
    w = 1.0
    return round(w * 100.0, 2) if is_vrm0 else w


def strip_category_prefix(name: str) -> str:
    s = re.sub(
        r"^[【\[（(](?:口|嘴|眼|目|眉|顔|顏|脸|表情|lip|mouth|eye|face)[】\]）)]\s*",
        "",
        name,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"^(?:口|嘴|眼|目|眉|顔|顏|脸|表情)[_\-:\s]+", "", s, flags=re.IGNORECASE
    )
    return s.strip()


def match_keys_in_meshes(
    mesh_objs,
    exact_names=(),
    substrings=(),
    exclude_substrings=(),
    exclude_exact=(),
    prefer_first_per_mesh=True,
):
    results = []
    exact_rank = {e.lower(): idx for idx, e in enumerate(exact_names)}
    subs_low = [s.lower() for s in substrings]
    excl_low = [e.lower() for e in exclude_substrings]
    excl_exact_low = {e.lower() for e in exclude_exact}

    for mesh_obj in mesh_objs:
        if not mesh_obj.data or not mesh_obj.data.shape_keys:
            continue
        mesh_hits = []
        for kb in mesh_obj.data.shape_keys.key_blocks:
            k_low = kb.name.lower()
            k_clean_low = strip_category_prefix(kb.name).lower()
            if k_low in ["basis", "base", "基础", "ベース"]:
                continue
            if k_low in excl_exact_low or k_clean_low in excl_exact_low:
                continue
            if any(ex in k_low for ex in excl_low):
                continue

            if k_low in exact_rank or k_clean_low in exact_rank:
                rank = exact_rank.get(k_low, exact_rank.get(k_clean_low, 999))
                mesh_hits.append((0, rank, len(kb.name), kb.name))
            else:
                sub_hit = next(
                    (
                        idx
                        for idx, sub in enumerate(subs_low)
                        if sub in k_low or sub in k_clean_low
                    ),
                    None,
                )
                if sub_hit is not None:
                    mesh_hits.append((1, sub_hit, len(kb.name), kb.name))

        if mesh_hits:
            mesh_hits.sort()
            if prefer_first_per_mesh:
                results.append((mesh_obj, mesh_hits[0][3]))
            else:
                for _, _, _, k_name in mesh_hits:
                    results.append((mesh_obj, k_name))

    return results


def set_vrm0_preset_safe(group, preset_name):
    try:
        prop = group.bl_rna.properties.get("preset_name")
        if prop and prop.type == "ENUM":
            valid = {item.identifier for item in prop.enum_items}
            if preset_name in valid:
                group.preset_name = preset_name
                return
    except Exception:
        pass
    group.preset_name = "unknown"


def set_vrm1_bind_node(bind, mesh_obj):
    if hasattr(bind.node, "mesh_object_name"):
        bind.node.mesh_object_name = mesh_obj.name
    if hasattr(bind.node, "bpy_object"):
        try:
            bind.node.bpy_object = mesh_obj
        except Exception:
            pass


def set_vrm1_override(expr_item, attr_name, target_value="block"):
    if not hasattr(expr_item, attr_name):
        return
    try:
        prop = expr_item.bl_rna.properties.get(attr_name)
        if prop and prop.type == "ENUM":
            for item in prop.enum_items:
                if item.identifier.lower() == target_value.lower():
                    setattr(expr_item, attr_name, item.identifier)
                    return
    except Exception:
        pass


def set_enum_ci(prop_owner, prop_name, target_value):
    if not prop_owner or not hasattr(prop_owner, prop_name):
        return False
    try:
        prop = prop_owner.bl_rna.properties.get(prop_name)
        if prop and prop.type == "ENUM":
            t_low = target_value.lower()
            for item in prop.enum_items:
                if item.identifier.lower() == t_low:
                    setattr(prop_owner, prop_name, item.identifier)
                    return True
    except Exception:
        pass
    try:
        setattr(prop_owner, prop_name, target_value)
        return True
    except Exception:
        return False


def is_mesh_bound_to_armature(obj, armature_obj):
    if obj.parent == armature_obj:
        return True
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.object == armature_obj:
            return True
    return False


def normalize_eye_bones_orientation(armature_obj, bound_meshes):
    """
    修复 MMD 眼骨乱晃的核心：
    1. MMD 眼骨原来的 tail 经常朝向奇怪的方向或带有畸形 Roll 角，导致 VRM LookAt 旋转轴错乱（往左看变成斜翻白眼）。
    2. MMD 二次元眼睛是平面贴片，若眼骨 head 贴在瞳孔表面，转眼时瞳孔会飞出眼眶；将其轴心适度向脑后深处微调，并将骨骼统一朝向正前方 (-Y)、Roll=0。
    """
    bones = armature_obj.data.bones
    if "LeftEye" not in bones and "RightEye" not in bones:
        return

    arm_inv = armature_obj.matrix_world.inverted()
    eye_vertex_centers = {}

    for eye_name in ("LeftEye", "RightEye"):
        pts_arm = []
        for mesh_obj in bound_meshes:
            if not mesh_obj.data or not mesh_obj.vertex_groups:
                continue
            vg = mesh_obj.vertex_groups.get(eye_name)
            if not vg:
                continue
            vg_idx = vg.index
            to_arm = arm_inv @ mesh_obj.matrix_world
            for v in mesh_obj.data.vertices:
                for g in v.groups:
                    if g.group == vg_idx and g.weight > 0.1:
                        pts_arm.append(to_arm @ v.co)
                        break
        if pts_arm:
            center = sum(pts_arm, Vector((0.0, 0.0, 0.0))) / len(pts_arm)
            eye_vertex_centers[eye_name] = center

    prev_active = bpy.context.view_layer.objects.active
    prev_mode = armature_obj.mode if prev_active == armature_obj else "OBJECT"

    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = armature_obj.data.edit_bones

    for eye_name in ("LeftEye", "RightEye"):
        if eye_name not in eb:
            continue
        b = eb[eye_name]
        # 如果眼骨 head 离瞳孔网格表面太近（< 8mm），把旋转枢轴往脑后（+Y）挪到瞳孔后方 18mm 处，防止平面眼旋转脱眶
        if eye_name in eye_vertex_centers:
            v_center = eye_vertex_centers[eye_name]
            # MMD / Blender 标准正前方是 -Y，脑后是 +Y
            depth_behind_pupil = b.head.y - v_center.y
            if depth_behind_pupil < 0.008 or depth_behind_pupil > 0.045:
                b.head.x = v_center.x
                b.head.z = v_center.z
                b.head.y = v_center.y + 0.018

        # 强制将眼骨指向正前方 (-Y) 或垂直向上 (+Z) 并清零 Roll，保证 VRM 骨骼空间旋转轴 100% 正交不歪斜
        b.tail = b.head + Vector((0.0, -0.03, 0.0))
        b.roll = 0.0

    bpy.ops.object.mode_set(
        mode=prev_mode if prev_mode in ("OBJECT", "EDIT", "POSE") else "OBJECT"
    )
    if prev_active:
        bpy.context.view_layer.objects.active = prev_active


def configure_vrm_look_at(armature_obj, look_expr_pairs):
    """配置 VRM 1.0 LookAt 与 VRM 0.x 视线参数（彻底杜绝眼球乱飞与双重叠加）"""
    ext = getattr(armature_obj.data, "vrm_addon_extension", None)
    if not ext:
        return

    bound_meshes = get_bound_meshes(armature_obj)
    weighted = collect_weighted_bone_names(armature_obj, bound_meshes=bound_meshes)

    bones = armature_obj.data.bones
    head_b = bones.get("Head")
    eye_l_b = bones.get("LeftEye")
    eye_r_b = bones.get("RightEye")
    w_eye_l = weighted.get("LeftEye", 0)
    w_eye_r = weighted.get("RightEye", 0)

    has_eye_bones = bool(eye_l_b and eye_r_b)
    has_weighted_eyes = bool(has_eye_bones and (w_eye_l > 0 or w_eye_r > 0))
    has_look_exprs = any(bool(p) for p in look_expr_pairs)

    # 优先规则：
    # 1. 如果原模型自带原生视线形态键 (has_look_exprs)，用 expression 模式最稳
    # 2. 否则如果模型有眼骨权重，规范化眼骨轴向并使用 bone 模式，且严格限制旋转角度在 4~5 度以内
    if has_look_exprs:
        look_type = "expression"
    elif has_weighted_eyes:
        normalize_eye_bones_orientation(armature_obj, bound_meshes)
        bones = armature_obj.data.bones
        head_b = bones.get("Head")
        eye_l_b = bones.get("LeftEye")
        eye_r_b = bones.get("RightEye")
        look_type = "bone"
    else:
        look_type = "bone"

    if head_b and eye_l_b and eye_r_b:
        eye_mid = (eye_l_b.head_local + eye_r_b.head_local) * 0.5
        off_vec = eye_mid - head_b.head_local
    else:
        off_vec = Vector((0.0, -0.06, 0.06))

    look_at = getattr(ext.vrm1, "look_at", None) if hasattr(ext, "vrm1") else None
    if look_at is not None:
        if hasattr(look_at, "type"):
            set_enum_ci(look_at, "type", look_type)
        elif hasattr(look_at, "look_at_type"):
            set_enum_ci(look_at, "look_at_type", look_type)

        if hasattr(look_at, "offset_from_head_bone"):
            look_at.offset_from_head_bone = (
                float(off_vec.x),
                float(off_vec.y),
                float(off_vec.z),
            )

        # 关键修复：二次元平面眼在 bone 模式下绝对不能给 10 度！
        # 水平控制在 5 度，上下控制在 3.5 度，眼神自然灵动且绝不穿模乱飞
        if look_type == "bone":
            scale_map = {
                "range_map_horizontal_inner": (45.0, 5.0),
                "range_map_horizontal_outer": (45.0, 5.0),
                "range_map_vertical_down": (45.0, 3.5),
                "range_map_vertical_up": (45.0, 3.5),
            }
        else:
            scale_map = {
                "range_map_horizontal_inner": (45.0, 1.0),
                "range_map_horizontal_outer": (45.0, 1.0),
                "range_map_vertical_down": (45.0, 1.0),
                "range_map_vertical_up": (45.0, 1.0),
            }

        for rm_name, (in_max, out_sc) in scale_map.items():
            rm = getattr(look_at, rm_name, None)
            if rm is not None:
                if hasattr(rm, "input_max_value"):
                    rm.input_max_value = in_max
                if hasattr(rm, "output_scale"):
                    rm.output_scale = out_sc

    fp0 = getattr(ext.vrm0, "first_person", None) if hasattr(ext, "vrm0") else None
    if fp0 is not None:
        if hasattr(fp0, "look_at_type_name"):
            set_enum_ci(
                fp0,
                "look_at_type_name",
                "Bone" if look_type == "bone" else "BlendShape",
            )
        if hasattr(fp0, "first_person_bone") and hasattr(
            fp0.first_person_bone, "bone_name"
        ):
            if head_b:
                fp0.first_person_bone.bone_name = head_b.name
        if hasattr(fp0, "first_person_bone_offset"):
            fp0.first_person_bone_offset = (
                float(off_vec.x),
                float(off_vec.y),
                float(off_vec.z),
            )
        # VRM 0.x 同样限制眼骨旋转度数
        if look_type == "bone":
            for curve_name, max_deg in (
                ("look_at_horizontal_inner", 5.0),
                ("look_at_horizontal_outer", 5.0),
                ("look_at_vertical_down", 3.5),
                ("look_at_vertical_up", 3.5),
            ):
                curve = getattr(fp0, curve_name, None)
                if curve is not None:
                    if hasattr(curve, "x_range"):
                        curve.x_range = 45.0
                    if hasattr(curve, "y_range"):
                        curve.y_range = max_deg

    print(
        f"   👀 [LookAt 绑定] mode={look_type} | "
        f"眼骨=({eye_l_b.name if eye_l_b else 'None'}[{w_eye_l}v], "
        f"{eye_r_b.name if eye_r_b else 'None'}[{w_eye_r}v]) | "
        f"原生视线形态键={sum(1 for p in look_expr_pairs if p)}/4 | "
        f"offset=({off_vec.x:.3f}, {off_vec.y:.3f}, {off_vec.z:.3f})"
    )


def run(bind_expressions: bool = True):
    print(">>> [步骤 3/4] 开始将标准表情与视线绑定到 VRM 系统中...")

    armature_obj, mesh_objs = get_armature_and_shape_meshes()
    if not armature_obj:
        print("⚠️ 警告：未找到骨骼，跳过 VRM 绑定。")
        return

    ext = getattr(armature_obj.data, "vrm_addon_extension", None)
    if not ext:
        print("⚠️ 警告：未开启 VRM 插件，跳过绑定。")
        return

    ext.spec_version = "1.0"

    bound_pairs_set = set()
    matched_presets = 0
    look_up_pairs = []
    look_down_pairs = []
    look_left_pairs = []
    look_right_pairs = []

    if bind_expressions:
        all_keys = [
            kb.name
            for m in mesh_objs
            for kb in m.data.shape_keys.key_blocks
            if kb.name.lower() not in ("basis", "base", "基础", "ベース")
        ]
        print(f"   📝 [原始形态键总览({len(all_keys)}个)] {all_keys}")

        neutral_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "neutral",
                "通常",
                "真顔",
                "無表情",
                "无表情",
                "normal",
                "default",
            ),
            substrings=(),
            prefer_first_per_mesh=True,
        )

        lip_a = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "あ",
                "あ1",
                "あ2",
                "A",
                "aa",
                "ah",
                "Mouth_A",
                "M_A",
                "Lip_A",
                "vrc.v_aa",
                "啊",
                "阿",
                "张嘴",
                "张口",
                "开口",
            ),
            substrings=(
                "Mouth_A",
                "Lip_A",
                "v_aa",
                "口あ",
                "あ2",
                "张嘴",
                "张口",
                "开口",
            ),
            exclude_substrings=("あご", "あせ", "あわ", "怒", "angry"),
            prefer_first_per_mesh=True,
        )
        lip_i = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "い",
                "い1",
                "I",
                "ih",
                "Mouth_I",
                "M_I",
                "Lip_I",
                "vrc.v_ih",
                "一",
                "衣",
                "伊",
            ),
            substrings=("Mouth_I", "Lip_I", "v_ih", "口い"),
            exclude_substrings=("いろ", "いか", "怒"),
            prefer_first_per_mesh=True,
        )
        lip_u = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "う",
                "う1",
                "U",
                "ou",
                "Mouth_U",
                "M_U",
                "Lip_U",
                "vrc.v_ou",
                "呜",
                "乌",
            ),
            substrings=("Mouth_U", "Lip_U", "v_ou", "口う", "嘟嘴"),
            exclude_substrings=("うで", "うら"),
            prefer_first_per_mesh=True,
        )
        lip_e = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "え",
                "え1",
                "E",
                "ee",
                "eh",
                "Mouth_E",
                "M_E",
                "Lip_E",
                "vrc.v_ee",
                "哎",
                "诶",
            ),
            substrings=("Mouth_E", "Lip_E", "v_ee", "口え"),
            exclude_substrings=("えり", "えがお"),
            prefer_first_per_mesh=True,
        )
        lip_o = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "お",
                "お1",
                "O",
                "oh",
                "Mouth_O",
                "M_O",
                "Lip_O",
                "vrc.v_oh",
                "哦",
                "喔",
            ),
            substrings=("Mouth_O", "Lip_O", "v_oh", "口お"),
            exclude_substrings=("おこ", "おど"),
            prefer_first_per_mesh=True,
        )

        blink_all = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "まばたき",
                "まばたき2",
                "両目",
                "目閉じ",
                "blink",
                "Eye_Blink",
                "Eye_Close",
                "眨眼",
                "闭眼",
                "閉眼",
                "双眼",
            ),
            substrings=(
                "まばたき",
                "目閉じ",
                "Eye_Blink",
                "Eye_Close",
                "眨眼",
                "闭眼",
                "閉眼",
            ),
            exclude_substrings=("_L", "_R", "右", "左", "left", "right", "笑", "smile"),
            prefer_first_per_mesh=True,
        )
        blink_l = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "ウィンク",
                "ウィンク左",
                "ウインク",
                "ウインク左",
                "blink_l",
                "blink_left",
                "wink_l",
                "Eye_Blink_L",
                "左眨眼",
                "左闭眼",
            ),
            substrings=(
                "ウィンク",
                "ウインク",
                "blink_l",
                "wink_l",
                "Eye_Blink_L",
                "Eye_Close_L",
                "左眨眼",
                "左闭眼",
            ),
            exclude_substrings=("右", "_R", "right", "２", "2"),
            prefer_first_per_mesh=True,
        )
        blink_r = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "ウィンク右",
                "ウィンク２",
                "ウィンク2",
                "ウインク右",
                "ウインク２",
                "ウインク2",
                "blink_r",
                "blink_right",
                "wink_r",
                "Eye_Blink_R",
                "右眨眼",
                "右闭眼",
            ),
            substrings=(
                "ウィンク右",
                "ウィンク2",
                "ウィンク２",
                "ウインク右",
                "ウインク2",
                "ウインク２",
                "blink_r",
                "wink_r",
                "Eye_Blink_R",
                "Eye_Close_R",
                "右眨眼",
                "右闭眼",
            ),
            prefer_first_per_mesh=True,
        )

        # 只匹配模型真正自带的原生视线形态键，绝不人工伪造烘焙！（否则与眼骨双重叠加必乱晃）
        look_excl = (
            "blink",
            "wink",
            "ウィンク",
            "ウインク",
            "まばたき",
            "眉",
            "brow",
            "close",
            "笑",
            "怒",
            "口",
            "lip",
        )
        look_up_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "look_up",
                "lookup",
                "vrc.look_up",
                "EyeLookUp",
                "Eye_Look_Up",
                "Eye_Up",
                "目上",
                "上目",
                "視線上",
                "视线上",
                "瞳上",
            ),
            substrings=(
                "look_up",
                "lookup",
                "EyeLookUp",
                "Eye_Up",
                "視線上",
                "视线上",
                "目上",
            ),
            exclude_substrings=look_excl,
            prefer_first_per_mesh=True,
        )
        look_down_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "look_down",
                "lookdown",
                "vrc.look_down",
                "EyeLookDown",
                "Eye_Look_Down",
                "Eye_Down",
                "目下",
                "下目",
                "視線下",
                "视线下",
                "瞳下",
            ),
            substrings=(
                "look_down",
                "lookdown",
                "EyeLookDown",
                "Eye_Down",
                "視線下",
                "视线下",
                "目下",
            ),
            exclude_substrings=look_excl,
            prefer_first_per_mesh=True,
        )
        look_left_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "look_left",
                "lookleft",
                "vrc.look_left",
                "EyeLookLeft",
                "Eye_Look_Left",
                "Eye_Left",
                "目左",
                "視線左",
                "视线左",
                "瞳左",
            ),
            substrings=(
                "look_left",
                "lookleft",
                "EyeLookLeft",
                "Eye_Left",
                "視線左",
                "视线左",
                "目左",
            ),
            exclude_substrings=look_excl,
            prefer_first_per_mesh=True,
        )
        look_right_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "look_right",
                "lookright",
                "vrc.look_right",
                "EyeLookRight",
                "Eye_Look_Right",
                "Eye_Right",
                "目右",
                "視線右",
                "视线右",
                "瞳右",
            ),
            substrings=(
                "look_right",
                "lookright",
                "EyeLookRight",
                "Eye_Right",
                "視線右",
                "视线右",
                "目右",
            ),
            exclude_substrings=look_excl,
            prefer_first_per_mesh=True,
        )

        # 如果 4 个方向不全，干脆全走眼骨驱动，防止半残形态键导致单边斜视
        if not (
            look_up_pairs and look_down_pairs and look_left_pairs and look_right_pairs
        ):
            look_up_pairs = []
            look_down_pairs = []
            look_left_pairs = []
            look_right_pairs = []

        joy_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "笑い",
                "笑顔",
                "にこり",
                "にっこり",
                "happy",
                "joy",
                "smile",
                "笑",
                "微笑",
                "开心",
                "高兴",
            ),
            substrings=(
                "笑い",
                "笑顔",
                "にこり",
                "Eye_Smile",
                "Happy",
                "Joy",
                "Smile",
                "开心",
                "微笑",
            ),
            exclude_substrings=("右", "左", "_L", "_R", "目"),
            prefer_first_per_mesh=True,
        )
        if not joy_pairs:
            joy_pairs = match_keys_in_meshes(
                mesh_objs,
                exact_names=("笑い目", "にこり"),
                substrings=("笑い", "にこり"),
                prefer_first_per_mesh=True,
            )
        joy_used = [k for _, k in joy_pairs]

        fun_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "楽しい",
                "楽",
                "ほほえみ",
                "微笑み",
                "微笑",
                "にこり",
                "にこり2",
                "にっこり",
                "笑い目",
                "うっとり",
                "慈愛",
                "和み",
                "なごみ",
                "穏やか",
                "relaxed",
                "fun",
                "relax",
                "calm",
                "放松",
                "愉快",
            ),
            substrings=(
                "楽しい",
                "ほほえみ",
                "微笑",
                "にこり",
                "うっとり",
                "慈愛",
                "なごみ",
                "和み",
                "Relax",
                "Fun",
                "放松",
            ),
            exclude_substrings=("mouth", "lip", "口", "嘴", "右", "左", "_L", "_R"),
            exclude_exact=joy_used,
            prefer_first_per_mesh=True,
        )

        angry_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=("怒り", "おこ", "angry", "生气", "愤怒", "怒"),
            substrings=("怒り", "おこ", "Angry", "生气", "愤怒"),
            exclude_substrings=("右", "左", "_L", "_R"),
            prefer_first_per_mesh=True,
        )
        sorrow_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "悲しい",
                "悲しみ",
                "悲しむ",
                "悲し",
                "哀",
                "困る",
                "困り",
                "sorrow",
                "sad",
                "悲伤",
                "伤心",
                "难过",
                "委屈",
            ),
            substrings=(
                "悲しい",
                "悲しみ",
                "悲しむ",
                "悲し",
                "Sorrow",
                "Sad",
                "悲伤",
                "伤心",
                "难过",
                "委屈",
                "困る",
                "困り",
            ),
            exclude_substrings=("右", "左", "_L", "_R"),
            prefer_first_per_mesh=True,
        )
        surprised_pairs = match_keys_in_meshes(
            mesh_objs,
            exact_names=(
                "びっくり",
                "驚き",
                "驚",
                "見開き",
                "surprised",
                "surprise",
                "惊讶",
                "吃惊",
                "惊",
            ),
            substrings=("びっくり", "驚き", "Surprise", "Shock", "惊讶", "吃惊"),
            exclude_substrings=("右", "左", "_L", "_R"),
            prefer_first_per_mesh=True,
        )

        STANDARD_MAP_VRM0 = {
            "neutral": neutral_pairs,
            "a": lip_a,
            "i": lip_i,
            "u": lip_u,
            "e": lip_e,
            "o": lip_o,
            "blink": blink_all,
            "blink_l": blink_l,
            "blink_r": blink_r,
            "lookup": look_up_pairs,
            "lookdown": look_down_pairs,
            "lookleft": look_left_pairs,
            "lookright": look_right_pairs,
            "joy": joy_pairs,
            "angry": angry_pairs,
            "sorrow": sorrow_pairs,
            "fun": fun_pairs,
        }

        STANDARD_MAP_VRM1 = {
            "neutral": neutral_pairs,
            "aa": lip_a,
            "ih": lip_i,
            "ou": lip_u,
            "ee": lip_e,
            "oh": lip_o,
            "blink": blink_all,
            "blink_left": blink_l,
            "blink_right": blink_r,
            "look_up": look_up_pairs,
            "look_down": look_down_pairs,
            "look_left": look_left_pairs,
            "look_right": look_right_pairs,
            "happy": joy_pairs,
            "angry": angry_pairs,
            "sad": sorrow_pairs,
            "relaxed": fun_pairs,
            "surprised": surprised_pairs,
        }

        for preset_name, pairs in STANDARD_MAP_VRM1.items():
            if pairs:
                matched_presets += 1
                print(f"   🎭 [映射] {preset_name} -> {[k for _, k in pairs]}")
            for m_obj, k_name in pairs:
                bound_pairs_set.add((m_obj.name, k_name))

        if not neutral_pairs:
            print("   ℹ️ [预设] neutral 使用网格默认 Basis 状态（不绑定冗余空形态键）")

        if hasattr(ext, "vrm0") and hasattr(ext.vrm0, "blend_shape_master"):
            vrm0_groups = ext.vrm0.blend_shape_master.blend_shape_groups
            vrm0_groups.clear()

            for preset_name, pairs in STANDARD_MAP_VRM0.items():
                if not pairs:
                    continue
                group = vrm0_groups.add()
                group.name = preset_name
                set_vrm0_preset_safe(group, preset_name)
                for m_obj, k_name in pairs:
                    bind = group.binds.add()
                    bind.mesh.mesh_object_name = m_obj.name
                    bind.index = k_name
                    bind.weight = get_key_weight(k_name, is_vrm0=True)

            if surprised_pairs:
                group = vrm0_groups.add()
                group.name = "surprised"
                set_vrm0_preset_safe(group, "unknown")
                for m_obj, k_name in surprised_pairs:
                    bind = group.binds.add()
                    bind.mesh.mesh_object_name = m_obj.name
                    bind.index = k_name
                    bind.weight = get_key_weight(k_name, is_vrm0=True)

        if hasattr(ext, "vrm1") and hasattr(ext.vrm1, "expressions"):
            vrm1_p = ext.vrm1.expressions.preset
            for preset_attr, pairs in STANDARD_MAP_VRM1.items():
                if not hasattr(vrm1_p, preset_attr):
                    continue
                expr_item = getattr(vrm1_p, preset_attr)
                if hasattr(expr_item, "morph_target_binds"):
                    expr_item.morph_target_binds.clear()
                    for m_obj, k_name in pairs:
                        bind = expr_item.morph_target_binds.add()
                        set_vrm1_bind_node(bind, m_obj)
                        bind.index = k_name
                        bind.weight = get_key_weight(k_name, is_vrm0=False)

                    if preset_attr in ("happy", "relaxed") or any(
                        is_eye_closing_key(k) for _, k in pairs
                    ):
                        if preset_attr not in ("blink", "blink_left", "blink_right"):
                            set_vrm1_override(expr_item, "override_blink", "block")
                    if preset_attr == "surprised" and any(
                        is_mouth_key(k) for _, k in pairs
                    ):
                        set_vrm1_override(expr_item, "override_mouth", "block")

            if hasattr(ext.vrm1.expressions, "custom"):
                ext.vrm1.expressions.custom.clear()
    else:
        print("   ℹ️ [测试模式] 已关闭表情形态键绑定 (bind_expressions=False)")

    configure_vrm_look_at(
        armature_obj,
        (look_up_pairs, look_down_pairs, look_left_pairs, look_right_pairs),
    )

    print(
        f"✅ [步骤 3/4] 表情与视线绑定完成！共绑定 {matched_presets} 个有效表情预设，保护 {len(bound_pairs_set)} 个核心形态键。"
    )

    print(">>> [步骤 3.5/4] 开始清理未调用的冗余形态键与 NLA 动画...")

    valid_mesh_names = {m.name for m in mesh_objs}
    for obj in list(bpy.data.objects):
        if obj.type == "MESH" and obj.name not in valid_mesh_names:
            if not is_mesh_bound_to_armature(obj, armature_obj):
                bpy.data.objects.remove(obj, do_unlink=True)

    for mesh_obj in mesh_objs:
        if not mesh_obj.data or not mesh_obj.data.shape_keys:
            continue
        key_blocks = mesh_obj.data.shape_keys.key_blocks
        keys_to_delete = []
        for key in key_blocks:
            k_name_lower = key.name.lower()
            if k_name_lower in ["basis", "base", "基础", "ベース"]:
                continue
            if (mesh_obj.name, key.name) in bound_pairs_set:
                continue
            keys_to_delete.append(key)

        if keys_to_delete:
            print(
                f"   正在从网格 [{mesh_obj.name}] 清理 {len(keys_to_delete)} 个冗余形态键..."
            )
            for key in keys_to_delete:
                mesh_obj.shape_key_remove(key)
        print(
            f"   📋 [{mesh_obj.name}] 清理后剩余形态键: {len(mesh_obj.data.shape_keys.key_blocks)} 个"
        )

    for obj in bpy.data.objects:
        if obj.animation_data:
            obj.animation_data_clear()

    try:
        bpy.ops.outliner.orphans_purge(
            do_local_ids=True, do_linked_ids=True, do_recursive=True
        )
    except Exception:
        pass

    print("✅ [步骤 3.5/4] 瘦身与防卡死清理完成！")
