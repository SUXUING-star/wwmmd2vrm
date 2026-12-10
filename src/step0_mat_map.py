import os
import re

_NON_BASE_NODE_PREFIXES = ("mmd_toon_tex", "mmd_sphere_tex", "mmd_sub_tex")
_NON_BASE_IMG_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.])(spa|sph|toon\d*|toons?|hair\s*hi\s*light|alphamc|bodymc|mc12)(?:$|[_\-\s\.])"
)
_NON_COLOR_MAP_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.])(normal|nm|bump|rough|roughness|metal|metallic|specular|spec|ao|mask|alpha|lightmap|lm|shadow|shd)(?:$|[_\-\s\.])"
)
_TOON_BMP_STEMS = {"hair", "skin", "toon", "toon_defo", "defo", "shadow"}
_SKIP_SOCKET_NAMES = {
    "fac",
    "factor",
    "normal",
    "bump",
    "roughness",
    "metallic",
    "specular",
    "specular ior level",
    "alpha",
    "base alpha",
    "toon tex",
    "toon alpha",
    "sphere tex",
    "sphere alpha",
    "sub tex",
    "shadow",
    "coat weight",
    "coat roughness",
    "sheen weight",
}


def _is_toon_or_sphere_image(img) -> bool:
    if not img:
        return True
    name_low = img.name.lower()
    fp_norm = (img.filepath or "").replace("\\", "/").lower()

    if any(seg in fp_norm for seg in ("/spa/", "/sph/", "/toon/", "/toons/")):
        return True
    if fp_norm.endswith((".spa", ".sph")) or name_low.endswith((".spa", ".sph")):
        return True

    clean_name = re.sub(r"\.\d{3}$", "", name_low)
    stem = os.path.splitext(clean_name)[0]
    ext = os.path.splitext(clean_name)[1]

    # 严格按词边界匹配 spa/sph/toon，绝不误杀 Sparxie / Sparkle 等正常角色贴图名
    if _NON_BASE_IMG_TOKEN_RE.search(stem):
        return True
    if ext == ".bmp" and (stem in _TOON_BMP_STEMS or stem.startswith("toon")):
        return True
    return False


def _is_black_or_mask_helper_image(img) -> bool:
    if not img:
        return True
    clean_name = re.sub(r"\.\d{3}$", "", img.name.lower())
    stem = os.path.splitext(clean_name)[0]
    if stem in ("黑", "black", "mask", "null", "empty"):
        return True
    if _NON_COLOR_MAP_TOKEN_RE.search(stem):
        return True
    return False


def _iter_color_inputs(node):
    """按材质接线语义筛选颜色/着色器输入口，跳过 Fac 遮罩、法线、粗糙度、Toon/Sphere 口"""
    if node.type == "OUTPUT_MATERIAL":
        surf = node.inputs.get("Surface")
        return [surf] if surf else []

    if node.name == "mmd_shader" or "Base Tex" in node.inputs:
        bt = node.inputs.get("Base Tex")
        return [bt] if bt else []

    if node.type == "BSDF_PRINCIPLED":
        bc = node.inputs.get("Base Color")
        return [bc] if bc else []

    if node.type in ("BSDF_DIFFUSE", "EMISSION", "BSDF_TOON", "BACKGROUND"):
        col = node.inputs.get("Color")
        return [col] if col else []

    if node.type in ("MIX_SHADER", "ADD_SHADER"):
        return [inp for inp in node.inputs if inp.type == "SHADER"]

    if node.type in ("MIX", "MIX_RGB"):
        # Blender 3/4 混合节点：跳过 Factor/Fac (inputs[0])，只追颜色插槽
        return [
            inp
            for inp in node.inputs
            if inp.name.lower() not in ("fac", "factor")
            and inp.type in ("RGBA", "VECTOR")
        ]

    # 通用调色/组节点：排除 Factor、Alpha、Normal、Value 类标量控制口
    return [
        inp
        for inp in node.inputs
        if inp.name.lower() not in _SKIP_SOCKET_NAMES and inp.type != "VALUE"
    ]


def _find_upstream_tex_image(node, depth=0, visited=None):
    if not node or depth > 8 or getattr(node, "mute", False):
        return None
    if visited is None:
        visited = set()
    ptr = node.as_pointer()
    if ptr in visited:
        return None
    visited.add(ptr)

    if node.type == "TEX_IMAGE" and node.image:
        if node.name.lower().startswith(_NON_BASE_NODE_PREFIXES):
            return None
        if not _is_toon_or_sphere_image(node.image):
            return node.image
        return None

    for inp in _iter_color_inputs(node):
        if inp.is_linked:
            for link in inp.links:
                if getattr(link, "is_muted", False):
                    continue
                res = _find_upstream_tex_image(link.from_node, depth + 1, visited)
                if res:
                    return res
    return None


def extract_material_base_image(mat):
    """精准沿 Material Output -> Shader -> Color 连线逆向提取 Base 贴图"""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None
    nodes = mat.node_tree.nodes

    # 1. 最优先：从当前激活的 Material Output 沿有效着色连线逆向追踪
    outputs = [n for n in nodes if n.type == "OUTPUT_MATERIAL"]
    active_out = next(
        (n for n in outputs if getattr(n, "is_active_output", False)), None
    )
    if active_out is None and outputs:
        active_out = outputs[0]
    if active_out:
        img = _find_upstream_tex_image(active_out)
        if img:
            return img

    # 2. 次优先：检查 mmd_shader 的 Base Tex 链
    mmd_shader = nodes.get("mmd_shader")
    if mmd_shader and "Base Tex" in mmd_shader.inputs:
        inp = mmd_shader.inputs["Base Tex"]
        if inp.is_linked:
            for link in inp.links:
                if not getattr(link, "is_muted", False):
                    img = _find_upstream_tex_image(link.from_node)
                    if img:
                        return img

    # 3. 检查 Principled BSDF 的 Base Color 链
    for node in nodes:
        if node.type == "BSDF_PRINCIPLED":
            inp = node.inputs.get("Base Color")
            if inp and inp.is_linked:
                for link in inp.links:
                    if not getattr(link, "is_muted", False):
                        img = _find_upstream_tex_image(link.from_node)
                        if img:
                            return img

    # 4. 检查尚未被静音的 mmd_base_tex 节点（仅当上面所有连线追踪失败时）
    base_node = nodes.get("mmd_base_tex")
    if (
        base_node
        and base_node.type == "TEX_IMAGE"
        and base_node.image
        and not getattr(base_node, "mute", False)
    ):
        if not _is_toon_or_sphere_image(base_node.image):
            return base_node.image

    # 5. 最后兜底：仅取非遮罩、非黑图、且不是专门连往 Alpha/Normal/Fac 的节点
    for node in nodes:
        if node.type == "TEX_IMAGE" and node.image and not getattr(node, "mute", False):
            if node.name.lower().startswith(_NON_BASE_NODE_PREFIXES):
                continue
            if _is_toon_or_sphere_image(node.image) or _is_black_or_mask_helper_image(
                node.image
            ):
                continue
            return node.image
    return None


def _clean_blender_suffix(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name.strip().lower())


def _has_token(text: str, pattern: str) -> bool:
    return bool(re.search(rf"(^|[_\-\s\.\d\+])({pattern})($|[_\-\s\.\d\+])", text))


def classify_material_role(mat_name: str, img_name: str = "") -> str:
    """结合材质名与贴图名，识别 ZZZ / 星穹铁道 / 原神等 MMD 简/繁/日/英材质角色"""
    m = _clean_blender_suffix(mat_name)
    i = _clean_blender_suffix(img_name)
    s = f"{m} {i}"

    # 1. 眼部高光 / 眼影 / 腮红红晕 / 表情贴片(含 biaoq/bq) / 玻璃 / 镜片 / 特效
    if (
        any(
            kw in m
            for kw in (
                "目光",
                "目影",
                "眼影",
                "eyeshadow",
                "eye_shadow",
                "eyehi",
                "eye hi",
                "eyelight",
                "eye_light",
                "emo",
                "cheek",
                "blush",
                "照れ",
                "tere",
                "heng",
                "boli",
                "glass",
                "lens",
                "镜片",
                "鏡片",
                "玻璃",
                "yeti",
                "liquid",
                "液体",
                "fx",
                "effect",
                "特效",
                "光效",
                "光环",
                "halo",
                "腮红",
                "腮紅",
                "红晕",
                "紅暈",
                "脸红",
                "臉紅",
                "颜赤",
                "顔赤",
                "顏赤",
                "赤面",
                "颜+",
                "顔+",
                "顏+",
                "高光",
                "gaoguang",
                "saihong",
                "泪",
                "淚",
                "yanlei",
                "sticker",
                "贴纸",
                "貼紙",
                "decal",
                "半透",
                "biaoq",
            )
        )
        or any(
            kw in i
            for kw in (
                "eyehi",
                "eyelight",
                "eyeshadow",
                "cheek",
                "blush",
                "照れ",
                "tere",
                "sticker",
                "decal",
                "颜赤",
                "顔赤",
                "顏赤",
            )
        )
        or _has_token(m, r"(hi\d*|bq\d*)")
        or (
            _has_token(i, r"hi\d*")
            and "hair" not in i
            and "bangs" not in i
            and "发" not in i
            and "髮" not in i
        )
    ):
        return "fx_overlay"

    # 2. 眉毛 / 睫毛 / 双眼皮线 / 眼线 / 口线
    if any(
        kw in m
        for kw in (
            "lash",
            "mayu",
            "brow",
            "eyeline",
            "futae",
            "kuchisen",
            "二重",
            "双眼皮",
            "雙眼皮",
            "睫",
            "眉",
            "眼线",
            "眼線",
            "口线",
            "口線",
            "唇线",
            "唇線",
            "jiemao",
            "meimao",
            "yanxian",
        )
    ) or re.match(r"^(mei|jie)\d*$", m):
        return "lash_brow"

    # 3. 口腔内 / 舌头 / 牙齿
    if any(
        kw in m
        for kw in (
            "teeth",
            "tooth",
            "tongue",
            "mouth_in",
            "口舌",
            "口腔",
            "口内",
            "口內",
            "口中",
            "舌",
            "歯",
            "牙",
            "齿",
            "齒",
            "kounei",
        )
    ) or re.match(r"^(she|chi|ya)\d*$", m):
        return "mouth_inner"

    # 4. 眼睛 / 眼白
    if any(
        kw in m
        for kw in (
            "eye",
            "iris",
            "sclera",
            "hitomi",
            "目白",
            "白目",
            "眼白",
            "瞳",
            "目",
            "眼",
            "yanbai",
            "tongkong",
        )
    ) or ("eye" in i and "emo" not in i and "shadow" not in i and "hi" not in i):
        return "eye"

    # 5. 需要透明裁剪的翅膀 / 羽毛 / 蕾丝 / 镂空 / 薄纱 / 头发高光片
    is_hair_plus_tex = ("发+" in m or "髮+" in m or "hair+" in m) and (
        "发+" in i or "髮+" in i or "hair+" in i or "_hi" in i or "sp" in i
    )
    if (
        is_hair_plus_tex
        or any(
            kw in re.sub(r"no_?alpha\d*", "", s)
            for kw in (
                "alpha",
                "cutout",
                "lace",
                "fur",
                "frill",
                "feather",
                "wing",
                "翅膀",
                "羽毛",
                "蕾丝",
                "蕾絲",
                "镂空",
                "鏤空",
                "网纱",
                "網紗",
                "薄纱",
                "薄紗",
                "毛绒",
                "毛絨",
                "流苏",
                "流蘇",
            )
        )
        or (("hair" in i or "bangs" in i) and "_hi" in i)
    ):
        return "cutout_cloth"

    # 6. 脸部 / 鼻子（兼容简体“颜”、日文“顔”、繁体“顏”，排除 颜饰/面饰）
    is_face_accessory = any(kw in m for kw in ("颜饰", "顔飾", "顏飾", "面饰", "面飾"))
    if not is_face_accessory and (
        any(
            kw in m
            for kw in (
                "face",
                "kao",
                "nose",
                "颜",
                "顔",
                "顏",
                "脸",
                "臉",
                "面部",
                "鼻",
                "lian",
            )
        )
        or (
            any(kw in i for kw in ("face", "kao", "颜", "顔", "顏"))
            and "emo" not in i
            and "cheek" not in i
            and "赤" not in i
        )
    ):
        return "face"

    # 7. 身体纯皮肤
    is_hand_skin = (m.startswith("手") or m.startswith("指")) and not any(
        ex in m for ex in ("套", "环", "鏈", "链", "饰", "飾", "甲", "护", "護", "2")
    )
    is_skin_tex = any(kw in i for kw in ("肌", "skin", "hada", "jifu", "pifu"))
    if (
        is_hand_skin
        or is_skin_tex
        or "指甲" in m
        or "nail" in m
        or any(
            kw in m
            for kw in (
                "skin",
                "hada",
                "naked",
                "sink",
                "肌",
                "素体",
                "素體",
                "皮肤",
                "皮膚",
                "jifu",
                "pifu",
            )
        )
    ):
        return "skin"

    # 8. 头发 / 刘海（同时兼容 髪 / 髮 / 发，排除发饰类）
    is_hair_accessory = any(
        kw in m
        for kw in (
            "发饰",
            "髪飾",
            "髮饰",
            "髮飾",
            "发卡",
            "髮卡",
            "发夹",
            "髮夾",
            "发带",
            "髮帶",
            "发圈",
            "髮圈",
            "发簪",
            "髮簪",
            "发冠",
            "髮冠",
            "发箍",
            "髮箍",
            "发结",
            "髮結",
        )
    )
    if not is_hair_accessory and any(
        kw in s
        for kw in (
            "hair",
            "bangs",
            "kami",
            "ahoge",
            "twintail",
            "ponytail",
            "髪",
            "髮",
            "头发",
            "頭髮",
            "前发",
            "前髮",
            "后发",
            "後髮",
            "侧发",
            "側髮",
            "刘海",
            "劉海",
            "呆毛",
            "鬓",
            "鬢",
            "马尾",
            "馬尾",
            "辫",
            "辮",
            "toufa",
            "liuhai",
            "发",
        )
    ):
        return "hair"

    # 9. 金属 / 武器 / 镜框 / 拉链
    if any(
        kw in m
        for kw in (
            "金属",
            "金屬",
            "metal",
            "武器",
            "weapon",
            "镜框",
            "鏡框",
            "拉链",
            "拉鏈",
            "铁",
            "鐵",
            "钢",
            "鋼",
            "铜",
            "銅",
            "徽章",
        )
    ) or any(kw in i for kw in ("金属", "金屬", "metal", "weapon")):
        return "metal"

    return "cloth"


def classify_surface_for_normals(
    obj_name: str, mat_name: str, img_name: str = ""
) -> str:
    """用于步骤 0 皮肤法线光滑分类"""
    role = classify_material_role(mat_name, img_name)
    m = _clean_blender_suffix(mat_name)

    if role == "face":
        if "nose" in m or "鼻" in m or "zhou" in m:
            return "other"
        return "face_skin"

    if role == "skin":
        if (
            m.startswith("手")
            or "hand" in m
            or "finger" in m
            or "指甲" in m
            or "nail" in m
        ):
            return "other"
        return "body_skin"

    if role in (
        "fx_overlay",
        "lash_brow",
        "mouth_inner",
        "eye",
        "cutout_cloth",
        "hair",
        "metal",
    ):
        return "other"

    if any(
        kw in m
        for kw in (
            "披风",
            "披風",
            "娃娃",
            "鞋",
            "靴",
            "袜",
            "襪",
            "链",
            "鏈",
            "穗",
            "花",
            "辫",
            "辮",
            "金属",
            "金屬",
            "手",
            "头",
            "頭",
            "饰",
            "飾",
            "戒指",
            "袖",
        )
    ):
        return "other"

    s = f"{m} {_clean_blender_suffix(img_name)}"
    if (
        m in ("体", "體", "体上", "体下", "体2", "身体", "身體")
        or any(
            kw in s
            for kw in (
                "bdy",
                "body",
                "karada",
                "体上",
                "体下",
                "连衣裙",
                "連衣裙",
                "上衣",
                "下装",
                "下裝",
            )
        )
        or _has_token(s, r"(up|down)\d*")
    ):
        return "body_mixed"

    return "other"
