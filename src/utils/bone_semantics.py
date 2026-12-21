import re

GARBAGE_BONE_KEYWORDS = (
    "mmd_shadow",
    "mmd_dummy",
    "dummy",
    "shadow",
    "ik_parent",
    "eye_control",
    "操作中心",
    "ビュー中心",
    "指先",
    "ｉｋ",
    "_ik",
    "ik_",
    "足ik",
    "つま先ik",
)

_GARBAGE_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:pole|target|handle|ik)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

# 硬排除出弹簧链的非变形调整/取消控制骨
_HARD_CTRL_EXCL_SUBSTRINGS = (
    "おっぱい調整",
    "bustadjust",
    "waistcancel",
    "腰キャンセル",
    "eye_control",
    "操作中心",
    "ビュー中心",
)

AUX_OR_CTRL_KEYWORDS = (
    "twist",
    "aux",
    "cancel",
    "prop",
    "shoulderp",
    "shoulderc",
    "dummy",
    "shadow",
    "adjust",
    "ctrl",
    "control",
    "helper",
    "driver",
    "correct",
    "jnt_ctrl",
    "調整",
    "调整",
    "制御",
    "控制",
    "補助",
    "辅助",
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

# 显式胸骨名中也要排除的词（非胸骨本体：饰品/衣服/调整控制等）
_BUST_EXPLICIT_EXCL_SUBSTRINGS = (
    "饰",
    "飾",
    "花",
    "链",
    "鏈",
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
    "外套",
    "大衣",
    "风衣",
    "風衣",
    "披风",
    "披風",
    "披肩",
    "斗篷",
    "下摆",
    "下擺",
    "衣摆",
    "衣擺",
    "裙",
    "襟",
    "领",
    "領",
    "袖",
    "帽",
    "结",
    "結",
    "飘",
    "飄",
    "流苏",
    "流蘇",
    "发",
    "髪",
    "髮",
    "毛",
    "耳",
    "尾",
    "翼",
    "羽",
    "リボン",
    "フリル",
    "スカート",
    "マント",
    "エプロン",
    "裾",
    "ribbon",
    "brooch",
    "bow",
    "charm",
    "bell",
    "lace",
    "frill",
    "collar",
    "armor",
    "cloth",
    "coat",
    "jacket",
    "cloak",
    "cape",
    "shawl",
    "dress",
    "gown",
    "robe",
    "drape",
    "veil",
    "sash",
    "apron",
    "gem",
    "skirt",
    "sleeve",
    "scarf",
    "hood",
    "hair",
    "bangs",
    "ahoge",
    "braid",
    "ponytail",
    "twintail",
    "tassel",
    "chain",
    "belt",
    "strap",
    "pendant",
    "ornament",
    "accessory",
    "shadow",
    "dummy",
    "調整",
    "调整",
    "制御",
    "控制",
    "adjust",
    "针",
    "針",
)

_BUST_EXPLICIT_EXCL_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:"
    r"pin|tie|hat|cap|hem|fur|outer|"
    r"qunbai|neiqun|waiqun|qianqun|houqun|cequn|qunzi|qun|"
    r"piaodai|piao|liusu|yidai|shidai|lingdai|yaodai|sidai|weijin|hudiejie|"
    r"waitao|dayi|fengyi|pifeng|pijian|doupeng|yibai|xiabai|waishi|"
    r"xiuzi|xiu|liuhai|toufa|mawei|bianzi|daimao|maozi|fashi|fashou|"
    r"yupei|yaopai|shipin|erhuan|xianglian|weiba|chibang|yumao|fa"
    r")(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

# 仅在无显式胸骨名、靠空间坐标猜测胸骨时额外排除（避免误杀 bust_base_L 等显式胸骨）
_BUST_SPATIAL_EXTRA_EXCL_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:"
    r"base|pointer|ctrl|control|jnt|pai|helper|driver|correct"
    r")(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

# 饰品/头饰/帽/领/吊带（优先级高于 hair / bangs）
_ACCESSORY_SUBSTRINGS = (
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
    "吊带",
    "吊帶",
    "胸针",
    "胸針",
    "徽章",
    "项链",
    "項鏈",
    "挂件",
    "掛件",
    "耳环",
    "耳環",
    "耳饰",
    "耳飾",
    "帽子",
    "衣领",
    "衣領",
    "hairaccessory",
    "hairpin",
    "hairclip",
    "hairribbon",
    "hairtie",
    "headband",
    "headflower",
    "earring",
    "brooch",
    "badge",
    "necklace",
    "pendant",
    "strap",
    "collar",
    "hood",
    "maozi",
)

_ACCESSORY_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:hat|帽|fashi|erhuan|xianglian|yupei|yaopai|guajian)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

_SLEEVE_SUBSTRINGS = ("袖", "sleeve", "sode", "cuff")
_SLEEVE_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:xiuzi|xiu)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

_BANGS_SUBSTRINGS = (
    "前髪",
    "前发",
    "前髮",
    "刘海",
    "劉海",
    "bangs",
    "ahoge",
    "アホ毛",
    "sideburn",
    "もみあげ",
    "鬓",
    "鬢",
)
_BANGS_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:liuhai|daimao)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

_HAIR_SUBSTRINGS = (
    "髪",
    "髮",
    "头发",
    "頭髮",
    "hair",
    "kami",
    "twin",
    "pony",
    "braid",
    "ツイン",
    "ポニ",
    "辮",
    "辫",
    "马尾",
    "馬尾",
    "后发",
    "後髮",
    "侧发",
    "側髮",
)
_HAIR_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:toufa|mawei|bianzi|fa|发)(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

_SKIRT_SUBSTRINGS = (
    "スカート",
    "skirt",
    "dress",
    "gown",
    "robe",
    "coat",
    "jacket",
    "cloak",
    "shawl",
    "cape",
    "マント",
    "apron",
    "エプロン",
    "drape",
    "veil",
    "sash",
    "frill",
    "フリル",
    "tassel",
    "cloth",
    "裙",
    "外套",
    "大衣",
    "风衣",
    "風衣",
    "披风",
    "披風",
    "披肩",
    "斗篷",
    "下摆",
    "下擺",
    "衣摆",
    "衣擺",
    "飘",
    "飄",
    "流苏",
    "流蘇",
    "裾",
    "腰布",
    "前垂",
    "前掛",
)
_SKIRT_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:"
    r"outer|hem|"
    r"qunbai|neiqun|waiqun|qianqun|houqun|cequn|qunzi|qun|"
    r"piaodai|piao|liusu|yidai|yaodai|waitao|dayi|fengyi|pifeng|pijian|doupeng|yibai|xiabai"
    r")(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
)

_EXTRA_SPRING_SUBSTRINGS = (
    "ribbon",
    "リボン",
    "scarf",
    "围巾",
    "圍巾",
    "chain",
    "锁链",
    "鎖鏈",
    "belt",
    "earring",
    "flower",
    "accessory",
    "ornament",
    "tail",
    "尻尾",
    "wing",
    "feather",
    "spring",
    "穗",
    "丝带",
    "絲帶",
    "飘带",
    "飄帶",
    "领带",
    "領帶",
    "飾",
    "饰",
)
_EXTRA_SPRING_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.\d])(?:"
    r"ear|tie|fur|hat|hem|cap|outer|"
    r"weijin|hudiejie|shidai|lingdai|sidai|weiba|chibang|yumao|shipin"
    r")(?:$|[_\-\s\.\d])",
    re.IGNORECASE,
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
    "襪",
    "shadow",
    "dummy",
)

_NON_SPRING_TOKEN_RE = re.compile(
    r"(?:^|[_\.\-\s])(?:"
    r"(?:thumb|index|middle|ring|little)(?:finger)?|"
    r"eye"
    r")(?:[_\.\-\s\d]|$)",
    re.IGNORECASE,
)


def is_garbage_bone_name(name: str) -> bool:
    low = (name or "").lower()
    if not low:
        return False
    if any(kw in low for kw in GARBAGE_BONE_KEYWORDS):
        return True
    if _GARBAGE_TOKEN_RE.search(low):
        return True
    return low.endswith("ik")


def is_aux_or_ctrl_bone_name(name: str) -> bool:
    low = (name or "").lower()
    return any(kw in low for kw in AUX_OR_CTRL_KEYWORDS)


def is_non_bust_part_name(bone_name: str) -> bool:
    low = (bone_name or "").lower()
    if not low:
        return False
    if any(ex in low for ex in _BUST_EXPLICIT_EXCL_SUBSTRINGS):
        return True
    return bool(_BUST_EXPLICIT_EXCL_TOKEN_RE.search(low))


def is_bust_spatial_excluded_name(bone_name: str) -> bool:
    low = (bone_name or "").lower()
    if not low:
        return True
    if is_non_bust_part_name(low) or is_aux_or_ctrl_bone_name(low):
        return True
    return bool(_BUST_SPATIAL_EXTRA_EXCL_RE.search(low))


def is_bust_bone_name(bone_name: str) -> bool:
    low = (bone_name or "").lower()
    if not low or is_non_bust_part_name(low):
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


def classify_spring_part_name(name: str) -> str:
    """互斥优先级：bust -> strap_accessory -> sleeve -> bangs -> hair -> skirt -> other"""
    if is_bust_bone_name(name):
        return "bust"
    low = (name or "").lower()
    if any(k in low for k in _ACCESSORY_SUBSTRINGS) or _ACCESSORY_TOKEN_RE.search(low):
        return "strap_accessory"
    if any(k in low for k in _SLEEVE_SUBSTRINGS) or _SLEEVE_TOKEN_RE.search(low):
        return "sleeve"
    if any(k in low for k in _BANGS_SUBSTRINGS) or _BANGS_TOKEN_RE.search(low):
        return "bangs"
    if any(k in low for k in _HAIR_SUBSTRINGS) or _HAIR_TOKEN_RE.search(low):
        return "hair"
    if any(k in low for k in _SKIRT_SUBSTRINGS) or _SKIRT_TOKEN_RE.search(low):
        return "skirt"
    return "other"


def is_physics_or_spring_bone(name: str) -> bool:
    low = (name or "").lower()
    if not low or is_garbage_bone_name(low):
        return False
    if any(k in low for k in _HARD_CTRL_EXCL_SUBSTRINGS):
        return False
    if classify_spring_part_name(low) != "other":
        return True
    if any(k in low for k in _EXTRA_SPRING_SUBSTRINGS):
        return True
    return bool(_EXTRA_SPRING_TOKEN_RE.search(low))


def is_excluded_from_spring_name(bone_name: str) -> bool:
    low = (bone_name or "").lower()
    if not low or is_garbage_bone_name(low):
        return True
    if any(k in low for k in _HARD_CTRL_EXCL_SUBSTRINGS):
        return True
    if is_bust_bone_name(low):
        return False
    if classify_spring_part_name(low) != "other":
        return False
    if any(k in low for k in _EXTRA_SPRING_SUBSTRINGS) or _EXTRA_SPRING_TOKEN_RE.search(
        low
    ):
        return False
    if _NON_SPRING_TOKEN_RE.search(low):
        return True
    return any(kw in low for kw in NON_SPRING_LIMB_KEYWORDS)


def is_priority_spring_root_name(name: str, part: str = "") -> bool:
    if part in ("bust", "front_skirt", "side_skirt", "skirt"):
        return True
    return classify_spring_part_name(name) in ("bust", "skirt")


def classify_gltf_spring_category(sname: str, root_bone_name: str) -> str:
    if is_bust_bone_name(root_bone_name) or is_bust_bone_name(sname):
        return "bust"
    if classify_spring_part_name(root_bone_name) == "skirt":
        return "skirt"
    if classify_spring_part_name(sname) == "skirt":
        return "skirt"
    return "hair_other"
