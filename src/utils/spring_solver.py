# --- utils/spring_solver.py ---

import math

# 部位基础角刚度标定（基于 VRM 1.0 / three-vrm 标准角频率 rad/s）
# 目标：彻底抹平不同模型因骨骼长短、段数多少、模型尺度不同带来的软硬极端差异
PART_KINEMATIC_PRESETS = {
    "hair": {
        "omega": 2.6,  # 角频率：柔顺飘逸，大幅摆动
        "drag": 0.28,  # 空气阻力
        "gravity": 0.035,  # 轻微下垂重力
        "taper_k": 0.55,  # 根部支撑 -> 发尾轻柔飘动
        "taper_d": 1.15,
        "k_min": 0.04,
        "k_max": 0.32,
    },
    "bangs": {
        "omega": 4.2,  # 前发/刘海：适度弹韧，不穿脸，微弹自然
        "drag": 0.36,
        "gravity": 0.015,
        "taper_k": 0.70,
        "taper_d": 1.05,
        "k_min": 0.10,
        "k_max": 0.45,
    },
    "bust": {
        "omega": 3.4,  # 胸部：自然弹性阻尼
        "drag": 0.40,
        "gravity": 0.010,
        "taper_k": 0.85,
        "taper_d": 1.05,
        "k_min": 0.12,
        "k_max": 0.35,
    },
    "front_skirt": {
        "omega": 5.2,
        "drag": 0.35,
        "gravity": 0.08,
        "taper_k": 0.80,
        "taper_d": 1.08,
        "k_min": 0.25,
        "k_max": 1.25,
    },
    "side_skirt": {
        "omega": 4.6,
        "drag": 0.35,
        "gravity": 0.09,
        "taper_k": 0.80,
        "taper_d": 1.08,
        "k_min": 0.20,
        "k_max": 1.10,
    },
    "skirt": {
        "omega": 4.2,
        "drag": 0.32,
        "gravity": 0.10,
        "taper_k": 0.75,
        "taper_d": 1.10,
        "k_min": 0.18,
        "k_max": 0.95,
    },
    "sleeve": {
        "omega": 3.6,  # 袖子
        "drag": 0.35,
        "gravity": 0.06,
        "taper_k": 0.75,
        "taper_d": 1.10,
        "k_min": 0.12,
        "k_max": 0.55,
    },
    "other": {
        "omega": 3.2,  # 飘带/饰品
        "drag": 0.32,
        "gravity": 0.05,
        "taper_k": 0.70,
        "taper_d": 1.10,
        "k_min": 0.08,
        "k_max": 0.50,
    },
}

_SOLVER_CACHE = {}


def solve_chain_spring_params(part: str, seg_lens, sp_norm=0.35, k_cap=None):
    """VRM 1.0 尺度不变性解算引擎：
    按每段骨长 l_i 与整链段数 N 自动归一化刚度，保证任何长短、碎整骨骼在 three-vrm 表现一致。
    """
    seg_lens = [max(0.008, float(l)) for l in seg_lens] or [0.05]
    part_key = part if part in PART_KINEMATIC_PRESETS else "other"

    cache_key = (
        part_key,
        tuple(round(l, 3) for l in seg_lens),
        round(float(k_cap), 2) if k_cap is not None else -1.0,
    )
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    cfg = PART_KINEMATIC_PRESETS[part_key]
    omega = cfg["omega"]
    base_drag = cfg["drag"]
    base_grav = cfg["gravity"]
    k_min_val = cfg["k_min"]
    k_max_val = cfg["k_max"] if k_cap is None else min(cfg["k_max"], float(k_cap))

    m = len(seg_lens)
    denom = max(1, m - 1)
    total_len = sum(seg_lens)

    # 1. 多关节链柔度自适应补偿：N 节串联柔度大约按 sqrt(N/2) 放大，相应提升单节基准刚度
    chain_density_factor = max(0.85, min(2.2, math.sqrt(float(m) / 2.0)))

    out_params = []
    for i, l_i in enumerate(seg_lens):
        t = i / denom if m > 1 else 0.0
        # 发根到发尾的阶梯放软
        k_taper = 1.0 - (1.0 - cfg["taper_k"]) * t
        d_taper = 1.0 + (cfg["taper_d"] - 1.0) * t

        # 核心归一化：将角回弹率 (omega^2 * dt) 乘上当前骨长 l_i，转换成 three-vrm 所需的线位移刚度
        # 消除 2cm 碎骨变成钢筋、20cm 长骨变成面条的根因
        target_k = (
            (omega * omega * (1.0 / 60.0)) * l_i * 12.0 * chain_density_factor * k_taper
        )

        final_k = max(k_min_val, min(k_max_val, target_k))
        final_d = max(0.18, min(0.55, base_drag * d_taper))
        final_g = max(0.0, min(0.18, base_grav * max(0.4, min(1.3, l_i / 0.08))))

        out_params.append((final_k, final_d, final_g))

    # 末端 AuxTip 复制前一节参数
    joint_params = list(out_params) + [out_params[-1]]

    # 简要物理指标预估（仅用于日志与诊断）
    avg_k = sum(p[0] for p in out_params) / len(out_params)
    avg_d = sum(p[1] for p in out_params) / len(out_params)
    metrics = {
        "part": part_key,
        "segments": m,
        "total_len": total_len,
        "avg_stiffness": avg_k,
        "avg_drag": avg_d,
    }

    res = (joint_params, metrics)
    _SOLVER_CACHE[cache_key] = res
    return res
