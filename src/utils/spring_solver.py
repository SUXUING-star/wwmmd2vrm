# --- utils/spring_solver.py ---

import math

# 运动学压测摆幅硬阈值表（摆角上限、收敛时间上限、刚度阻尼边界）
STRESS_TEST_LIMITS = {
    "hair": {
        "max_deflect": 28.0,  # 长发跑动最大甩飞角 <= 28°（小幅精致飘动）
        "max_settle": 0.40,
        "k_min": 0.50,
        "k_max": 2.20,
        "d_min": 0.32,
        "d_max": 0.65,
        "gravity": 0.015,
    },
    "bangs": {
        "max_deflect": 15.0,  # 刘海跑动最大甩飞角 <= 15°（紧贴额头不遮脸）
        "max_settle": 0.25,
        "k_min": 0.80,
        "k_max": 3.00,
        "d_min": 0.38,
        "d_max": 0.70,
        "gravity": 0.005,
    },
    "strap_accessory": {
        "max_deflect": 8.0,  # 吊带/胸针/饰品跑动甩飞角 <= 8°（牢牢贴服不乱甩）
        "max_settle": 0.15,
        "k_min": 1.50,
        "k_max": 4.00,
        "d_min": 0.45,
        "d_max": 0.75,
        "gravity": 0.000,
    },
    "bust": {
        "max_deflect": 5.0,  # 胸部跑动甩飞角 <= 5°（坚挺微弹，零大幅甩晃）
        "max_settle": 0.15,
        "k_min": 2.00,
        "k_max": 4.50,
        "d_min": 0.48,
        "d_max": 0.75,
        "gravity": 0.000,
    },
    "front_skirt": {
        "max_deflect": 25.0,  # 前裙跑动掀飞角 <= 25°
        "max_settle": 0.30,
        "k_min": 0.60,
        "k_max": 2.20,
        "d_min": 0.35,
        "d_max": 0.68,
        "gravity": 0.060,
    },
    "side_skirt": {
        "max_deflect": 23.0,
        "max_settle": 0.30,
        "k_min": 0.55,
        "k_max": 2.00,
        "d_min": 0.35,
        "d_max": 0.68,
        "gravity": 0.060,
    },
    "skirt": {
        "max_deflect": 22.0,
        "max_settle": 0.30,
        "k_min": 0.50,
        "k_max": 1.80,
        "d_min": 0.32,
        "d_max": 0.65,
        "gravity": 0.080,
    },
    "sleeve": {
        "max_deflect": 20.0,
        "max_settle": 0.30,
        "k_min": 0.45,
        "k_max": 1.80,
        "d_min": 0.32,
        "d_max": 0.65,
        "gravity": 0.020,
    },
    "other": {
        "max_deflect": 12.0,  # 其他饰品挂件甩飞角 <= 12°
        "max_settle": 0.20,
        "k_min": 0.50,
        "k_max": 2.50,
        "d_min": 0.35,
        "d_max": 0.70,
        "gravity": 0.010,
    },
}


def _v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a):
    l = _v_len(a)
    if l < 1e-12:
        return (0.0, 0.0, -1.0)
    inv = 1.0 / l
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def _rotate_from_to(v, u_from, u_to):
    c = _v_dot(u_from, u_to)
    if c > 0.999999:
        return v
    if c < -0.999999:
        axis = _v_cross((1.0, 0.0, 0.0), u_from)
        if _v_len(axis) < 1e-4:
            axis = _v_cross((0.0, 1.0, 0.0), u_from)
        axis = _v_norm(axis)
        d2 = 2.0 * _v_dot(v, axis)
        return _v_sub(_v_mul(axis, d2), v)

    cx = _v_cross(u_from, u_to)
    w = 1.0 + c
    q_len = math.sqrt(w * w + cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2])
    qw = w / q_len
    qv = (cx[0] / q_len, cx[1] / q_len, cx[2] / q_len)
    t = _v_mul(_v_cross(qv, v), 2.0)
    return _v_add(v, _v_add(_v_mul(t, qw), _v_cross(qv, t)))


def _rest_axis_for_part(part: str):
    if part == "bust":
        return _v_norm((0.0, -0.96, -0.28))
    return _v_norm((0.0, -0.22, -0.975))


def _simulate_verlet_chain(
    seg_lens,
    params,
    rest_dir,
    dt,
    steps,
    root_pos_fn,
    init_deflect_dir=None,
    init_angle_rad=0.0,
    gravity_enabled=True,
):
    """复现 VRMC_springBone-1.0 运行时多关节 Verlet 动力学积分。"""
    m = len(seg_lens)
    grav_dir = (0.0, 0.0, -1.0)

    r0 = root_pos_fn(0.0)
    if init_angle_rad > 1e-6 and init_deflect_dir is not None:
        ca = math.cos(init_angle_rad)
        sa = math.sin(init_angle_rad)
        d_init = _v_norm(_v_add(_v_mul(rest_dir, ca), _v_mul(init_deflect_dir, sa)))
    else:
        d_init = rest_dir

    curr_tails = []
    prev_tails = []
    h = r0
    for l_i in seg_lens:
        t = _v_add(h, _v_mul(d_init, l_i))
        curr_tails.append(t)
        prev_tails.append(t)
        h = t

    tip_vecs = []
    for step in range(1, steps + 1):
        t_now = step * dt
        h = root_pos_fn(t_now)
        parent_from = rest_dir
        parent_to = rest_dir

        for i in range(m):
            k_i, d_i, g_i = params[i]
            l_i = seg_lens[i]
            local_rest = (
                rest_dir
                if i == 0
                else _rotate_from_to(rest_dir, parent_from, parent_to)
            )
            inertia = _v_mul(_v_sub(curr_tails[i], prev_tails[i]), 1.0 - d_i)
            stiff_vec = _v_mul(local_rest, dt * k_i)
            ext_vec = _v_mul(grav_dir, dt * g_i) if gravity_enabled else (0.0, 0.0, 0.0)
            nxt = _v_add(curr_tails[i], _v_add(inertia, _v_add(stiff_vec, ext_vec)))
            dir_now = _v_norm(_v_sub(nxt, h))
            nxt_constrained = _v_add(h, _v_mul(dir_now, l_i))

            prev_tails[i] = curr_tails[i]
            curr_tails[i] = nxt_constrained
            parent_from = rest_dir
            parent_to = dir_now
            h = nxt_constrained

        tip_vecs.append(_v_sub(curr_tails[-1], root_pos_fn(t_now)))
    return tip_vecs


def _signed_angle_in_plane(vec, rest_dir, perp_dir):
    return math.atan2(_v_dot(vec, perp_dir), _v_dot(vec, rest_dir))


def _run_kinematic_stress_test(part, seg_lens, candidate_params):
    """对候选参数进行运动学闭环压测：
    1. 高速冲刺/急停压测 (12 m/s^2 加速至 3 m/s) -> 测量最大甩飞角 max_deflection_deg
    2. 3.5 Hz 步频震荡压测 -> 测量高频抖动能量 jitter_energy
    3. 停步收敛时间 settle_time
    """
    rest_dir = _rest_axis_for_part(part)
    lat_dir = (1.0, 0.0, 0.0)
    dt60 = 1.0 / 60.0

    # 1. 冲刺急停压测
    v_sprint = 3.0
    vecs_sprint = _simulate_verlet_chain(
        seg_lens,
        candidate_params,
        rest_dir,
        dt60,
        steps=42,
        root_pos_fn=lambda t: (
            0.0,
            -v_sprint * min(t, 0.3) * (min(t, 0.15) / 0.15 if t < 0.15 else 1.0),
            0.0,
        ),
        gravity_enabled=True,
    )
    vecs_rest = _simulate_verlet_chain(
        seg_lens,
        candidate_params,
        rest_dir,
        dt60,
        steps=30,
        root_pos_fn=lambda t: (0.0, 0.0, 0.0),
        gravity_enabled=True,
    )
    rest_eq = _v_norm(vecs_rest[-1])
    sprint_degs = [
        math.degrees(math.acos(max(-1.0, min(1.0, _v_dot(_v_norm(v), rest_eq)))))
        for v in vecs_sprint
    ]
    max_deflection_deg = max(sprint_degs)

    # 测急停收敛时间
    last_motion_step = -1
    for idx_s in range(18, len(vecs_sprint)):
        v_diff = _v_sub(_v_norm(vecs_sprint[idx_s]), rest_eq)
        if _v_len(v_diff) > 0.035:
            last_motion_step = idx_s
    settle_time = (last_motion_step - 18) * dt60 if last_motion_step >= 18 else 0.0

    # 2. 3.5 Hz 高频步频震荡压测
    freq_run = 3.5
    amp_run = 0.22
    vecs_shake = _simulate_verlet_chain(
        seg_lens,
        candidate_params,
        rest_dir,
        dt60,
        steps=48,
        root_pos_fn=lambda t: (
            amp_run * math.sin(2.0 * math.pi * freq_run * t),
            0.0,
            0.0,
        ),
        gravity_enabled=True,
    )
    shake_angles = [_signed_angle_in_plane(v, rest_dir, lat_dir) for v in vecs_shake]

    jitter_energy = 0.0
    for i in range(2, len(shake_angles)):
        w_prev = shake_angles[i - 1] - shake_angles[i - 2]
        w_curr = shake_angles[i] - shake_angles[i - 1]
        if w_prev * w_curr < -1e-6:
            jitter_energy += abs(w_curr - w_prev)

    return {
        "max_deflection_deg": max_deflection_deg,
        "settle_time": settle_time,
        "jitter_energy": jitter_energy,
    }


_SOLVER_CACHE = {}


def solve_chain_spring_params(part: str, seg_lens, sp_norm=0.35, k_cap=None):
    """基于运动学闭环压测 (Kinematic Stress Test) 的摆幅硬压制优化引擎：
    自动压测冲刺急停下的最大甩摆角度，若摆幅超过上限门槛，自动拉升刚度 k 与阻尼 d，直到甩幅严格合格！
    """
    seg_lens = [max(0.010, float(l)) for l in seg_lens] or [0.05]
    part_key = part if part in STRESS_TEST_LIMITS else "other"

    cache_key = (
        part_key,
        tuple(round(l, 3) for l in seg_lens),
        round(float(k_cap), 2) if k_cap is not None else -1.0,
    )
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    limits = STRESS_TEST_LIMITS[part_key]
    m = len(seg_lens)
    denom = max(1, m - 1)

    # 1. 产生初始候选参数
    chain_k = limits["k_min"] + 0.4 * (limits["k_max"] - limits["k_min"])
    if part_key == "bust":
        chain_k = 3.20
    elif part_key == "bangs":
        chain_k = 1.80
    elif part_key == "strap_accessory":
        chain_k = 2.80

    base_joint_k = chain_k * max(1.0, float(m) / 2.0)
    base_drag = limits["d_min"] + 0.3 * (limits["d_max"] - limits["d_min"])
    base_grav = limits["gravity"]

    candidate_params = []
    for i, l_i in enumerate(seg_lens):
        t = i / denom if m > 1 else 0.0
        k_taper = 1.10 - 0.25 * t
        d_taper = 0.95 + 0.10 * t
        len_factor = max(0.60, min(1.40, (l_i / 0.065) ** 0.35))

        calc_k = base_joint_k * len_factor * k_taper
        calc_d = base_drag * d_taper
        if k_cap is not None:
            calc_k = min(float(k_cap), calc_k)

        candidate_params.append(
            (
                max(limits["k_min"], min(limits["k_max"], calc_k)),
                max(limits["d_min"], min(limits["d_max"], calc_d)),
                base_grav,
            )
        )

    # 2. 闭环运动学压测优化循环
    best_params = candidate_params
    best_score = float("inf")

    for _ in range(18):
        stress_res = _run_kinematic_stress_test(part_key, seg_lens, candidate_params)
        jitter = stress_res["jitter_energy"]
        max_def = stress_res["max_deflection_deg"]
        settle_t = stress_res["settle_time"]

        jitter_pen = jitter * 2000.0
        deflect_pen = (
            max(0.0, max_def - limits["max_deflect"]) * 120.0
        )  # 摆幅超标极高惩罚
        settle_pen = max(0.0, settle_t - limits["max_settle"]) * 40.0
        score = jitter_pen + deflect_pen + settle_pen

        if score < best_score:
            best_score = score
            best_params = candidate_params

        # 压测通过：零抖动、甩摆角度不超过门槛上限、快速收敛！
        if score < 1e-3:
            break

        # 压测定向引导：若甩摆角度超标 (max_def > limit)，大幅拉升 k 与 d
        if max_def > limits["max_deflect"]:
            candidate_params = [
                (
                    min(limits["k_max"], k * 1.20),
                    min(limits["d_max"], d + 0.04),
                    g,
                )
                for k, d, g in candidate_params
            ]
        elif jitter > 1e-4:
            candidate_params = [
                (
                    max(limits["k_min"], k * 0.95),
                    min(limits["d_max"], d + 0.04),
                    g,
                )
                for k, d, g in candidate_params
            ]
        elif settle_t > limits["max_settle"]:
            candidate_params = [
                (k, min(limits["d_max"], d + 0.03), g) for k, d, g in candidate_params
            ]

    joint_params = list(best_params) + [best_params[-1]]
    metrics = {
        "part": part_key,
        "segments": m,
        "best_score": round(best_score, 2),
    }

    res = (joint_params, metrics)
    _SOLVER_CACHE[cache_key] = res
    return res
