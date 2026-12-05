# --- utils/spring_solver.py ---

import math

# 基于二阶物理简谐系统（固有角频率 f 与阻尼比 zeta）的部位物理目标表
# f: 固有摆动频率 (Hz), zeta: 阻尼比 (0.2~0.4 为欠阻尼自然摆动)
PHYSICAL_FREQUENCY_TARGETS = {
    "hair": {
        "freq": 1.6,  # 1.6 Hz 固有频率：长发柔顺飘逸
        "zeta": 0.25,  # 欠阻尼，摆动游畅
        "gravity": 0.025,
        "taper_k": 1.15,
        "taper_d": 0.90,
    },
    "bangs": {
        "freq": 2.2,  # 2.2 Hz 固有频率：刘海微弹不遮脸
        "zeta": 0.32,
        "gravity": 0.015,
        "taper_k": 1.10,
        "taper_d": 0.95,
    },
    "bust": {
        "freq": 2.4,
        "zeta": 0.38,
        "gravity": 0.010,
        "taper_k": 1.00,
        "taper_d": 1.00,
    },
    "front_skirt": {
        "freq": 3.6,
        "zeta": 0.35,
        "gravity": 0.080,
        "taper_k": 1.10,
        "taper_d": 0.95,
    },
    "side_skirt": {
        "freq": 3.2,
        "zeta": 0.35,
        "gravity": 0.090,
        "taper_k": 1.10,
        "taper_d": 0.95,
    },
    "skirt": {
        "freq": 3.0,
        "zeta": 0.32,
        "gravity": 0.100,
        "taper_k": 1.10,
        "taper_d": 0.95,
    },
    "sleeve": {
        "freq": 2.5,
        "zeta": 0.32,
        "gravity": 0.050,
        "taper_k": 1.08,
        "taper_d": 0.95,
    },
    "other": {
        "freq": 2.0,
        "zeta": 0.28,
        "gravity": 0.040,
        "taper_k": 1.08,
        "taper_d": 0.95,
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
    """复现 VRMC_springBone-1.0 运行时多关节 Verlet 动力学积分，用于输出性能与响应指标。"""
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


def _evaluate_chain_motion(part, seg_lens, params):
    rest_dir = _rest_axis_for_part(part)
    lat_dir = (1.0, 0.0, 0.0)
    sag_perp = _v_norm(_v_cross(lat_dir, rest_dir))

    theta_0 = math.radians(20.0)
    dt60 = 1.0 / 60.0
    vecs_rel = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        dt60,
        steps=60,
        root_pos_fn=lambda t: (0.0, 0.0, 0.0),
        init_deflect_dir=lat_dir,
        init_angle_rad=theta_0,
        gravity_enabled=False,
    )
    angles60 = [_signed_angle_in_plane(v, rest_dir, lat_dir) for v in vecs_rel]
    min_ang = min(angles60)
    overshoot = max(0.0, -min_ang) / theta_0

    thresh = 0.05 * theta_0
    last_over = -1
    for idx, a in enumerate(angles60):
        if abs(a) > thresh:
            last_over = idx
    settle_time = (last_over + 1) * dt60 if last_over >= 0 else 0.0

    v_walk = 0.8
    vecs_walk = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        dt60,
        steps=36,
        root_pos_fn=lambda t: (
            0.0,
            -v_walk * min(t, 0.6) * (min(t, 0.20) / 0.20 if t < 0.20 else 1.0),
            0.0,
        ),
        gravity_enabled=True,
    )
    vecs_rest = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        dt60,
        steps=30,
        root_pos_fn=lambda t: (0.0, 0.0, 0.0),
        gravity_enabled=True,
    )
    rest_eq = _v_norm(vecs_rest[-1])
    walk_deg = max(
        math.degrees(math.acos(max(-1.0, min(1.0, _v_dot(_v_norm(v), rest_eq)))))
        for v in vecs_walk[-12:]
    )

    return {
        "overshoot": overshoot,
        "settle_time": settle_time,
        "walk_deg": walk_deg,
    }


_SOLVER_CACHE = {}


def solve_chain_spring_params(part: str, seg_lens, sp_norm=0.35, k_cap=None):
    """基于物理简谐运动导出参数：
    根据骨骼长度 l_i 与关节数 m 导出一致的固有频率 f 与阻尼比 zeta，实现跨模型尺度无关性。
    """
    seg_lens = [max(0.010, float(l)) for l in seg_lens] or [0.05]
    part_key = part if part in PHYSICAL_FREQUENCY_TARGETS else "other"

    cache_key = (
        part_key,
        tuple(round(l, 3) for l in seg_lens),
        round(float(k_cap), 2) if k_cap is not None else -1.0,
    )
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    cfg = PHYSICAL_FREQUENCY_TARGETS[part_key]
    f_base = cfg["freq"]
    zeta_base = cfg["zeta"]
    g_base = cfg["gravity"]

    m = len(seg_lens)
    denom = max(1, m - 1)

    # 关节数多项式补偿：整链柔度按 m^0.25 递增
    f_joint = f_base * (float(m) / 2.0) ** 0.25
    omega_n = 2.0 * math.pi * f_joint

    out_params = []
    for i, l_i in enumerate(seg_lens):
        t = i / denom if m > 1 else 0.0
        k_taper = cfg["taper_k"] - (cfg["taper_k"] - 0.70) * t
        d_taper = cfg["taper_d"] + (1.10 - cfg["taper_d"]) * t

        # 核心物理推导：k_i = (omega_n^2 * l_i) / 60
        calc_k = ((omega_n * omega_n * l_i) / 60.0) * k_taper
        calc_d = ((4.0 * math.pi * zeta_base * f_joint) / 60.0) * d_taper
        calc_g = g_base * max(0.5, min(1.2, l_i / 0.07))

        if k_cap is not None:
            calc_k = min(float(k_cap), calc_k)

        out_params.append(
            (max(0.02, calc_k), max(0.05, min(0.50, calc_d)), max(0.0, calc_g))
        )

    joint_params = list(out_params) + [out_params[-1]]
    metrics = _evaluate_chain_motion(part_key, seg_lens, out_params)

    res = (joint_params, metrics)
    _SOLVER_CACHE[cache_key] = res
    return res
