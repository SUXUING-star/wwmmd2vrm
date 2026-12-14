import math

# 【物理目标表】VRM 1.0 各部位期望动力学指标（保留原版目标配置）
MOTION_TARGETS = {
    "bust": {
        "k_base": 1.4,
        "k_flex": 0.10,
        "d_base": 0.58,
        "d_flex": 0.04,
        "g_range": (0.001, 0.005),
        "taper_k": 0.92,
        "taper_d": 1.02,
        "overshoot": (0.02, 0.06),
        "settle_time": (0.08, 0.16),
        "max_walk_deg": 3.5,
        "max_sway_deg": 4.5,
        "sag_deg": 0.4,
    },
    "bangs": {
        "k_base": 1.6,
        "k_flex": 0.12,
        "d_base": 0.52,
        "d_flex": 0.04,
        "g_range": (0.01, 0.04),
        "taper_k": 0.86,
        "taper_d": 1.04,
        "overshoot": (0.05, 0.10),
        "settle_time": (0.12, 0.22),
        "max_walk_deg": 7.0,
        "max_sway_deg": 8.5,
        "sag_deg": 1.2,
    },
    "front_skirt": {
        "k_base": 1.5,
        "k_flex": 0.12,
        "d_base": 0.52,
        "d_flex": 0.04,
        "g_range": (0.02, 0.08),
        "taper_k": 0.82,
        "taper_d": 1.06,
        "overshoot": (0.06, 0.12),
        "settle_time": (0.15, 0.26),
        "max_walk_deg": 9.0,
        "max_sway_deg": 11.0,
        "sag_deg": 2.2,
    },
    "side_skirt": {
        "k_base": 1.4,
        "k_flex": 0.12,
        "d_base": 0.50,
        "d_flex": 0.04,
        "g_range": (0.02, 0.08),
        "taper_k": 0.80,
        "taper_d": 1.06,
        "overshoot": (0.07, 0.13),
        "settle_time": (0.16, 0.28),
        "max_walk_deg": 11.0,
        "max_sway_deg": 13.0,
        "sag_deg": 2.5,
    },
    "skirt": {
        "k_base": 1.3,
        "k_flex": 0.12,
        "d_base": 0.48,
        "d_flex": 0.04,
        "g_range": (0.02, 0.09),
        "taper_k": 0.78,
        "taper_d": 1.08,
        "overshoot": (0.08, 0.15),
        "settle_time": (0.18, 0.30),
        "max_walk_deg": 13.0,
        "max_sway_deg": 15.0,
        "sag_deg": 3.0,
    },
    "sleeve": {
        "k_base": 1.4,
        "k_flex": 0.12,
        "d_base": 0.52,
        "d_flex": 0.04,
        "g_range": (0.02, 0.07),
        "taper_k": 0.82,
        "taper_d": 1.06,
        "overshoot": (0.06, 0.12),
        "settle_time": (0.16, 0.28),
        "max_walk_deg": 10.0,
        "max_sway_deg": 12.0,
        "sag_deg": 2.2,
    },
    "hair": {
        "k_base": 1.3,
        "k_flex": 0.12,
        "d_base": 0.48,
        "d_flex": 0.04,
        "g_range": (0.02, 0.07),
        "taper_k": 0.78,
        "taper_d": 1.06,
        "overshoot": (0.08, 0.15),
        "settle_time": (0.18, 0.32),
        "max_walk_deg": 14.0,
        "max_sway_deg": 16.0,
        "sag_deg": 2.8,
    },
    "other": {
        "k_base": 1.4,
        "k_flex": 0.12,
        "d_base": 0.50,
        "d_flex": 0.04,
        "g_range": (0.02, 0.08),
        "taper_k": 0.80,
        "taper_d": 1.06,
        "overshoot": (0.07, 0.14),
        "settle_time": (0.16, 0.30),
        "max_walk_deg": 12.0,
        "max_sway_deg": 14.0,
        "sag_deg": 2.5,
    },
}

_DT_60 = 1.0 / 60.0
_DT_30 = 1.0 / 30.0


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


def _alpha_crit(d: float) -> float:
    """VRM 1.0 球面投影 Verlet 方程 θ_{n+1} = ((2-d)θ_n - (1-d)θ_{n-1})/(1+α) 的精确临界阻尼点。"""
    d_safe = max(0.05, min(0.95, d))
    return (d_safe * d_safe) / (4.0 * (1.0 - d_safe))


def _alpha_max_30fps(d: float) -> float:
    """30fps 下单帧振荡相角 φ_30 <= 45° 的精确解析上界：α_crit(d) + 0.5。"""
    return _alpha_crit(d) + 0.5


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
    """严格复现 VRMC_springBone-1.0 运行时多关节 Verlet 动力学积分，并追踪逐关节翻转/大角偏折。"""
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
    any_joint_flip = False
    min_rest_dot = 1.0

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
            prev_dir = _v_norm(_v_sub(curr_tails[i], h))
            inertia = _v_mul(_v_sub(curr_tails[i], prev_tails[i]), 1.0 - d_i)
            stiff_vec = _v_mul(local_rest, dt * k_i)
            ext_vec = _v_mul(grav_dir, dt * g_i) if gravity_enabled else (0.0, 0.0, 0.0)
            nxt = _v_add(curr_tails[i], _v_add(inertia, _v_add(stiff_vec, ext_vec)))
            dir_now = _v_norm(_v_sub(nxt, h))

            if _v_dot(prev_dir, dir_now) < 0.0:
                any_joint_flip = True
            rest_dot = _v_dot(local_rest, dir_now)
            if rest_dot < min_rest_dot:
                min_rest_dot = rest_dot

            nxt_constrained = _v_add(h, _v_mul(dir_now, l_i))
            prev_tails[i] = curr_tails[i]
            curr_tails[i] = nxt_constrained
            parent_from = rest_dir
            parent_to = dir_now
            h = nxt_constrained

        tip_vecs.append(_v_sub(curr_tails[-1], root_pos_fn(t_now)))

    return tip_vecs, any_joint_flip, min_rest_dot


def _signed_angle_in_plane(vec, rest_dir, perp_dir):
    return math.atan2(_v_dot(vec, perp_dir), _v_dot(vec, rest_dir))


def _evaluate_chain_motion(part, seg_lens, params):
    rest_dir = _rest_axis_for_part(part)
    lat_dir = (1.0, 0.0, 0.0)
    sag_perp = _v_norm(_v_cross(lat_dir, rest_dir))

    theta_0 = math.radians(20.0)
    vecs_rel, flip_60, min_dot_60 = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        _DT_60,
        steps=54,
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
    settle_time = (last_over + 1) * _DT_60 if last_over >= 0 else 0.0

    vecs_30, flip_30, min_dot_30 = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        _DT_30,
        steps=20,
        root_pos_fn=lambda t: (0.0, 0.0, 0.0),
        init_deflect_dir=lat_dir,
        init_angle_rad=theta_0,
        gravity_enabled=False,
    )
    angles30 = [_signed_angle_in_plane(v, rest_dir, lat_dir) for v in vecs_30]
    sign_flips = sum(
        1 for i in range(1, len(angles30)) if angles30[i] * angles30[i - 1] < 0.0
    )

    v_walk = 1.0
    vecs_walk, flip_walk, min_dot_walk = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        _DT_60,
        steps=36,
        root_pos_fn=lambda t: (
            0.0,
            -v_walk * min(t, 0.6) * (min(t, 0.15) / 0.15 if t < 0.15 else 1.0),
            0.0,
        ),
        gravity_enabled=True,
    )
    vecs_rest, _, _ = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        _DT_60,
        steps=30,
        root_pos_fn=lambda t: (0.0, 0.0, 0.0),
        gravity_enabled=True,
    )
    rest_eq = _v_norm(vecs_rest[-1])
    walk_deg = max(
        math.degrees(math.acos(max(-1.0, min(1.0, _v_dot(_v_norm(v), rest_eq)))))
        for v in vecs_walk[-12:]
    )

    freq_sway = 1.8
    amp_sway = 0.45 / (2.0 * math.pi * freq_sway)
    vecs_sway, flip_sway, min_dot_sway = _simulate_verlet_chain(
        seg_lens,
        params,
        rest_dir,
        _DT_60,
        steps=54,
        root_pos_fn=lambda t: (
            amp_sway * math.sin(2.0 * math.pi * freq_sway * t),
            0.0,
            0.0,
        ),
        gravity_enabled=True,
    )
    sway_peak_deg = max(
        abs(math.degrees(_signed_angle_in_plane(v, rest_dir, lat_dir)))
        for v in vecs_sway[6:]
    )

    sag_deg = abs(math.degrees(_signed_angle_in_plane(rest_eq, rest_dir, sag_perp)))

    # 任何单节不得单帧反向翻转，也不得偏折超过 110°（避开 setFromUnitVectors 180° 奇异绕轴打转区）
    min_rest_dot_all = min(min_dot_60, min_dot_30, min_dot_walk, min_dot_sway)
    no_joint_singularity = not (
        flip_60 or flip_30 or flip_walk or flip_sway
    ) and min_rest_dot_all > math.cos(math.radians(110.0))
    stable_30fps = (
        no_joint_singularity
        and max(abs(a) for a in angles30[2:]) <= 1.08 * theta_0
        and not (
            sign_flips >= len(angles30) - 3
            and max(abs(a) for a in angles30[6:]) > 0.15 * theta_0
        )
    )

    return {
        "overshoot": overshoot,
        "settle_time": settle_time,
        "walk_deg": walk_deg,
        "sway_deg": sway_peak_deg,
        "sag_deg": sag_deg,
        "stable_30fps": stable_30fps,
    }


def _build_chain_params(seg_lens, alpha_center, d_center, g_ratio, target, k_cap):
    """由无量纲角刚度 α 与阻尼 d 映射各骨节的 (k_i, d_i, g_i)，保证全链角动力学一致且不越界。"""
    m = len(seg_lens)
    denom = max(1, m - 1)
    taper_k = target["taper_k"]
    taper_d = target["taper_d"]
    _, g_hi = target["g_range"]

    grad_mean = 1.0 - 0.5 * (1.0 - taper_k) if m > 1 else 1.0
    d_grad_mean = 1.0 + 0.5 * (taper_d - 1.0) if m > 1 else 1.0

    out = []
    for i, l_i in enumerate(seg_lens):
        t = i / denom if m > 1 else 0.0
        grad_k = (1.0 - (1.0 - taper_k) * t) / grad_mean
        grad_d = (1.0 + (taper_d - 1.0) * t) / d_grad_mean

        d_i = min(0.85, max(0.30, d_center * grad_d))
        # 每节严格落在 30fps 解析稳定上界 α_max(d_i) 内，再由 k_i = α_i * l_i / dt_60 还原
        alpha_i = min(_alpha_max_30fps(d_i), max(0.05, alpha_center * grad_k))
        k_i = min(k_cap, max(0.05, (alpha_i * l_i) / _DT_60))
        g_i = max(0.0, min(g_hi, g_ratio * k_i))
        out.append((k_i, d_i, g_i))
    return out


_SOLVER_CACHE = {}


def solve_chain_spring_params(part: str, seg_lens, sp_norm=0.35, k_cap=4.0):
    """在真实 VRM Verlet 特征根稳定域 (α, d) 内求解满足目标动力学曲线的最优链参数。"""
    seg_lens = [max(0.01, float(l)) for l in seg_lens] or [0.05]
    part_key = part if part in MOTION_TARGETS else "other"
    cache_key = (
        part_key,
        tuple(round(l, 3) for l in seg_lens),
        round(float(sp_norm), 2),
        round(float(k_cap), 2),
    )
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    tgt = MOTION_TARGETS[part_key]
    m = len(seg_lens)
    mp_min, mp_max = tgt["overshoot"]
    t95_min, t95_max = tgt["settle_time"]
    mp_mid = 0.5 * (mp_min + mp_max)
    t95_mid = 0.5 * (t95_min + t95_max)

    # 阻尼搜索区间尊重 d_base，并允许长多节链向高阻尼域扩展（不再被 0.45/0.50 锁死）
    d_lo = max(0.35, tgt["d_base"] - 0.08)
    d_hi = min(0.82, tgt["d_base"] + 0.12 + min(0.16, 0.015 * max(0, m - 3)))
    d_cands = [d_lo + (d_hi - d_lo) * (idx / 4.0) for idx in range(5)]

    # 初始重力比例按目标垂角估算（tan(sag_deg) / sin(rest_tilt)）
    rest_dir = _rest_axis_for_part(part_key)
    lat_dir = (1.0, 0.0, 0.0)
    sag_perp = _v_norm(_v_cross(lat_dir, rest_dir))
    rest_horiz = max(0.20, math.hypot(rest_dir[0], rest_dir[1]))
    g_ratio_init = math.tan(math.radians(tgt["sag_deg"])) / rest_horiz

    best_score = float("inf")
    best_pair = (_alpha_crit(tgt["d_base"]) + 0.25, tgt["d_base"])

    for d_try in d_cands:
        a_crit = _alpha_crit(d_try)
        a_max = _alpha_max_30fps(d_try)
        # 在 [0.85 * α_crit(d), α_max(d)] 解析稳定域内均匀采样 6 个角刚度候选
        a_lo = max(0.08, 0.85 * a_crit)
        alpha_cands = [a_lo + (a_max - a_lo) * (idx / 5.0) for idx in range(6)]

        for a_try in alpha_cands:
            params = _build_chain_params(
                seg_lens, a_try, d_try, g_ratio_init, tgt, k_cap
            )
            metrics = _evaluate_chain_motion(part_key, seg_lens, params)

            stab_pen = 0.0 if metrics["stable_30fps"] else 1000.0
            walk_pen = max(0.0, metrics["walk_deg"] - tgt["max_walk_deg"]) * 2.5
            sway_pen = max(0.0, metrics["sway_deg"] - tgt["max_sway_deg"]) * 3.5
            mp_pen = (
                max(0.0, mp_min - metrics["overshoot"]) * 35.0
                + max(0.0, metrics["overshoot"] - mp_max) * 35.0
                + abs(metrics["overshoot"] - mp_mid) * 5.0
            )
            t95_pen = (
                max(0.0, t95_min - metrics["settle_time"]) * 20.0
                + max(0.0, metrics["settle_time"] - t95_max) * 20.0
                + abs(metrics["settle_time"] - t95_mid) * 3.0
            )
            # 轻度偏好贴近部位基础阻尼，避免无谓过阻尼变僵
            d_bias = abs(d_try - tgt["d_base"]) * 4.0
            score = stab_pen + walk_pen + sway_pen + mp_pen + t95_pen + d_bias

            if score < best_score:
                best_score = score
                best_pair = (a_try, d_try)

    alpha_opt, d_opt = best_pair

    # 二分求解重力比例 g_ratio，使静息垂角贴合目标 sag_deg
    g_r_lo = 0.0
    g_r_hi = max(0.25, g_ratio_init * 4.0)
    g_r_opt = g_ratio_init
    target_sag = tgt["sag_deg"]

    for _ in range(6):
        g_r_mid = 0.5 * (g_r_lo + g_r_hi)
        p_test = _build_chain_params(seg_lens, alpha_opt, d_opt, g_r_mid, tgt, k_cap)
        vecs_eq, _, _ = _simulate_verlet_chain(
            seg_lens,
            p_test,
            rest_dir,
            _DT_60,
            steps=30,
            root_pos_fn=lambda t: (0.0, 0.0, 0.0),
            gravity_enabled=True,
        )
        sag_now = abs(
            math.degrees(_signed_angle_in_plane(vecs_eq[-1], rest_dir, sag_perp))
        )
        g_r_opt = g_r_mid
        if abs(sag_now - target_sag) < 0.25:
            break
        if sag_now < target_sag:
            g_r_lo = g_r_mid
        else:
            g_r_hi = g_r_mid

    final_params = _build_chain_params(seg_lens, alpha_opt, d_opt, g_r_opt, tgt, k_cap)
    final_metrics = _evaluate_chain_motion(part_key, seg_lens, final_params)
    joint_params = list(final_params) + [final_params[-1]]

    res = (joint_params, final_metrics)
    _SOLVER_CACHE[cache_key] = res
    return res
