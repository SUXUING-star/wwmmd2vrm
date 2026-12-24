# --- main.py ---

import importlib
import os
import sys

import bpy


def _reload_pipeline_modules():
    """强制清除 sys.modules 模块缓存，解决 Blender 环境下修改 .py 脚本不生效的结构性问题。"""
    targets = [
        "utils.spring_utils",
        "utils.spring_solver",
        "utils.skeleton_utils",
        "step0_mat_map",
        "step0_springbone",
        "step0_clean",
        "step1_bone_map",
        "step1_skeleton",
        "step2_shapekey",
        "step3_bind_vrm",
        "step4_bake_texture",
        "step5_mtoon_materials",
        "step_vrma",
        "step6_metadata",
    ]
    for mod_name in targets:
        if mod_name in sys.modules and sys.modules[mod_name] is not None:
            try:
                importlib.reload(sys.modules[mod_name])
            except Exception:
                sys.modules.pop(mod_name, None)


def resolve_config_paths(config):
    blend_dir = bpy.path.abspath("//")

    # texture_dir 完全可选：不配置时留空，由 step4 / step5 自动扫描 Blender 已导入贴图、同级目录及所有子文件夹
    tex_dir = config.get("texture_dir")
    if isinstance(tex_dir, list):
        resolved_list = []
        for p in tex_dir:
            if not p:
                continue
            resolved_list.append(
                p
                if os.path.isabs(p)
                else os.path.abspath(os.path.join(blend_dir or ".", p))
            )
        config["texture_dir"] = resolved_list
    elif isinstance(tex_dir, str) and tex_dir.strip():
        p = tex_dir.strip()
        config["texture_dir"] = (
            p
            if os.path.isabs(p)
            else os.path.abspath(os.path.join(blend_dir or ".", p))
        )
    else:
        config["texture_dir"] = ""

    models_dir = config.get("models_dir") or "."
    if not os.path.isabs(models_dir):
        config["models_dir"] = os.path.abspath(
            os.path.join(blend_dir or ".", models_dir)
        )

    blenders_dir = config.get("blenders_dir") or "."
    if not os.path.isabs(blenders_dir):
        config["blenders_dir"] = os.path.abspath(
            os.path.join(blend_dir or ".", blenders_dir)
        )

    meta = config.get("metadata", {})
    thumb = meta.get("thumbnail_path", "")
    if thumb and not os.path.isabs(thumb):
        meta["thumbnail_path"] = os.path.abspath(os.path.join(blend_dir or ".", thumb))

    vrma = config.get("vrma_path", "")
    if vrma and not os.path.isabs(vrma):
        config["vrma_path"] = os.path.abspath(os.path.join(blend_dir or ".", vrma))

    if isinstance(config.get("vrma_paths"), list):
        config["vrma_paths"] = [
            os.path.abspath(os.path.join(blend_dir or ".", p))
            if p and not os.path.isabs(p)
            else p
            for p in config["vrma_paths"]
        ]

    return config


def run(config):
    _reload_pipeline_modules()

    import step0_clean
    import step1_skeleton
    import step2_shapekey
    import step3_bind_vrm
    import step4_bake_texture
    import step5_mtoon_materials
    import step6_metadata
    import step_vrma

    config = resolve_config_paths(config)

    jp = config["jp_name"]
    en = config["en_name"]
    tex = config.get("texture_dir") or None

    no_compress = bool(config.get("no_compress", False))
    raw_max_tex = config.get("max_tex_size", 1024)
    max_tex_size = 0 if (no_compress or raw_max_tex is None) else int(raw_max_tex)
    compress_textures = (
        False if no_compress else bool(config.get("compress_textures", True))
    )

    max_bones = int(config.get("max_bones", 280))
    ground_to_zero = bool(config.get("ground_to_zero", True))
    fix_high_heel_rig = bool(config.get("fix_high_heel_rig", False))

    bind_expressions = config.get("bind_expressions", True)

    print(f"\n>>> [wwmmd2vrm] 开始处理模型: {jp} -> {en}")
    print(f"   [路径] VRM 导出目录: {config['models_dir']}")
    print(
        f"   [路径] 贴图来源: {tex if tex else '自动扫描(Blender贴图 + 模型同级及全部子目录)'} "
        f"(max_tex_size={max_tex_size}, compress_textures={compress_textures}, "
        f"max_bones={max_bones}, ground_to_zero={ground_to_zero}, fix_high_heel_rig={fix_high_heel_rig})"
    )

    step0_clean.run()
    step1_skeleton.run(
        jp,
        en,
        max_bones=max_bones,
        ground_to_zero=ground_to_zero,
        fix_high_heel_rig=True,
    )
    step2_shapekey.run()
    step3_bind_vrm.run(bind_expressions=bind_expressions)
    step4_bake_texture.run(
        tex, max_tex_size=max_tex_size, compress_textures=compress_textures
    )
    step5_mtoon_materials.run(tex)
    step_vrma.run(config)
    step6_metadata.run(config)
