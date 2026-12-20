# Unified MMD to VRM 1.0 Converter

As we all know, manually modifying original models in Blender / VRoid Studio is a f***ing painful process, and it often introduces hard-to-catch bugs.

To solve this, I developed a `bpy`-based pipeline to automatically convert MMD models into the VRM 1.0 format.

I got tired of maintaining several separate `xxxmmd2vrm` repos, so I merged them into this one. It's meant to handle mainstream MMD models (especially anime / gacha game rips), and I'm still working on covering more material/bone matching cases and fixing whatever unexpected bugs pop up.

This repository is for personal, educational, and non-commercial purposes.

---

## Supported & Tested Games

Currently tested and compatible with MMD models from:

- **Honkai: Star Rail**
- **Genshin Impact**
- **Zenless Zone Zero (ZZZ)**
- **Neverness to Everness (NTE)**
- **Wuthering Waves (WuWa)**
- **Azur Promilia**
- **Punishing: Gray Raven (PGR)**
- **Snowbreak: Containment Zone**

> Other mainstream MMD models with similar structures should also be compatible.

---

## Requirements

1. **Blender** (4 ~ 5.2)
2. **Required Add-ons:**
   * **[mmd_tools](https://github.com/powup333/blender_mmd_tools)**
   * **[VRM Add-on for Blender](https://vrm-addon-for-blender.info/en/)**

---

## Model Configuration (`config.json`)

Each character directory in `public/` requires a `config.json` next to the `.blend` file. (Example below:)

```json
{
  "jp_name": "达妮娅",
  "en_name": "Dania",
  "texture_dir": "TEX",
  "vrma_path": "",
  "sparse_morphs": false,
  "fix_high_heel_rig": true,
  "metadata": {
    "vrm_name": "Dania",
    "version": "1.0.0",
    "author": "kuro games",
    "copyright": "",
    "contact": "",
    "reference": "",
    "third_party_licenses": "None",
    "other_license_url": "",
    "thumbnail_path": "",
    "avatar_permission": "onlyAuthor",
    "allow_excessively_violent_usage": false,
    "allow_excessively_sexual_usage": false,
    "commercial_usage": "personalNonProfit",
    "allow_political_or_religious_usage": false,
    "allow_antisocial_or_hate_usage": false,
    "credit_notation": "required",
    "allow_redistribution": false,
    "modification": "prohibited"
  }
}
```

---

## Usage

1. **Import PMX:** Import the `.pmx` model into Blender using `mmd_tools` and convert materials to Principled BSDF. Save the `.blend` file.
2. **Verify Setup:** Ensure `config.json` and the texture folder (`Texture2D/`, `TEX/`, or whatever matches `texture_dir`) are in the same folder as the `.blend` file.
3. **Run Pipeline:** Open `blender.py`, update the repository clone path in the code, copy the script into Blender's **Text Editor**, and click **Run Script**. The converted model will be exported to your project path.
4. **Check Model:** Now you finally have a waifu VRM model with cute in-game-like materials.

![preview](public/preview.png)

---

## Pipeline Description

1. **Extract Spring Bones** (Extract MMD rigid bodies & convert to VRM Spring Bones)
<br>↓
2. **Clean Mesh & Bones** (Fix normals, remove unused rigid bodies, joints, and auxiliary bones)
<br>↓
3. **Bind Expressions** (Normalize shape key names and bind to VRM Expressions)
<br>↓
4. **Bake Textures** (Composite eye highlights & pack UV textures)
<br>↓
5. **Setup Materials** (Configure VRM MToon shaders)
<br>↓
6. **Write Metadata** (Set VRM 1.0 metadata)
<br>↓
7. *(Optional)* **Inject Animation** (Import & attach animation files)
