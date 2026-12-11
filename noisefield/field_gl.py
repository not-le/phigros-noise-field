"""GPU（GLSL）版噪域合成 —— ``Unlit/ActiveBlock`` + ``Unlit/DisabledBlock`` 片元。

设计：**低分辨率 RT 链留在 CPU**（1/8 屏的 6 张掩码 + compose/edge，几毫秒），
本模块只把原本最贵的逐像素数学（``block_field.active_block``，1080p 约 0.2-0.9 s/帧）
整段搬到 GPU 全屏片元里（约 1-2 ms/帧）。

与 CPU 的等价性由 ``tools/block_field_self_test.py`` 的 GL-vs-CPU 差分盯：
所有采样（``_sample`` / ``_snap`` / ``_mirror_uv``）、HSV、混合公式都逐条照抄
``block_field.py`` 的 numpy 实现。

用法（由 ``gl_backend.GLRenderer`` 驱动）::

    bf = GLBlockField(gl, width, height)   # 建 program / 纹理
    bf.upload(inputs)                      # inputs = block_field.gpu_inputs(...)
    bf.draw(inputs)                        # FBO 已绑、且本帧背景已画完
    bf.close()
"""
from __future__ import annotations

import os

import numpy as np

_VERT = """
#version 330 core
out vec2 v_uv;
void main()
{
    // 无 VBO 的全屏三角形（gl_VertexID）；uv 与 CPU 的 (uvx, uvy) 同约定：
    // 左=0、右=1、**上=1**。
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0,
                  gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_uv = vec2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
}
"""

_FRAG = """
#version 330 core
in vec2 uv;
out vec4 fragColor;

uniform int       u_bpass;            // 0 = 预告(DisabledBlock) / 1 = ActiveBlock
uniform sampler2D u_mask;             // pass0: preview 掩码；pass1: compose
uniform sampler2D u_effect;
uniform sampler2D u_ready;
uniform sampler2D u_disn;
uniform sampler2D u_diss;
uniform sampler2D u_scene;            // 当前帧（背景+预告）的 1:1 拷贝
uniform sampler2D u_displace;         // BlockNoise1 256² R8（Point / Mirror）
uniform sampler2D u_spark;            // SparkMap 128² R8（Point / Repeat）

uniform float u_flip_v;                // 1 = 低分辨率纹理行 0 = 图像底（GPU 原生 RT）
uniform ivec2 u_low;                  // (lw, lh) 块 RT 掩码
uniform ivec2 u_lowe;                 // effectRT 尺寸（= 2x 块 RT）
uniform float u_eff_nearest;          // 1 = `_EffectRT` 按纹素中心取（APK 行为）；0 = A/B（PHI_EFFECT_LINEAR=1）
uniform vec2  u_frame;                // (W, H)
uniform vec2  u_scene_grid;           // (W/3, H/3)
uniform vec2  u_disp_st;              // DISPLACE_ST
uniform vec2  u_spark_st;             // SPARK_ST
uniform vec2  u_disp_dir;             // normalize(DisplaceDirection)
uniform float u_time;
uniform float u_disp_speed;
uniform float u_disp_strength;
uniform float u_bg_scale;
uniform float u_edge_opacity;
uniform vec3  u_fill_color;
uniform vec3  u_edge_color;
uniform vec3  u_spark_tint;
uniform vec3  u_shine_color;
uniform float u_fill_strength;
uniform float u_fill_opacity;
uniform float u_spark_opacity;
uniform float u_spark_shift;
uniform float u_spark_dist;
uniform float u_blend_intensity;
uniform float u_shine_brightness;
uniform float u_shine_speed;
uniform vec3  u_preview_fill;
uniform vec3  u_preview_tint;
uniform float u_preview_opacity;
uniform float u_preview_disp_speed;
uniform float u_preview_spark_opacity;
// ★ 2026-12-05 预告层（Unlit/DisabledBlock）块本地 uv0 与它自己的 ST：
//   之前只在 Python 侧加了 uniform 名/贴图，漏了这里的声明 → 整个 block-field
//   program 编译失败 → GL 静默退回 CPU 全帧噪域（帧时间 0.5~1.2 s）。补上。
uniform sampler2D u_puvu;             // 块本地 uv0.x（1/8 屏 R32F）
uniform sampler2D u_puvv;             // 块本地 uv0.y（1/8 屏 R32F）
uniform vec2  u_preview_disp_st;      // DisabledBlock._DisplaceMap_ST = (0.5, 0.2)
uniform vec2  u_preview_spark_st;     // DisabledBlock._SparkMap_ST   = (3.0, 1.2)
uniform float u_preview_spark_disp;   // _SparkDisplaceIntensity = 2.29
uniform float u_preview_has_uv;       // 1 = 有块本地 uv 场
uniform sampler2D u_fade;
uniform sampler2D u_parmask;   // 1=生效区（可扭曲），0=appear 区（不扭曲）
uniform sampler2D u_noise;     // FD_Noise_00000 256² R8（appear 区的颗粒）             // HiddenAfter 淡出权重（1/8 屏 R32F）
uniform float u_has_fade;             // 1 = 本帧有淡出块


const float TRUNC_BIAS = 0.5 / 255.0;

// CPU 的取样坐标是 float64 算的（`A`/`dir` 是 Python float，与 float32 数组混合会升为
// float64），恰好落在 texel 边界时 floor 取上界；GPU 全 float32 会取成下界 → 贴图各翻
// 一格。加一个远小于 1 texel 的 epsilon，把这类"精确边界"的取向拉回 CPU。
const float TEXEL_EPS = 1.0e-3;

// ---- 采样：逐条对应 block_field.py 的 numpy 路径 ---------------------------

// CPU `_upload_f32` 用 glTexImage2D 直接传 numpy 数组：numpy **行 0 → texel 行 0**，
// 而 numpy 行 0 = 图像**顶**，所以 texel 行 0 = 顶（自顶向下）。
// `block_field_gpu` 的 RT 则是读出时与 numpy 同序 —— 但 RT 是用 FBO 画的，
// 片元的 gl_FragCoord.y 自下而上，画出来的内容 texel 行 0 = 图像**底**。
// 两个来源的行序相反，必须靠 `u_flip_v` 区分：
//   u_flip_v = 0 → texel 行 0 = 图像顶（CPU 上传）→ 行号直接用 floor((1-v)*h)
//   u_flip_v = 1 → texel 行 0 = 图像底（GPU RT）  → 行号要再翻一次
vec2 lf_rc(sampler2D tex, vec2 uv, ivec2 sz)
{
    int x = clamp(int(floor(uv.x * float(sz.x))), 0, sz.x - 1);
    int y = clamp(int(floor((1.0 - uv.y) * float(sz.y))), 0, sz.y - 1);
    if (u_flip_v > 0.5) y = sz.y - 1 - y;      // GPU 原生 RT：行 0 = 底 → 换成"行 0 = 顶"
    return vec2(x, y);
}

// _upscale(nearest) + 取该像素：dst(x,y) -> src[floor(x*lw/W)]
float low_fetch(sampler2D tex, vec2 uv)
{
    ivec2 sz = ivec2(u_low.x, u_low.y);
    vec2 rc = lf_rc(tex, uv, sz);
    return texelFetch(tex, ivec2(rc), 0).r;
}

// 低分辨率掩码的双线性取样（**2026-12-07 起不再用于主路径**：D15 定案掩码 RT 全是
// Point、APK 无软边，主路径改用 `low_fetch`。此函数保留给调试/对照）。
float low_lin(sampler2D tex, vec2 uv)
{
    ivec2 sz = ivec2(u_low.x, u_low.y);
    float cx = uv.x * float(sz.x) - 0.5;
    float ry = (1.0 - uv.y) * float(sz.y) - 0.5;
    int x0 = int(floor(cx));
    int y0 = int(floor(ry));
    float fx = cx - float(x0);
    float fy = ry - float(y0);
    float acc = 0.0;
    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = 0; dx <= 1; ++dx) {
            int xi = clamp(x0 + dx, 0, sz.x - 1);
            int yt = clamp(y0 + dy, 0, sz.y - 1);
            int yi = (u_flip_v > 0.5) ? (sz.y - 1 - yt) : yt;
            float wgt = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
            acc += texelFetch(tex, ivec2(xi, yi), 0).r * wgt;
        }
    }
    return acc;
}

// effectRT 是块 RT 的 2 倍（`edge_mask(..., effect_scale=2)`），单独一套尺寸
float low_fetch_eff(sampler2D tex, vec2 uv)
{
    ivec2 sz = ivec2(u_lowe.x, u_lowe.y);
    vec2 rc = lf_rc(tex, uv, sz);
    return texelFetch(tex, ivec2(rc), 0).r;
}

// ★ 2026-12-07 定案：`_EffectRT` 创建成 Bilinear，但 ActiveBlock.fragment 取样前先把
// uv `floor(uv*size)+0.5` 吸附到 effectRT 纹素中心（GLES3 反编译 209-213 行），双线性在
// 中心点退化为 Point ⇒ 描边实际按 4 px 网格量化。默认 nearest；`PHI_EFFECT_LINEAR=1` 是
// 纯 A/B（与 CPU 的 `_upscale(..., nearest=False)` 同公式，像素中心对齐 + u_flip_v 翻行）。
float low_lin_eff(sampler2D tex, vec2 uv)
{
    if (u_eff_nearest > 0.5)
        return low_fetch_eff(tex, uv);            // APK 行为（吸附到纹素中心 = Point）
    ivec2 sz = ivec2(u_lowe.x, u_lowe.y);
    float cx = uv.x * float(sz.x) - 0.5;
    float ry = (1.0 - uv.y) * float(sz.y) - 0.5;
    int x0 = int(floor(cx));
    int y0 = int(floor(ry));
    float fx = cx - float(x0);
    float fy = ry - float(y0);
    float acc = 0.0;
    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = 0; dx <= 1; ++dx) {
            int xi = clamp(x0 + dx, 0, sz.x - 1);
            int yt = clamp(y0 + dy, 0, sz.y - 1);
            int yi = (u_flip_v > 0.5) ? (sz.y - 1 - yt) : yt;
            float wgt = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
            acc += texelFetch(tex, ivec2(xi, yi), 0).r * wgt;
        }
    }
    return acc;
}

// _mirror_uv（mod 2 镜像）+ Point 取样。
// 注意 CPU `_sample` 里 v 向上、行号 = floor((1-v)*h)，这里必须同样翻转。
float mirror_pt(sampler2D tex, vec2 uv)
{
    vec2 p = mod(uv, 2.0);
    p = mix(p, 2.0 - p, step(1.0, p));
    ivec2 sz = textureSize(tex, 0);
    ivec2 c = ivec2(floor(vec2(clamp(p.x, 0.0, 1.0) * float(sz.x),
                               clamp(1.0 - p.y, 0.0, 1.0) * float(sz.y)) + TEXEL_EPS));
    c = clamp(c, ivec2(0), sz - ivec2(1));
    return texelFetch(tex, c, 0).r;
}

// _sample(wrap="repeat", nearest=True)
float repeat_pt(sampler2D tex, vec2 uv)
{
    ivec2 sz = textureSize(tex, 0);
    vec2 f = vec2(fract(uv.x), fract(1.0 - uv.y));
    ivec2 c = ivec2(floor(f * vec2(sz) + TEXEL_EPS));
    c = clamp(c, ivec2(0), sz - ivec2(1));
    return texelFetch(tex, c, 0).r;
}

// _snap：floor(uv*S/B)*B + B*0.5 再除回 uv
vec2 snap_uv(vec2 uv)
{
    float b = u_bg_scale;
    vec2 px = floor(uv * u_frame / b + TEXEL_EPS) * b + b * 0.5;
    return px / u_frame;
}

// _SceneColor：CPU 先 1/6 Point 下采样再 Point 采样 → 等价于按纹素中心取源像素
// （src = 格心所在像素；2026-12-07 从 `c*ratio`(格左上角) 改为格心，与 CPU 对齐）
// ★ 2026-12-06：越界 uv 用 **clamp**（不是 fract/repeat）—— APK 的 sceneColorRT
//   是 RenderTexture，CreateRenderTexture 只写 FilterMode、没写 WrapMode，
//   Unity RenderTexture 默认 WrapMode = Clamp。旧代码用 fract → 屏幕右边缘
//   `snap_uv(uv)+par` 越过 1 之后会绕回左边缘的整帧拷贝（噪声域右边缘出现
//   左侧长条/键的像）。CPU `block_field.active_block` 已同步改 wrap="clamp"。
vec3 scene_pt(vec2 uv)
{
    vec2 f = vec2(clamp(uv.x, 0.0, 1.0), clamp(1.0 - uv.y, 0.0, 1.0));
    ivec2 c = ivec2(floor(f * u_scene_grid + TEXEL_EPS));
    c = clamp(c, ivec2(0), ivec2(u_scene_grid) - 1);
    vec2 ratio = u_frame / u_scene_grid;
    // 2026-12-07：取的是该纹素**中心**落在的源像素，不是格子左上角。
    //   APK 的 sceneColorRT 是 `cmd.Blit` 把整帧按 Point 采到 1/6 RT：纹素 i 覆盖屏幕
    //   [6i, 6i+6)，dst 像素中心在 uv 的 (i+0.5)/6 处 ⇒ 取到的源像素 = floor((i+0.5)*6)
    //   = 6i+3（格心）。旧代码用 `c * ratio` = 6i（格左上角），与 CPU
    //   `_downscale_point`（cv2 INTER_NEAREST 同样取格心）差 3 px，是 CPU/GL 那 1.x%
    //   差异的一部分。
    ivec2 src = ivec2(floor((vec2(c) + 0.5) * ratio));
    src = clamp(src, ivec2(0), ivec2(u_frame) - 1);
    return texelFetch(u_scene, src, 0).rgb;
}

// _displace_field（active；带 _snap 马赛克）
void displace_active(vec2 uv, out float disp_avg, out vec2 par)
{
    float a = u_time * 0.05 * u_disp_speed;        // TIME_X_SCALE = 1/20
    vec2 base = uv * u_disp_st;
    vec2 perp = vec2(-u_disp_dir.y, u_disp_dir.x);
    float d_a = mirror_pt(u_displace, snap_uv(base + u_disp_dir * a));
    float d_b = mirror_pt(u_displace, snap_uv(base + perp * a));
    disp_avg = (d_a + d_b) * 0.5;
    float e_a = d_a - 0.5;
    float e_b = d_b - 0.5;
    par = vec2(u_disp_dir.x * e_a + perp.x * e_b,
               u_disp_dir.y * e_a + perp.y * e_b) * u_disp_strength;
    // ★ 2026-12-06：appear（未生效）区不做流场扭曲 —— 与 CPU 的 `par_mask` 对应。
    // CPU 默认把 appear 区的位移场**冻结在 t=0**（保留颗粒幅度、不随时间漂移），
    // 所以这里也算一份 a=0 的位移场，再按掩码混。
    float pm = low_fetch(u_parmask, uv);
    if (pm < 0.5) {
        vec2 b0 = uv * u_disp_st;
        float s_a = mirror_pt(u_displace, snap_uv(b0));
        float s_b = mirror_pt(u_displace, snap_uv(b0));
        float e0 = s_a - 0.5;
        disp_avg = (s_a + s_b) * 0.5;
        par = vec2(u_disp_dir.x * e0 + perp.x * e0,
                   u_disp_dir.y * e0 + perp.y * e0) * u_disp_strength;
    }
}

// block_field.rgb2hsv（HLSL RGBtoHSV）
vec3 rgb2hsv(vec3 c)
{
    float mx = max(max(c.r, c.g), c.b);
    float mn = min(min(c.r, c.g), c.b);
    float d = mx - mn;
    float e = 1.0e-10;
    float rc = (d > e) ? (mx - c.r) / (d + e) : 0.0;
    float gc = (d > e) ? (mx - c.g) / (d + e) : 0.0;
    float bc = (d > e) ? (mx - c.b) / (d + e) : 0.0;
    float hue;
    if (mx == c.r)      hue = bc - gc;
    else if (mx == c.g) hue = 2.0 + rc - bc;
    else                hue = 4.0 + gc - rc;
    hue = mod(hue / 6.0, 1.0);
    float sat = (mx > e) ? d / (mx + e) : 0.0;
    return vec3(hue, sat, mx);
}

// block_field._hsv2rgb_hue
vec3 hsv2rgb_hue(vec3 hsv)
{
    vec3 t = vec3(mod(hsv.x + 1.0, 1.0),
                  mod(hsv.x + 0.666666687, 1.0),
                  mod(hsv.x + 0.333333343, 1.0));
    t = abs(t * 6.0 - 3.0) - 1.0;
    t = clamp(t, 0.0, 1.0);
    return (t - 1.0) * hsv.y + 1.0;
}

// 用片元坐标重建 CPU 的 uv 网格（float32 同公式 → 逐位一致），
// 不用顶点插值出的 uv（差 1ulp，会在贴图 texel 边界处翻格）。
vec2 frag_uv()
{
    return vec2((floor(gl_FragCoord.x) + 0.5) / u_frame.x,
                1.0 - (floor(gl_FragCoord.y) + 0.5) / u_frame.y);
}

void main()
{
    vec2 uv = frag_uv();
    if (u_bpass == 2) {                       // 调试视图：掩码直出（PHI_BFGL_DEBUG=2）
        fragColor = vec4(low_fetch(u_mask, uv), low_fetch_eff(u_effect, uv),
                         low_fetch(u_disn, uv), 1.0);
        return;
    }
    if (u_bpass == 3) {                       // 调试：位移场（PHI_BFGL_DEBUG=3）
        float da;
        vec2 pp;
        displace_active(uv, da, pp);
        fragColor = vec4(da, pp.x * 0.5 + 0.5, pp.y * 0.5 + 0.5, 1.0);
        return;
    }
    if (u_bpass == 4) {                       // 调试：scene 取样（PHI_BFGL_DEBUG=4）
        float da;
        vec2 pp;
        displace_active(uv, da, pp);
        fragColor = vec4(scene_pt(snap_uv(uv) + pp), 1.0);
        return;
    }
    if (u_bpass == 0) {
        // ---- Unlit/DisabledBlock fill（block_field.preview_fill）------------
        // ★ 2026-12-05 按 APK 片元重写：varying 用**块本地 uv0**（mesh TEXCOORD0），
        //   位移用 DisabledBlock 自己的 _DisplaceMap_ST=(0.5,0.2)，
        //   星屑 = PointNoise(uv0*_SparkMap_ST + par*_SparkDisplaceIntensity)，
        //   强度 = mid=(d1+d2)/2；以前错用了 ActiveBlock 的 ST 和屏幕 uv。
        // ★ 2026-12-07 D15：掩码 RT 全是 Point（`BlockRender.Start` 13 张 RT 里 12 张
        //   filter=0），APK 没有"软边平涂" ⇒ 用 nearest（`low_fetch`），与 CPU 一致。
        float mask = low_fetch(u_mask, uv);
        float a = mask * u_preview_opacity;
        if (a <= 0.0)
            discard;
        vec2 uv0 = uv;
        if (u_preview_has_uv > 0.5) {
            uv0 = vec2(low_fetch(u_puvu, uv), low_fetch(u_puvv, uv));
        }
        vec2 uv2 = uv0 * u_preview_disp_st;
        vec2 uv3 = uv0 * u_preview_spark_st;
        float speed = u_time * 0.05 * u_preview_disp_speed;
        vec2 perp = vec2(-u_disp_dir.y, u_disp_dir.x);
        float d1 = mirror_pt(u_displace, uv2 + u_disp_dir * speed);
        float d2 = mirror_pt(u_displace, uv2 + perp * speed);
        float mid = (d1 + d2) * 0.5;
        vec2 par = u_disp_dir * (d1 - 0.5) + perp * (d2 - 0.5);
        vec3 add = vec3(0.0);
        if (mid > 0.0) {
            float spark = repeat_pt(u_spark, uv3 + par * u_preview_spark_disp);
            add = mid * spark * u_preview_spark_opacity * u_preview_tint;
        }
        fragColor = vec4(u_preview_fill + add - vec3(TRUNC_BIAS), a);
        return;
    }

    // ---- Unlit/ActiveBlock（block_field.active_block）----------------------
    float compose = low_fetch(u_mask, uv);
    float effect  = low_lin_eff(u_effect, uv);   // ★ `_EffectRT` 是唯一 Bilinear 的 RT
    float ready   = low_fetch(u_ready, uv);    // ★ D15：掩码 RT Point ⇒ nearest（与 CPU 一致）
    float disn    = low_fetch(u_disn, uv);
    float diss    = low_fetch(u_diss, uv);

    float diff_r  = abs(diss - disn);
    // ★ 2026-12-06 实测报「GPU 渲染有部分白扫光边缘仍然没有和红色边缘对齐」：
    //   CPU 端已经改成 `d_shine = ready`（白扫光可见范围 = 与平涂同一张 ready 掩码），
    //   但 GL 这边还留着旧的 `ready * diff_r` —— `diff_r` 来自 `low_fetch`（nearest，
    //   1/8 屏硬边），它把扫光的可见边界又砍回 8 px 硬边，于是扫光边缘比红色平涂
    //   边缘少一圈/错一格。这里与 CPU 对齐：`d_shine` / `cover` 都只用 `ready`。
    //   （2026-12-07 D15 起两者都是 nearest，与 APK 的 Point RT 一致。）
    float d_shine = ready;
    float base    = effect + compose;
    float cover   = ready + base - 9.99999975e-05;
    if (cover < 0.0)
        discard;                                     // in_band == false
    bool has_fill = base > 9.99999975e-05;
    if (abs(uv.x - 0.5) * u_frame.x >= u_frame.y * 0.888888896)
        discard;                                     // [F:132-135] 16:9 裁边

    float edge_i = effect * u_edge_opacity;
    float disp_avg;
    vec2 par;
    displace_active(uv, disp_avg, par);

    float spark_v = repeat_pt(u_spark, uv * u_spark_st + par * u_spark_dist);
    vec3 scene = scene_pt(snap_uv(uv) + par);
    vec3 s2 = clamp(2.0 * scene - 1.0, 0.0, 1.0);
    if (spark_v > 0.0 && disp_avg > 0.0) {
        vec3 lay = (spark_v * disp_avg) * u_spark_tint * u_spark_opacity;
        vec3 hsv = rgb2hsv(scene);
        // [F:259-269] hh/ss/vv 是三个**标量**，rgb_h 只用 hh/ss（vv 不进 hsv2rgb）
        vec3 hsv2 = vec3(lay.r * u_spark_shift + abs(hsv.x),
                         lay.g * u_spark_shift + hsv.y,
                         lay.b * u_spark_shift + hsv.z);
        vec3 rgb_h = hsv2rgb_hue(hsv2);
        float vv = hsv2.z;
        vec3 m = rgb_h * vv;
        vec3 two = m + m;
        vec3 a10 = lay * two;
        vec3 b7 = (1.0 - vv * rgb_h) * 2.0;
        vec3 dv2 = 1.0 - b7 * (1.0 - lay);
        vec3 res = vec3((m.r >= 0.5) ? dv2.r - two.r * lay.r : 0.0,
                        (m.g >= 0.5) ? dv2.g - two.g * lay.g : 0.0,
                        (m.b >= 0.5) ? dv2.b - two.b * lay.b : 0.0);
        s2 = clamp(res + a10, 0.0, 1.0);
    }

    vec3 fill = u_fill_color - disp_avg * u_blend_intensity;
    vec3 col = fill + (s2 - fill) * u_fill_strength;
    col = col * compose;
    // ★ 2026-12-06：appear（未生效）区改用噪声颗粒（不用 scene 派生结构，否则像被扭曲）。
    if (low_fetch(u_parmask, uv) < 0.5) {
        float nz = repeat_pt(u_noise, uv * 4.0);
        float mod_n = 1.0 + (nz * 2.0 - 1.0) * 1.3;
        col = u_fill_color * 0.48 * mod_n * compose;
    }
    col = u_edge_color * edge_i + col;
    float alpha = compose * u_fill_opacity + edge_i;

    float k = sin(u_time * u_shine_speed) * 0.5 + 1.0;
    vec3 shine = u_shine_color * (u_shine_brightness * k) * d_shine;
    col = has_fill ? col : vec3(0.0);
    col = col + shine * d_shine;
    alpha = clamp(alpha * (has_fill ? 1.0 : 0.0), 0.0, 1.0);
    // ★ HiddenAfter 淡出权重（CPU 侧 `rts.fade_weight`）：块离开 enable 后按
    // 1-(t-disable)/(disappear-disable) 渐隐，CPU 路径是乘在合成 alpha 上，这里照做。
    if (u_has_fade > 0.5) {
        alpha = alpha * low_fetch(u_fade, uv);
    }
    fragColor = vec4(col - vec3(TRUNC_BIAS), alpha);
}
"""

#: 采样器从 8 号纹理单元起（0-7 是主程序的 bg/sprites/lut/noise，不能占用）
_BASE_UNIT = 8

#: GPU 原生帧里 _SAMPLERS 名字 → ``block_field_gpu.render()`` 返回 dict 的键。
_GPU_SLOT = {
    "u_effect": "effect",
    "u_ready": "ready",
    "u_disn": "disn",
    "u_diss": "diss",
    # ★ `u_parmask` 必须在这里：GPU 原生路径会让 `upload()` 提前 return，不再走
    # `_upload_f32("u_parmask", ...)`，所以只能靠 `_bind_textures` 直接绑 GPU 纹理。
    # 缺了它 u_parmask 会一直指向一个从未上传过的空纹理（采样值 0），
    # `low_fetch(u_parmask, uv) < 0.5` 恒成立 → 整个生效区都被当成 appear 区
    # 走噪声颗粒分支，噪域覆盖率与 CPU 不同（Ametrine IN t=57 顶部 HUD 区域可见）。
    "u_parmask": "parmask",
    #: ``u_mask`` 每 pass 不同（pass0 = preview / pass1 = compose），由 ``draw()``
    #: 在调用 ``_bind_textures`` **之前**用 ``_bind_gpu_tex`` 单独绑，这里不覆盖。
}

_SAMPLERS = ("u_mask", "u_effect", "u_ready", "u_disn", "u_diss", "u_scene",
             "u_displace", "u_spark", "u_puvu", "u_puvv", "u_fade", "u_parmask",
             "u_noise")

_UNIFORMS = (
    "u_bpass", "u_flip_v", "u_low", "u_lowe", "u_eff_nearest", "u_frame", "u_scene_grid",
    "u_disp_st", "u_spark_st",
    "u_disp_dir", "u_time", "u_disp_speed", "u_disp_strength", "u_bg_scale",
    "u_edge_opacity", "u_fill_color", "u_edge_color", "u_spark_tint", "u_shine_color",
    "u_fill_strength", "u_fill_opacity", "u_spark_opacity", "u_spark_shift",
    "u_spark_dist", "u_blend_intensity", "u_shine_brightness", "u_shine_speed",
    "u_preview_fill", "u_preview_tint", "u_preview_opacity", "u_preview_disp_speed",
    "u_preview_spark_opacity", "u_preview_disp_st", "u_preview_spark_st",
    "u_preview_spark_disp", "u_preview_has_uv", "u_has_fade")


class GLBlockField:
    """噪域 GPU 合成器：1 个 program + 8 张纹理 + 1 个空 VAO。"""

    def __init__(self, gl, width: int, height: int, materials=None) -> None:
        from . import field as BF
        self.gl = gl
        self.w = int(width)
        self.h = int(height)
        self.materials = materials or BF.load_materials()
        self.params = self.materials.params
        self.lw = max(8, self.w // 8)
        self.lh = max(8, self.h // 8)
        self.ew = self.lw * 2
        self.eh = self.lh * 2
        # `sceneColorRT` = Screen/6（APK 魔数 0x2AAAAAAB × Screen::get_width()）；
        # 旧实现 /3，`PHI_SCENE_SCALE=6` 切到实机约定（见 block_field.SCENE_SCALE）。
        _sc = float(getattr(BF, "SCENE_SCALE", 3))
        self.scene_grid = (max(4, int(round(self.w / _sc))),
                           max(4, int(round(self.h / _sc))))
        self.has_preview = False
        self.has_active = False
        self.prog = None
        self.vao = None
        self._tex: dict[str, int] = {}
        self._u: dict[str, int] = {}
        self._static_done = False
        self._build()

    # -- build ---------------------------------------------------------------
    def _compile_shader(self, kind, src, label):
        gl = self.gl
        sh = gl.glCreateShader(kind)
        gl.glShaderSource(sh, src)
        gl.glCompileShader(sh)
        if not gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS):
            log = gl.glGetShaderInfoLog(sh)
            log = log.decode("utf-8", "replace") if isinstance(log, bytes) else str(log)
            gl.glDeleteShader(sh)
            raise RuntimeError("%s compile failed:\n%s" % (label, log))
        return sh

    def _build(self) -> None:
        gl = self.gl
        vs = self._compile_shader(gl.GL_VERTEX_SHADER, _VERT, "block-field vs")
        fs = self._compile_shader(gl.GL_FRAGMENT_SHADER, _FRAG, "block-field fs")
        prog = gl.glCreateProgram()
        gl.glAttachShader(prog, vs)
        gl.glAttachShader(prog, fs)
        gl.glLinkProgram(prog)
        if not gl.glGetProgramiv(prog, gl.GL_LINK_STATUS):
            log = gl.glGetProgramInfoLog(prog)
            log = log.decode("utf-8", "replace") if isinstance(log, bytes) else str(log)
            raise RuntimeError("block-field link failed:\n%s" % log)
        gl.glDetachShader(prog, vs)
        gl.glDetachShader(prog, fs)
        gl.glDeleteShader(vs)
        gl.glDeleteShader(fs)
        self.prog = prog
        self.vao = gl.glGenVertexArrays(1)
        self._tex = {name: self._new_tex() for name in _SAMPLERS}
        self._u = {n: gl.glGetUniformLocation(prog, n) for n in _UNIFORMS}
        gl.glUseProgram(prog)
        for i, name in enumerate(_SAMPLERS):
            gl.glUniform1i(gl.glGetUniformLocation(prog, name), _BASE_UNIT + i)
        gl.glUseProgram(0)

    def _new_tex(self) -> int:
        gl = self.gl
        t = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, t)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        return t

    def _upload_f32(self, name: str, arr: np.ndarray, w: int, h: int) -> None:
        gl = self.gl
        data = np.ascontiguousarray(arr, dtype=np.float32).reshape(h, w)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex[name])
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R32F, w, h, 0,
                        gl.GL_RED, gl.GL_FLOAT, data)

    def _upload_r8(self, name: str, arr: np.ndarray) -> None:
        gl = self.gl
        h, w = arr.shape[:2]
        data = np.ascontiguousarray((np.asarray(arr, np.float32) * 255.0).round()
                                    .clip(0, 255), dtype=np.uint8)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex[name])
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, w, h, 0,
                        gl.GL_RED, gl.GL_UNSIGNED_BYTE, data)

    # -- per-frame -----------------------------------------------------------
    def upload(self, inputs: dict) -> None:
        gl = self.gl
        self.lw = int(inputs["lw"])
        self.lh = int(inputs["lh"])
        self.has_active = bool(inputs.get("has_active"))
        # ★ 2026-12-06 APK 复核：appear/disabled 阶段实机上没有红色填充层
        # （见 `block_field.apply_block_field` 里的注释与 docs/NOISE_COLOR_APK_AUDIT.md
        # §12.6）。默认不画预览 pass；`PHI_PREVIEW_FILL=1` 可退回旧行为。
        self.has_preview = (inputs.get("preview") is not None
                            and os.environ.get("PHI_PREVIEW_FILL", "1") != "0")
        if inputs.get("_textures"):
            # block_field_gpu.GLBlockMasks 直接在 GPU 上算好了全部低分辨率 RT：
            # 这里不再上传像素，只把每帧的纹理句柄换成它的。
            self._gpu_inputs = inputs
            self.ew, self.eh = int(inputs["ew"]), int(inputs["eh"])
            self._ensure_static(gl)
            self._inputs = inputs
            return
        self._gpu_inputs = None
        eff = np.asarray(inputs["effect"], dtype=np.float32)
        self.ew, self.eh = int(eff.shape[1]), int(eff.shape[0])
        self._upload_f32("u_effect", eff, self.ew, self.eh)
        self._upload_f32("u_ready", inputs["ready"], self.lw, self.lh)
        self._upload_f32("u_disn", inputs["disn"], self.lw, self.lh)
        self._upload_f32("u_diss", inputs["diss"], self.lw, self.lh)
        _pm = inputs.get("parmask")
        self._upload_f32("u_parmask",
                         (np.ones((self.lh, self.lw), np.float32)
                          if _pm is None else _pm), self.lw, self.lh)
        self._ensure_static(gl)
        self._inputs = inputs

    def _ensure_static(self, gl) -> None:
        """一次性上传静态贴图（位移图 / 火花图 / scene 目标）。"""
        if self._static_done:
            return
        mats = self.materials
        self._upload_r8("u_displace",
                        mats.displace if mats.displace is not None
                        else np.zeros((1, 1), np.float32))
        self._upload_r8("u_spark",
                        mats.spark if mats.spark is not None
                        else np.zeros((1, 1), np.float32))
        self._upload_r8("u_noise",
                        mats.noise if mats.noise is not None
                        else np.zeros((1, 1), np.float32))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex["u_scene"])
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB8, self.w, self.h, 0,
                        gl.GL_RGB, gl.GL_UNSIGNED_BYTE, None)
        self._static_done = True

    def _set_uniforms(self, gl, t: float) -> None:
        from . import field as BF
        p = self.params
        u = self._u
        stx, sty = BF.DISPLACE_ST
        spx, spy = BF.SPARK_ST
        dx, dy = BF._normalize2(p.get("DisplaceDirection", (1.0, 1.0)))
        gl.glUniform1f(
            u["u_flip_v"],
            1.0 if (getattr(self, "_gpu_inputs", None) is not None
                    and self._gpu_inputs.get("flip_v")) else 0.0)
        gl.glUniform2i(u["u_low"], self.lw, self.lh)
        gl.glUniform2i(u["u_lowe"], self.ew, self.eh)
        gl.glUniform1f(u["u_eff_nearest"],
                       1.0 if __import__("os").environ.get("PHI_EFFECT_LINEAR") != "1"
                       else 0.0)
        gl.glUniform2f(u["u_frame"], float(self.w), float(self.h))
        gl.glUniform2f(u["u_scene_grid"], float(self.scene_grid[0]),
                       float(self.scene_grid[1]))
        gl.glUniform2f(u["u_disp_st"], float(stx), float(sty))
        gl.glUniform2f(u["u_spark_st"], float(spx), float(spy))
        gl.glUniform2f(u["u_disp_dir"], dx, dy)
        gl.glUniform1f(u["u_time"], float(t))
        gl.glUniform1f(u["u_disp_speed"], float(p.get("DisplaceSpeed", 1.5)))
        gl.glUniform1f(u["u_disp_strength"], float(p.get("DisplaceStrength", 0.15)))
        gl.glUniform1f(u["u_bg_scale"], float(p.get("BackgroundPixelScale", 6.0)))
        gl.glUniform1f(u["u_edge_opacity"], float(p.get("EdgeOpacity", 0.8)))
        for key, name in (("FillColor", "u_fill_color"), ("EdgeColor", "u_edge_color"),
                          ("SparkTint", "u_spark_tint"), ("ShineColor", "u_shine_color")):
            c = p.get(key, (1.0, 1.0, 1.0))
            gl.glUniform3f(u[name], float(c[0]), float(c[1]), float(c[2]))
        gl.glUniform1f(u["u_fill_strength"], float(p.get("FillStrength", 0.667)))
        gl.glUniform1f(u["u_fill_opacity"], float(p.get("FillOpacity", 0.667)))
        gl.glUniform1f(u["u_spark_opacity"], float(p.get("SparkMapOpacity", 5.69)))
        gl.glUniform1f(u["u_spark_shift"], float(p.get("SparkHueShiftAmount", 0.2)))
        gl.glUniform1f(u["u_spark_dist"], float(p.get("SparkDisplaceIntensity", 2.39)))
        gl.glUniform1f(u["u_blend_intensity"],
                       float(p.get("DisplaceBlendIntensity", 0.411)))
        gl.glUniform1f(u["u_shine_brightness"], float(p.get("ShineBrightness", 0.12)))
        gl.glUniform1f(u["u_shine_speed"], float(p.get("ShineSpeed", 37.9)))
        pf = p.get("DisabledFillColor", (0.497, 0.1377, 0.1377))
        gl.glUniform3f(u["u_preview_fill"], float(pf[0]), float(pf[1]), float(pf[2]))
        pt = p.get("DisabledSparkTint", (0.3113, 0.0778, 0.0778))
        gl.glUniform3f(u["u_preview_tint"], float(pt[0]), float(pt[1]), float(pt[2]))
        gl.glUniform1f(u["u_preview_opacity"], float(p.get("DisabledFillOpacity", 0.4)))
        gl.glUniform1f(u["u_preview_disp_speed"],
                       float(p.get("DisabledDisplaceSpeed", 0.30)))
        gl.glUniform1f(u["u_preview_spark_opacity"],
                       float(p.get("DisabledSparkMapOpacity", 3.5)))
        gl.glUniform2f(u["u_preview_disp_st"], 0.5, 0.2)      # DisabledBlock._DisplaceMap_ST
        gl.glUniform2f(u["u_preview_spark_st"], 3.0, 1.2)    # DisabledBlock._SparkMap_ST
        gl.glUniform1f(u["u_preview_spark_disp"],
                       float(p.get("DisabledSparkDisplaceIntensity", 2.29)))

    def _bind_gpu_tex(self, gl, name: str, tex) -> None:
        """把一个 GPU 原生纹理（GLBlockMasks 的 RT）当作 self._tex[name] 使用。"""
        unit = _BASE_UNIT + _SAMPLERS.index(name)
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, int(tex))

    def _bind_textures(self, gl) -> None:
        gpu = getattr(self, "_gpu_inputs", None)
        for i, name in enumerate(_SAMPLERS):
            gl.glActiveTexture(gl.GL_TEXTURE0 + _BASE_UNIT + i)
            if gpu is not None:
                if name == "u_mask":
                    # pass0 = preview / pass1 = compose，由 draw() 自己绑，别覆盖
                    continue
                key = _GPU_SLOT.get(name)
                if key is not None and gpu.get(key) is not None:
                    gl.glBindTexture(gl.GL_TEXTURE_2D, gpu[key])
                    continue
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex[name])

    # -- draw ----------------------------------------------------------------
    def draw(self) -> None:
        gl = self.gl
        inputs = getattr(self, "_inputs", None)
        if inputs is None:
            return
        gl.glUseProgram(self.prog)
        gl.glBindVertexArray(self.vao)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        self._set_uniforms(gl, float(inputs["t"]))

        gpu_native = bool(inputs.get("_textures"))
        if self.has_preview:
            _puv = inputs.get("preview_uv")
            if gpu_native:
                self._bind_gpu_tex(gl, "u_mask", inputs["preview"])
                # preview_uv 目前仍是 CPU 的 numpy 数组（GPU 侧未做），照旧上传
                if _puv is not None:
                    self._upload_f32("u_puvu", _puv[0], self.lw, self.lh)
                    self._upload_f32("u_puvv", _puv[1], self.lw, self.lh)
            else:
                self._upload_f32("u_mask", inputs["preview"], self.lw, self.lh)
                if _puv is not None:
                    self._upload_f32("u_puvu", _puv[0], self.lw, self.lh)
                    self._upload_f32("u_puvv", _puv[1], self.lw, self.lh)
            gl.glUniform1f(self._u["u_preview_has_uv"], 1.0 if _puv is not None else 0.0)
            self._bind_textures(gl)
            gl.glUniform1i(self._u["u_bpass"], 0)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)

        if self.has_active:
            # ★ HiddenAfter 淡出权重（CPU 里是 `rts.fade_weight`，乘在合成 alpha 上）
            _fade = inputs.get("fade")
            if _fade is not None:
                self._upload_f32("u_fade", _fade, self.lw, self.lh)
                gl.glUniform1f(self._u["u_has_fade"], 1.0)
            else:
                gl.glUniform1f(self._u["u_has_fade"], 0.0)
            if gpu_native:
                self._bind_gpu_tex(gl, "u_mask", inputs["compose"])
            else:
                self._upload_f32("u_mask", inputs["compose"], self.lw, self.lh)
            # 当前帧（背景 + 预告）→ scene 纹理（CPU 的 _SceneColor 上游）
            gl.glActiveTexture(gl.GL_TEXTURE0 + _BASE_UNIT + 5)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex["u_scene"])
            gl.glCopyTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, 0, 0, self.w, self.h)
            self._bind_textures(gl)
            import os as _os
            _dbg = _os.environ.get("PHI_BFGL_DEBUG")
            if _dbg:
                gl.glUniform1i(self._u["u_bpass"], int(_dbg))
                gl.glBlendFunc(gl.GL_ONE, gl.GL_ZERO)
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
                if not getattr(self, "_dbg_done", False):
                    self._dbg_done = True
                    buf = np.empty((self.h, self.w, 3), np.uint8)
                    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
                    gl.glReadPixels(0, 0, self.w, self.h, gl.GL_RGB,
                                    gl.GL_UNSIGNED_BYTE, buf)
                    try:
                        from PIL import Image as _I
                        _p = _os.path.abspath(__file__)
                        for _ in range(4):            # 向上找包根目录
                            _p = _os.path.dirname(_p)
                        _I.fromarray(np.ascontiguousarray(buf)).save(
                            _os.path.join(_p, "out", "_noise_audit",
                                          "dbg_shader_%s.png" % _dbg))
                    except Exception:                     # pragma: no cover
                        pass
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindVertexArray(0)
                return
            gl.glUniform1i(self._u["u_bpass"], 1)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)   # premul（CPU 默认）
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindVertexArray(0)

    def close(self) -> None:
        gl = self.gl
        try:
            if self._tex:
                gl.glDeleteTextures(list(self._tex.values()))
            if self.vao:
                gl.glDeleteVertexArrays([self.vao])
            if self.prog:
                gl.glDeleteProgram(self.prog)
        except Exception:                                # pragma: no cover
            pass
        self._tex.clear()
        self.prog = None
        self.vao = None