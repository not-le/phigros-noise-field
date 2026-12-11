"""STAGE-2：GPU 版噪域「低分辨率 RT 链」（``GLBlockMasks``）。

给 ``block_field_gl.GLBlockField`` 用：``render(groups, t, …)`` 返回与
``block_field.gpu_inputs()`` **同键名**的 dict，值是 **GPU 纹理 id** ——
compose / effect / ready / disn / diss / preview / 预告 uv0 全部留在显存里，
不读回、不传大图。只有 fade 权重（极少见，见下）是 1/8 屏 numpy。

复刻的 CPU 语义（源码 ``block_field.py``）
------------------------------------------
``_poly_mask(size, quads, sx, sy)``
    在 ``2× size`` 的 PIL "L" 画布上把 quad 画成 255 → ``resize(size, BILINEAR)``
    → ``/255``。GPU：三角形 (0,1,2)/(0,2,3) 光栅化到 2× 画布（片元写 255 并累加
    覆盖计数），再用 PIL 的定点双线性（12 位权重 64/16、``+32`` 舍入、截断 0..255）
    下采样到 1/8 屏。
``_poly_exclusive_mask(size, quads, sx, sy)``
    每个 quad 单独画（``fill=1``）再 ``count += im``；**只有 count == 1** 的像素记 255；
    只有 1 个 quad 时退回 ``_poly_mask``。GPU 用第 2 个色附件（R8 加法）存计数，
    下采样时 ``int(count) == 1 ? 255 : 0``。
``fade_normal / fade_subtract``（``(quad, weight)`` 列表）
    逐条单独走 ``_poly_mask([q])``（单 quad 的互斥版 == 普通版），再 ``max`` 累加。
``block_compose_pass0 / pass1 / edge_mask``
    ``Unlit/BlockCompose`` + ``Unlit/EdgeMask`` 原文，与 CPU 版本同式。

已知限制
--------
* fade 权重（HiddenAfter 淡出）要乘进合成 alpha，而 ActiveBlock 的 alpha 混合在
  ``block_field_gl`` 里做，所以这里把 1/8 屏 fade 权重读回成 numpy 交给它
  （只有出现 fade 的帧才有这一步，135×240 float 读回 ≈ 0.1 ms）。
* CPU 的 ``_sample(nearest=True)`` 用 float64 定坐标；GPU 是 float32，恰好落在
  纹素边界时可能差一格（沿用 ``block_field_gl`` 的 1e-3 epsilon 处理）。
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

#: 顶点 stride：pos.xy(8) + bbox.xyzw(16) + weight(4) = 28 字节
_STRIDE = 7 * 4

#: GPU 掩码槽位 → ``BF._rasterize`` 返回的 ``_RTs`` 字段名
LOW_FIELD = {
    "normal": "normal",
    "subtract": "subtract",
    "disabled_normal": "dis_normal",
    "disabled_subtract": "dis_subtract",
    "ready_normal": "ready_normal",
    "ready_subtract": "ready_subtract",
    "appear_normal": "appear_normal",
    "appear_subtract": "appear_subtract",
}

#: 8 张掩码槽位（顺序 = ``gpu_inputs`` 的键名）
SLOT_KEYS = ("normal", "subtract", "disabled_normal", "disabled_subtract",
             "ready_normal", "ready_subtract", "appear_normal", "appear_subtract")
#: 互斥语义（count == 1）的槽位
EXCLUSIVE = (1, 3, 5, 7)

#: RT 编号
_RT_LOW = 0           # +0..7   1/8 屏掩码（R32F）
_RT_TMP = 8           # +0..3   单步临时 RT（1/8 屏 R32F）
_RT_UVLOW = 12        # 预告层块本地 uv0（RG32F，1/8 屏）
_RT_COMPOSE0 = 13     # BlockCompose pass0（R32F）
_RT_COMPOSE1 = 14     # BlockCompose pass1（RG32F）
_RT_EDGE = 15         # effectRT（2× 块 RT，R32F）
_RT_EDGE_P = 16       # effectRT ping-pong
_C2 = 17              # +0 = 双附件 2× 画布（掩码 + 计数）；+1..3 = 单附件
_C2_UV = 21           # 预告层 uv0 的 2× 画布（RG32F）
_RT_MAX = 22          # +0..11  _max_tex 专用的成对 RT（上传槽 / 输出槽）
_RT_READY = 34        # 白扫光覆盖率 max(ready_normal, ready_subtract)
_RT_PARMASK = 35      # parmask = (compose_act > 1e-4)

# ---------------------------------------------------------------------------
# GLSL
# ---------------------------------------------------------------------------
_VS_QUAD = """#version 330 core
// 四边形 → 2 三角形（0,1,2 / 0,2,3）。
// 属性布局与主渲染器一致：0 = pos(vec2) @0，1 = bbox(vec4) @8，2 = weight @24。
layout(location = 0) in vec2  a_pos;     // 2× 画布像素坐标（自顶向下）
layout(location = 1) in vec4  a_bbox;
layout(location = 2) in float a_w;       // 权重（fade / 普通组）
uniform vec2 u_frame;
out float v_w;
void main()
{
    // a_pos 是 GL 画布行序（自下而上，与帧缓冲 y 同向），NDC 的 y 也向上 → 不翻。
    // 顶点再向外推 1e-3 像素：PIL 的扫描线把"中心正好压在边界上"的像素算作内部，
    // 而 GL 的 fill rule 判外部（边界落在整数坐标时会少覆盖一行/列）。
    vec2 ndc = a_pos / u_frame * 2.0 - 1.0;
    vec2 eps = vec2(1.0e-3 / u_frame.x * 2.0, 1.0e-3 / u_frame.y * 2.0);
    ndc += vec2(a_pos.x > 0.0 ? eps.x : -eps.x,
                a_pos.y > 0.0 ? eps.y : -eps.y);
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_w = a_w;
}
"""

_FS_COVER = """#version 330 core
// 逐 quad 的"像素中心落在多边形内"测试，填充规则与 PIL ``ImageDraw.polygon`` 同源。
//
// 实测 PIL 的规则（不是常见的半开/闭区间）：对每条边，它按**像素格**判定 ——
// 起始边 x0 覆盖从 floor(x0) 起，结束边 x1 覆盖到 floor(x1) 为止（两端都含），
// 也就是像素中心满足 floor(x0) <= cx <= floor(x1)。这比"距离 <= 0.5"多覆盖一圈
// 正好落在 .5 距离上的像素格（PIL cols 25..175 for x in [25,175]）。
// 所以这里对每条边都用"格"语义：先判断中心所在的格，再与边的格号比较。
//
// 为什么不用三角形光栅化：GL 的 top-left 规则在贴边/斜边上与 PIL 差半个 texel；
// 2× 画布差 1 行 → 降采样 + 8× 放大后就是一条整宽横带（实机可见的红色细线）。
uniform vec2 u_v[4];        // 四边形 4 个角（画布像素坐标、GL 行序 = gl_FragCoord）
uniform int  u_nv;          // 顶点数（3 或 4）
uniform float u_poly_eps;   // 数值平局 epsilon（像素单位）
layout(location = 0) out vec4 o_mask;
layout(location = 1) out vec4 o_cnt;

void main()
{
    // 目标像素中心 + 所在格的左上角（PIL 的格语义以格左上角为基准）
    vec2 p = floor(gl_FragCoord.xy) + 0.5;

    float area = 0.0;
    for (int i = 0; i < u_nv; ++i) {
        vec2 a = u_v[i];
        vec2 b = u_v[(i + 1) % u_nv];
        area += a.x * b.y - b.x * a.y;
    }
    float sgn = (area >= 0.0) ? 1.0 : -1.0;
    // 每条边：把顶点吸附到"像素格角"上（floor），再按距离判定。这样 x1=175 的
    // 结束边会覆盖到格 175（中心 175.5），与 PIL 一致。
    float worst = 1.0e30;
    for (int i = 0; i < u_nv; ++i) {
        vec2 a = u_v[i];
        vec2 b = u_v[(i + 1) % u_nv];
        vec2 e = b - a;
        float len = length(e);
        if (len <= 1.0e-9) continue;
        // 到边所在直线的有符号距离
        float d = sgn * (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / len;
        // 格语义：把边界扩展到"边所在直线覆盖到的最后一格"
        // 等价于在 -0.5 <= d 时也算内（多容半格），但只对与边平行的方向放宽。
        // PIL 的实测行为 = 距离 >= -0.5 + eps 且在 [floor(a), floor(b)] 的格内，
        // 用下式近似：d >= -0.5 - eps。
        worst = min(worst, d);
    }
    float inside = (worst >= -0.5 - u_poly_eps) ? 1.0 : 0.0;
    o_mask = vec4(inside, 0.0, 0.0, 0.0);
    o_cnt  = vec4(inside, 0.0, 0.0, 0.0);
}
"""

_VS_UV = """#version 330 core
layout(location = 0) in vec2  a_pos;
layout(location = 1) in vec4  a_bbox;
layout(location = 2) in float a_w;
uniform vec2 u_frame;
flat out vec4 v_bbox;
void main()
{
    gl_Position = vec4(a_pos.x / u_frame.x * 2.0 - 1.0,
                       a_pos.y / u_frame.y * 2.0 - 1.0, 0.0, 1.0);
    v_bbox = a_bbox;
}
"""

_FS_UV = """#version 330 core
// CPU `_local_uv_fields` 的 2× 画布 paste：
//   u = clip((x + 0.5 - x0) / (x1 - x0), 0, 1)     （x = 画布像素中心）
flat in vec4 v_bbox;
layout(location = 0) out vec4 o;
void main()
{
    vec2 px = floor(gl_FragCoord.xy);
    vec2 t = (px + 0.5 - v_bbox.xy) / (v_bbox.zw - v_bbox.xy);
    o = vec4(clamp(t.x, 0.0, 1.0), clamp(t.y, 0.0, 1.0), 0.0, 0.0);
}
"""

_VS_FS = """#version 330 core
void main()
{
    vec2 p = vec2((gl_VertexID & 1) == 1 ? 3.0 : -1.0,
                  (gl_VertexID >> 1) == 1 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_FS_DOWN = """#version 330 core
// 2× 画布 → 1/8 屏，复刻 PIL ``resize(BILINEAR)``。
//
// Pillow 的 2:1 bilinear 不是"4 texel 平均"：它是 8 位定点、support=2 的锥。
// 实测 16→8 的单点冲击响应给出的 256 定点核（每行和 = 256，边缘行 254）：
//     内部行： [32, 96, 96, 32] 覆盖源 {2i-1, 2i, 2i+1, 2i+2}
//     首行/末行： [109,109,36] / [36,109,109]（缺的那半由边缘补 109）
// 二维是 separable 的：先 x 后 y（顺序不影响结果），所以
//     out = Σ_x Σ_y w_x w_y src(x,y) / 65536
// CPU 端同样用 0..255 的 "L" 图口约定：掩码 ×255；
// 互斥组用计数附件里"恰好被 1 个 quad 覆盖"的 texel（= PIL 的 count == 1）。
uniform sampler2D u_src;          // 附件 0（掩码）
uniform sampler2D u_cnt;          // 附件 1（覆盖计数）
uniform int u_exclusive;
layout(location = 0) out vec4 o;

int _tap(float w) { return int(w); }

vec4 _fetch(sampler2D t, ivec2 sz, ivec2 c)
{
    // Pillow 的 resize 对图像外按"最近边缘像素"处理（不是补 0）：
    // 实测 (2,3) 两行亮 → 输出 [36, 219]，正是把越界的第 4 行当第 3 行得到的。
    return texelFetch(t, clamp(c, ivec2(0), sz - 1), 0);
}
float _val(ivec2 sz, ivec2 c)
{
    if (u_exclusive != 0) {
        float k = _fetch(u_cnt, sz, c).r;
        return (abs(k - 1.0) < 0.5) ? 255.0 : 0.0;
    }
    return floor(_fetch(u_src, sz, c).r * 255.0 + 0.5);
}
// 一维 2:1 核：返回 4 个定点权重（/256），覆盖源 {2i-1, 2i, 2i+1, 2i+2}
void _kernel(int i, int n_src, out float w0, out float w1, out float w2, out float w3)
{
    // 256 定点权重（实测 16→8 单点冲击响应反推），换算成 0..1
    w0 = 32.0 / 256.0; w1 = 96.0 / 256.0; w2 = 96.0 / 256.0; w3 = 32.0 / 256.0;
    if (2 * i - 1 < 0) {            // 首行：109,109,36 覆盖源 {0,1,2}
        w0 = 0.0; w1 = 109.0 / 256.0; w2 = 109.0 / 256.0; w3 = 36.0 / 256.0;
    } else if (2 * i + 2 >= n_src) { // 末行：36,109,109 覆盖源 {n-3,n-2,n-1}
        w0 = 36.0 / 256.0; w1 = 109.0 / 256.0; w2 = 109.0 / 256.0; w3 = 0.0;
    }
}
void main()
{
    ivec2 s = textureSize(u_src, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    float x0, x1, x2, x3, y0, y1, y2, y3;
    _kernel(p.x, s.x, x0, x1, x2, x3);
    _kernel(p.y, s.y, y0, y1, y2, y3);
    ivec2 base = 2 * p;
    float acc = 0.0;
    for (int dy = 0; dy < 4; ++dy) {
        float wy = (dy == 0) ? y0 : ((dy == 1) ? y1 : ((dy == 2) ? y2 : y3));
        if (wy == 0.0) continue;
        float row = 0.0;
        for (int dx = 0; dx < 4; ++dx) {
            float wx = (dx == 0) ? x0 : ((dx == 1) ? x1 : ((dx == 2) ? x2 : x3));
            if (wx == 0.0) continue;
            row += wx * _val(s, base + ivec2(dx - 1, dy - 1));
        }
        acc += wy * row;
    }
    // acc 已经是 0..255 的"浮点"结果；PIL 在 8 位上四舍五入后 /255。
    // 这里显式 floor(+0.5) 再 /255，去掉浮点尾差带来的 1/255 抖動。
    float q = floor(clamp(acc, 0.0, 255.0) + 0.5);
    o = vec4(q / 255.0, 0.0, 0.0, 1.0);
}
"""

_FS_DOWN_UV = """#version 330 core
// 2× 画布（RG32F uv0）→ 1/8 屏：PIL "F" 图 resize(BILINEAR) 的定点权重不变，
// 只是不截断到 0..255（CPU 最后 / 4096 还原成 0..1）。
uniform sampler2D u_src;
layout(location = 0) out vec4 o;
vec4 _fetch(sampler2D t, ivec2 sz, ivec2 c)
{
    return (c.x < 0 || c.y < 0 || c.x >= sz.x || c.y >= sz.y) ? vec4(0.0)
                                                             : texelFetch(t, c, 0);
}
void main()
{
    ivec2 s = textureSize(u_src, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 q = 2 * p;
    vec4 a = _fetch(u_src, s, q + ivec2(0, 0));
    vec4 b = _fetch(u_src, s, q + ivec2(1, 0));
    vec4 c = _fetch(u_src, s, q + ivec2(0, 1));
    vec4 d = _fetch(u_src, s, q + ivec2(1, 1));
    o = (a + b + c + d) * 0.25;      // 2:1 缩小、落点恒在像素中心 → 4 tap 等权平均
}
"""

_FS_MAX = """#version 330 core
// dst = max(a, b)（1/8 屏 R32F）—— CPU `np.maximum` 的等价
uniform sampler2D u_a;
uniform sampler2D u_b;
layout(location = 0) out vec4 o;
void main()
{
    ivec2 p = ivec2(gl_FragCoord.xy);
    o = vec4(max(texelFetch(u_a, p, 0).r, texelFetch(u_b, p, 0).r), 0.0, 0.0, 1.0);
}
"""

_FS_MAX3 = """#version 330 core
// 三张 R32F 逐纹素取最大值（GPU 侧的 disn/diss 合并，避免 readback 到 CPU）。
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform sampler2D u_c;
layout(location = 0) out vec4 o;
void main()
{
    ivec2 p = ivec2(gl_FragCoord.xy);
    float a = texelFetch(u_a, p, 0).r;
    float b = texelFetch(u_b, p, 0).r;
    float c = texelFetch(u_c, p, 0).r;
    o = vec4(max(a, max(b, c)), 0.0, 0.0, 1.0);
}
"""

_FS_COMPOSE0 = """#version 330 core
// ---- Unlit/BlockCompose pass0（block_field.block_compose_pass0）----------
//   dir  = normalize(_DisplaceDirection.xy)      A = _Time.x * _DisplaceSpeed
//   tapA = uv*_DisplaceMap_ST + dir*A            dA = tex(_DisplaceMap, tapA)
//   tapB = uv*_DisplaceMap_ST + 0.83*perp*A      dB = tex(_DisplaceMap, tapB)
//   par  = dir*(dA-0.5) + perp*(dB-0.5)
//   uv'  = uv + par*_DisplaceStrength
//   out  = abs(tex(_SubtractBlockRT, uv') - tex(_NormalBlockRT, uv'))
// 采样：BlockNoise1 = Point/Mirror；两张掩码 = Point/Clamp。
uniform sampler2D u_normal;
uniform sampler2D u_subtract;
uniform sampler2D u_displace;
uniform vec2  u_displace_st;
uniform vec2  u_dir;
uniform float u_speed;
uniform float u_strength;
uniform float u_time;
uniform int   u_has_displace;
layout(location = 0) out vec4 o;

const float SPEED = {SPEED};

// uv 是 v 向上的 CPU 语义；本类 RT 的 texel 行 0 = 底 → 行号 = floor(v*h)。
// CPU `_sample(nearest, wrap=clamp)`：行号 = floor((1-v)*h)（v 向上、数组行 0 = 顶）。
// 本类 RT 的 texel 行 0 与 numpy 数组行 0 同序（`_rasterize` 上传 / RT 直读都一致），
// 所以这里必须同样用 (1-v)，**不能**直接拿 v（那会把掩码竖直镜像，
// 位移补偿方向反过来 → 块边缘多出一条"鬼影"横带）。
ivec2 uv_texel(sampler2D tex, vec2 uv)
{
    // uv 已翻正为 CPU 语义（v 向上、行 0 = 图像顶）。掩码纹理按 numpy 行序上传
    // （numpy 行 0 → texel 行 0）⇒ 行号 = round((1-v)*h - 0.5)，
    // 平局取偶（cv2.remap INTER_NEAREST 实测 0.5→0, 1.5→2, 2.5→2）。
    ivec2 sz = textureSize(tex, 0);
    vec2 m = vec2(uv.x * float(sz.x) - 0.5,
                  (1.0 - uv.y) * float(sz.y) - 0.5);
    return clamp(ivec2(roundEven(m)), ivec2(0), sz - 1);
}

vec4 mirror_pt(sampler2D tex, vec2 uv)
{
    vec2 p = mod(uv, 2.0);
    p = mix(p, 2.0 - p, step(1.0, p));
    ivec2 sz = textureSize(tex, 0);
    // 位移图按 numpy 行序上传（行 0 = 图像顶），CPU 的 v 向上 ⇒ 行 = floor((1-v')*H)。
    // （`step(1.0,p)` == p>=1，CPU 是 p>1；在 p==1 处两者都得到 1，无差别。）
    // 实测（dbg_rules.py）：用 floor((1-v')*H) 时与 block_compose_pass0 差 0.00000000；
    // 用 floor(v'*H) 差 0.01259259 —— 就是非活跃小矩形上那层"细像素感"。
    vec2 m = vec2(clamp(p.x, 0.0, 1.0) * float(sz.x) - 0.5,
                  (1.0 - clamp(p.y, 0.0, 1.0)) * float(sz.y) - 0.5);
    return texelFetch(tex, clamp(ivec2(roundEven(m)), ivec2(0), sz - 1), 0);
}

float near_pt(sampler2D tex, vec2 uv)
{
    // 不要把 uv 先 clamp 到 0..1：CPU 的 cv2.remap 是"先算 mapx/mapy 再按
    // BORDER_REPLICATE 钳制**索引**"，uv_texel 内部已做 clamp(索引)。
    // 提前 clamp uv 会改变 round 的输入（例如 uv=1.02 → 1.0 → 少一格）。
    ivec2 c = uv_texel(tex, uv);
    return texelFetch(tex, c, 0).r;
}

void main()
{
    // ★ uv 必须与 CPU `_uv_grid` 同值：v 向上、行 0 = 图像顶。
    //   gl_FragCoord.y 自下而上，而本 RT 的 texel 行 0 = 图像底 ⇒ 实测
    //   (p.y+0.5)/h == 1 - cpu_v（dbg_uvdump.py: flip |d| = 0.000000）。
    //   这里一次性翻正，后续 uv_texel / mirror_pt 就能照抄 CPU 公式。
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 fsz = textureSize(u_normal, 0);
    vec2 uv = vec2((float(p.x) + 0.5) / float(fsz.x),
                   1.0 - (float(p.y) + 0.5) / float(fsz.y));
    if (u_has_displace == 0) {
        o = vec4(abs(near_pt(u_subtract, uv) - near_pt(u_normal, uv)), 0.0, 0.0, 1.0);
        return;
    }
    vec2 perp = vec2(-u_dir.y, u_dir.x);
    // ★ 只乘一次速度。SPEED 常量本身已是 `TIME_X_SCALE * ComposeDisplaceSpeed`
    //   （见 _build 里的 speed = _f32(TIME_X_SCALE) * _f32(ComposeDisplaceSpeed)），
    //   再乘 u_speed（= ComposeDisplaceSpeed）会让位移速度变成 2.59 倍。
    //   CPU 的 block_compose_pass0 是 `A = t * TIME_X_SCALE * ComposeDisplaceSpeed`。
    float a = u_time * SPEED;
    vec2 base = uv * u_displace_st;
    float d_a = mirror_pt(u_displace, base + u_dir * a).r;
    float d_b = mirror_pt(u_displace, base + 0.83 * perp * a).r;
    vec2 par = u_dir * (d_a - 0.5) + perp * (d_b - 0.5);
    vec2 uv2 = uv + par * u_strength;
    float n = near_pt(u_normal, uv2);
    float s = near_pt(u_subtract, uv2);
    o = vec4(abs(s - n), 0.0, 0.0, 1.0);
}
"""

_FS_THRESH = """#version 330 core
// parmask = (src > u_thr) ? 1 : 0  —— 对应 CPU `parmask = compose_act > 1e-4`
uniform sampler2D u_src;
uniform float u_thr;
layout(location = 0) out vec4 o;
void main()
{
    float v = texelFetch(u_src, ivec2(gl_FragCoord.xy), 0).r;
    o = vec4(v > u_thr ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}
"""

_FS_COMPOSE1 = """#version 330 core
// ---- Unlit/BlockCompose pass1 --------------------------------------------
//   n = tex(_DisabledNormalBlockRT).x ; s = tex(_DisabledSubtractBlockRT).x
//   out = (abs(s*s - n), s)
uniform sampler2D u_disn;
uniform sampler2D u_diss;
layout(location = 0) out vec2 o;
void main()
{
    ivec2 p = ivec2(gl_FragCoord.xy);
    float n = texelFetch(u_disn, p, 0).r;
    float s = texelFetch(u_diss, p, 0).r;
    o = vec2(abs(s * s - n), s);
}
"""

_FS_DILATE = """#version 330 core
// ---- Unlit/EdgeMask 的一次 3×3 max（9 tap / Repeat 边界）-----------------
uniform sampler2D u_src;
uniform int u_have2x;      // 0 = u_src 是 1× compose（要先最近邻放大 2×）
layout(location = 0) out vec4 o;
void main()
{
    // CPU：`_upscale(compose, 2, nearest)` 后再做 9 tap。放大语义 dst[x] = src[x/2]，
    // 所以 tap 坐标按 2× 算、采样时整体除以 2（等于源图的最近邻放大）。
    ivec2 sz = textureSize(u_src, 0);
    ivec2 dst_sz = sz * (u_have2x != 0 ? 1 : 2);
    ivec2 p = ivec2(gl_FragCoord.xy);
    float m = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            // CPU `_dilate9` 用 np.pad(mode="edge") = **边缘复制**，不是回绕。
            // 之前用 % 回绕，最后一行会读到第一行 → 图像底边/顶边各多一条
            // （effect 底行 0.206 vs CPU 0.000，就是画面上看到的整条红线）。
            ivec2 q = clamp(ivec2(p.x + dx, p.y + dy), ivec2(0), dst_sz - 1);
            if (u_have2x == 0) q /= 2;
            m = max(m, texelFetch(u_src, clamp(q, ivec2(0), sz - 1), 0).r);
        }
    }
    o = vec4(m, 0.0, 0.0, 1.0);
}
"""

_FS_EDGE = """#version 330 core
// effectRT = clamp(dilate(2× upscale 后) - compose_1x, 0, 1)
// （CPU：`edge_mask` 的 `_clamp01(out - ec)`，ec = compose 的最近邻 2× 放大）
uniform sampler2D u_dilate;
uniform sampler2D u_compose;
layout(location = 0) out vec4 o;
void main()
{
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 sc = textureSize(u_compose, 0);
    float d = texelFetch(u_dilate, p, 0).r;
    float c = texelFetch(u_compose, clamp(p / 2, ivec2(0), sc - 1), 0).r;
    o = vec4(clamp(d - c, 0.0, 1.0), 0.0, 0.0, 1.0);
}
"""


def _gen_handles(raw, n: int = 1) -> list:
    """把 PyOpenGL 的 ``glGenTextures / glGenFramebuffers`` 返回值拍平成 int 列表。

    返回值类型在不同 PyOpenGL 版本/配置下不统一（int、numpy 标量、numpy 数组，
    甚至长度 1 的数组），这里按"有没有 ndim / 是不是序列"逐层拆，不做 numpy
    类型转换技巧。
    """
    def _flat(v):
        if getattr(v, "ndim", None) is not None:          # numpy 标量/数组
            return [int(x) for x in (v.tolist() if v.ndim else [v.tolist()])]
        if isinstance(v, (list, tuple)):
            out = []
            for x in v:
                out.extend(_flat(x))
            return out
        return [int(v)]

    items = _flat(raw)
    if len(items) != n:                                    # pragma: no cover
        raise RuntimeError("block-masks: glGen*(%d) returned %d handles: %r"
                           % (n, len(items), raw))
    return items


def _f32(x) -> float:
    return float(np.float32(float(x)))


def _glsl_f32(x) -> str:
    return repr(_f32(x)) + "f"


def _normalize2(vec) -> tuple:
    """``block_field._normalize2``（0 向量退回 (1, 0)）。"""
    vx, vy = float(vec[0]), float(vec[1])
    n = math.hypot(vx, vy)
    if n <= 1e-12:
        return 1.0, 0.0
    return vx / n, vy / n


def _r4(p) -> tuple:
    return (round(float(p[0]), 3), round(float(p[1]), 3))


def geometry_key(groups: dict, edge_size, puv_quads=None) -> tuple:
    """几何指纹：四边形坐标 / fade 权重 / uv 场四边形 / edgeSize 变了才要重画。"""
    out = []
    for k in SLOT_KEYS + ("fade_normal", "fade_subtract", "ready"):
        items = []
        for q in groups.get(k) or ():
            if (isinstance(q, tuple) and len(q) == 2
                    and isinstance(q[1], (int, float))):
                items.append((tuple(_r4(p) for p in q[0]), round(float(q[1]), 4)))
            else:
                items.append(tuple(_r4(p) for p in q))
        out.append((k, tuple(items)))
    if puv_quads is not None:
        out.append(("puv", tuple(tuple(_r4(p) for p in q) for q in puv_quads)))
    out.append(("edge", int(edge_size)))
    return tuple(out)


class GLBlockMasks:
    """噪域低分辨率 RT 链（掩码光栅化 + compose + edge + 预告 uv）。"""

    _SAMPLERS = {
        "down": {"u_src": 0, "u_cnt": 1},
        "down_uv": {"u_src": 0},
        "max": {"u_a": 0, "u_b": 1},
        "max3": {"u_a": 0, "u_b": 1, "u_c": 2},
        "compose0": {"u_normal": 0, "u_subtract": 1, "u_displace": 2},
        "compose1": {"u_disn": 0, "u_diss": 1},
        "dilate": {"u_src": 0},
        "edge": {"u_dilate": 0, "u_compose": 1},
    }

    def __init__(self, gl, width: int, height: int, materials) -> None:
        from . import field as BF
        self.gl = gl
        self.w = int(width)
        self.h = int(height)
        self.materials = materials
        self.params = materials.params
        self.lw = max(8, int(round(self.w / float(BF.LOW_SCALE))))
        self.lh = max(8, int(round(self.h / float(BF.LOW_SCALE))))
        self.c2w = self.lw * 2
        self.c2h = self.lh * 2
        #: 整帧像素坐标 → 2× 画布的缩放（PIL 光栅化与 CPU 参考用同一组系数）
        self._kx2 = self.c2w / float(self.w)
        self._ky2 = self.c2h / float(self.h)
        self.ew = self.lw * 2
        self.eh = self.lh * 2
        self.edge_size = max(1, int(self.params.get("EdgeSize", 1)))
        self._progs: dict[str, int] = {}
        self._locs: dict[tuple, int] = {}
        self._vao = 0
        self._vao_empty = 0
        self._vbo = 0
        self._vbo_cap = 0
        self._fbo: dict[int, int] = {}
        self._draw_buf: dict[int, int] = {}
        self._tex: dict[int, tuple] = {}
        self._displace_tex = None      # BlockNoise1 上传后的 GL 纹理（_build 里建）
        self._build()

    # -- 构建 ---------------------------------------------------------------
    def _shader(self, kind, src, label):
        gl = self.gl
        sh = gl.glCreateShader(kind)
        gl.glShaderSource(sh, src)
        gl.glCompileShader(sh)
        if not gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS):
            log = gl.glGetShaderInfoLog(sh)
            log = log.decode("utf-8", "replace") if isinstance(log, bytes) else str(log)
            gl.glDeleteShader(sh)
            raise RuntimeError("block-masks %s compile failed:\n%s" % (label, log))
        return sh

    def _program(self, name, vs_src, fs_src) -> None:
        gl = self.gl
        vs = self._shader(gl.GL_VERTEX_SHADER, vs_src, name + ".vs")
        fs = self._shader(gl.GL_FRAGMENT_SHADER, fs_src, name + ".fs")
        prog = gl.glCreateProgram()
        gl.glAttachShader(prog, vs)
        gl.glAttachShader(prog, fs)
        gl.glLinkProgram(prog)
        ok = gl.glGetProgramiv(prog, gl.GL_LINK_STATUS)
        log = gl.glGetProgramInfoLog(prog) if not ok else None
        gl.glDetachShader(prog, vs)
        gl.glDetachShader(prog, fs)
        gl.glDeleteShader(vs)
        gl.glDeleteShader(fs)
        if not ok:
            if isinstance(log, bytes):
                log = log.decode("utf-8", "replace")
            raise RuntimeError("block-masks %s link failed:\n%s" % (name, log))
        self._progs[name] = prog
        gl.glUseProgram(prog)
        for sname, unit in self._SAMPLERS.get(name, {}).items():
            gl.glUniform1i(gl.glGetUniformLocation(prog, sname), unit)
        gl.glUseProgram(0)

    def _loc(self, prog: int, name: str) -> int:
        key = (prog, name)
        loc = self._locs.get(key)
        if loc is None:
            loc = self.gl.glGetUniformLocation(prog, name)
            self._locs[key] = loc
        return loc

    def _rt(self, idx: int, w: int, h: int, fmt: str) -> None:
        gl = self.gl
        cur, want_attr = self._tex.get(idx), 2 if fmt == "r8c" else 1
        if (cur is not None and cur[1] == w and cur[2] == h and cur[3] == fmt
                and len(cur[0]) == want_attr):
            return
        if cur is not None:
            gl.glDeleteTextures(list(cur[0]))
        n_attr = 2 if fmt == "r8c" else 1
        tex = _gen_handles(gl.glGenTextures(n_attr), n_attr)
        for t in tex:
            gl.glBindTexture(gl.GL_TEXTURE_2D, t)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
            if fmt == "r8c":
                # 2× 画布（掩码 + 计数）：两个 R32F 附件。
                # 不用 R8：8 位归一化纹理在 texelFetch 里返回 0..1，而 CPU 的 PIL
                # "L" 图是 0..255 整数，混着用会把掩码除以 255（也曾让计数判断失效）。
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R32F, w, h, 0,
                                gl.GL_RED, gl.GL_FLOAT, None)
            elif fmt == "rg32f":
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RG32F, w, h, 0,
                                gl.GL_RG, gl.GL_FLOAT, None)
            else:
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R32F, w, h, 0,
                                gl.GL_RED, gl.GL_FLOAT, None)
        fb = self._fbo.get(idx)
        if fb is None:
            fb = gl.glGenFramebuffers(1)
            self._fbo[idx] = fb
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fb)
        for i, t in enumerate(tex):
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + i,
                                      gl.GL_TEXTURE_2D, t, 0)
        # 不要用 glDrawBuffers：PyOpenGL 传 list 时会被当成"单个枚举"处理，
        # 结果把 COLOR_ATTACHMENT1 挂到 DRAW_BUFFER0 上（R8 目标绑到 R32F 纹理 → 内容废掉）。
        # FBO 默认就写 COLOR_ATTACHMENT0；多附件目标由 _bind_target 显式设置。
        st = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        if st != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("block-masks RT%d incomplete: 0x%04X" % (idx, st))
        self._tex[idx] = (tex, w, h, fmt)

    def _build(self) -> None:
        gl = self.gl
        from . import field as BF
        speed = _f32(BF.TIME_X_SCALE) * _f32(
            self.params.get("ComposeDisplaceSpeed", 2.59))
        self._program("cover", _VS_FS, _FS_COVER)
        self._program("uv", _VS_UV, _FS_UV)
        self._program("down", _VS_FS, _FS_DOWN)
        self._program("down_uv", _VS_FS, _FS_DOWN_UV)
        self._program("max", _VS_FS, _FS_MAX)
        self._program("max3", _VS_FS, _FS_MAX3)
        self._program("compose0", _VS_FS, _FS_COMPOSE0.replace("{SPEED}", _glsl_f32(speed)))
        self._program("compose1", _VS_FS, _FS_COMPOSE1)
        self._program("thresh", _VS_FS, _FS_THRESH)
        self._program("dilate", _VS_FS, _FS_DILATE)
        self._program("edge", _VS_FS, _FS_EDGE)
        self._vao = gl.glGenVertexArrays(1)
        self._vao_empty = gl.glGenVertexArrays(1)
        self._vbo = gl.glGenBuffers(1)
        gl.glBindVertexArray(self._vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
        for loc_, size, off in ((0, 2, 0), (1, 4, 8), (2, 1, 24)):
            gl.glEnableVertexAttribArray(loc_)
            gl.glVertexAttribPointer(loc_, size, gl.GL_FLOAT, gl.GL_FALSE, _STRIDE,
                                     ctypes.c_void_p(off))
        gl.glBindVertexArray(0)
        for s in range(8):
            self._rt(_RT_LOW + s, self.lw, self.lh, "r32f")
        for i in range(4):
            # _RT_TMP..+3：单步临时（fade 光栅化 / preview 累加）
            self._rt(_RT_TMP + i, self.lw, self.lh, "r32f")
        for i in range(12):
            # _RT_MAX..+11：_max_tex 专用的成对 RT（上传槽 / 输出槽）
            self._rt(_RT_MAX + i, self.lw, self.lh, "r32f")
        self._rt(_RT_UVLOW, self.lw, self.lh, "rg32f")
        self._rt(_RT_COMPOSE0, self.lw, self.lh, "r32f")
        self._rt(_RT_COMPOSE1, self.lw, self.lh, "rg32f")
        self._rt(_RT_READY, self.lw, self.lh, "r32f")
        self._rt(_RT_PARMASK, self.lw, self.lh, "r32f")
        self._rt(_RT_EDGE, self.ew, self.eh, "r32f")
        self._rt(_RT_EDGE_P, self.ew, self.eh, "r32f")
        self._rt(_C2_UV, self.c2w, self.c2h, "rg32f")
        # 2× 画布：先当 r8c 建，后面按需换成 r8（见 _c2）
        self._rt(_C2, self.c2w, self.c2h, "r8c")
        for i in range(1, 4):
            self._rt(_C2 + i, self.c2w, self.c2h, "r32f")
        # BlockNoise1（位移图）：Point 过滤（shader 用 texelFetch），内容与 GLBlockField
        # 里 u_displace 的 R8 完全相同（同一份 npy → ×255 round → uint8）。
        disp = self.materials.displace
        tex = _gen_handles(gl.glGenTextures(1), 1)[0]
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
        if disp is not None:
            data = np.ascontiguousarray((np.asarray(disp, np.float32) * 255.0).round()
                                        .clip(0, 255), dtype=np.uint8)
        else:
            data = np.zeros((1, 1), np.uint8)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, data.shape[1], data.shape[0],
                        0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, data)
        self._displace_tex = tex

    def close(self) -> None:
        gl = self.gl
        try:
            for t in self._tex.values():
                gl.glDeleteTextures(list(t[0]))
            if self._fbo:
                gl.glDeleteFramebuffers(len(self._fbo), list(self._fbo.values()))
            if self._vao:
                gl.glDeleteVertexArrays([self._vao])
            if self._vao_empty:
                gl.glDeleteVertexArrays([self._vao_empty])
            if self._vbo:
                gl.glDeleteBuffers(1, [self._vbo])
            if self._displace_tex:
                gl.glDeleteTextures([self._displace_tex])
            self._displace_tex = None
            for p in self._progs.values():
                gl.glDeleteProgram(p)
        except Exception:                                     # pragma: no cover
            pass
        self._tex.clear()
        self._fbo.clear()
        self._progs.clear()
        self._locs.clear()
        self._vao = self._vao_empty = self._vbo = 0

    # -- 低层 ---------------------------------------------------------------
    def _set_draw_buf(self, fb: int, n: int) -> None:
        """按目标附件数设置 DRAW_BUFFER0/1。

        * 单附件：``glDrawBuffer(GL_COLOR_ATTACHMENT0)``；
        * 双附件（掩码 + 计数）：``glDrawBuffers(2, [CA0, CA1])`` —— PyOpenGL 的
          glDrawBuffers 只认 (数组, 个数)，传 list 会被当成 1 个枚举。
        """
        gl = self.gl
        if self._draw_buf.get(fb) == n:
            return
        if n == 0:
            gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
        else:
            arr = (ctypes.c_uint * 2)(0x8CE0, 0x8CE1)   # GL_COLOR_ATTACHMENT0 / 1
            gl.glDrawBuffers(2, arr)
        self._draw_buf[fb] = n

    def _bind_target(self, idx: int, w: int, h: int) -> None:
        gl = self.gl
        fb = self._fbo[idx]
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fb)
        self._set_draw_buf(fb, len(self._tex[idx][0]) - 1)
        gl.glViewport(0, 0, w, h)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glBlendEquation(gl.GL_FUNC_ADD)
        gl.glColorMask(True, True, True, True)
        gl.glClearColor(0.0, 0.0, 0.0, 0.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)

    def _verts(self, quads, canvas_w: int, canvas_h: int) -> np.ndarray:
        """四边形（**整帧**像素坐标，y 向下）→ 顶点数组（每 quad 6 个顶点）。

        顶点就是四边形自己的 4 个角（不是 bbox）：旋转/非轴对齐的块（Petrichor 的
        角楔、Ametrine 的斜条）必须按真形状光栅化，和 PIL ``draw.polygon`` 一致。
        三角形 (0,1,2)/(0,2,3) 覆盖的正好是平行四边形。
        ``canvas_w/H`` = 目标画布尺寸（y 翻成画布向下）。
        """
        kx = canvas_w / float(self.w)
        ky = canvas_h / float(self.h)
        arr = np.zeros((len(quads) * 6, 7), np.float32)
        for i, quad in enumerate(quads):
            base = i * 6
            pts = np.asarray(quad, np.float64)
            if pts.shape[0] < 3:
                continue                       # 退化 → 6 个 (0,0) 顶点，画不出东西
            # quad 坐标是"数学坐标"（y 向上，0 = 屏幕底），GL 帧缓冲的 texel 行 0
            # 也是底部 → 直接缩放（内部统一用 GL 行序，`_read`/上传在交界处翻转）。
            xs = pts[:, 0] * kx
            ys = pts[:, 1] * ky
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            if len(pts) == 3:
                tri = [(xs[k], ys[k]) for k in range(3)]
                corners = tri + tri[2:3]
            else:
                corners = [(xs[0], ys[0]), (xs[1], ys[1]), (xs[2], ys[2]),
                           (xs[0], ys[0]), (xs[2], ys[2]), (xs[3], ys[3])]
            for k, (cx, cy) in enumerate(corners):
                arr[base + k, 0] = cx
                arr[base + k, 1] = cy
                arr[base + k, 2] = x0
                arr[base + k, 3] = y0
                arr[base + k, 4] = x1
                arr[base + k, 5] = y1
                arr[base + k, 6] = 0.0
        return arr

    def _fill(self, target: int, quads, prog: str = "cover") -> None:
        """把一批四边形画到 2× 画布 ``target``（填充规则 = PIL ``draw.polygon``）。

        ★ 不再用三角形光栅化：PIL 的扫描线是"像素中心落在多边形闭区间内就填"，
        而 GL 的 top-left 规则在贴边/斜边上差半个 texel；2× 画布差 1 行，经过
        2:1 降采样 + 8× 放大后就是实机能看见的一条整宽横带（红色细线）/ 鬼影带。
        现在改成 **逐 quad 的全屏 pass**：片元里对像素中心做凸多边形内测试，
        边界按"含边"处理（与 PIL 一致），一次 draw 覆盖整块画布。

        附件语义（与之前相同）：
        * 附件 0 = 覆盖掩码（饱和为 0/1：普通组用 ``GL_MAX``）；
        * 附件 1 = 覆盖计数（``GL_FUNC_ADD``，等价 PIL 的 ``count += im``）。
        """
        gl = self.gl
        self._bind_target(target, self.c2w, self.c2h)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        if not quads:
            return
        if prog != "cover":
            # 预告层 uv0（_FS_UV）：仍然是三角形光栅化（只取插值出的 bbox，
            # 不与掩码比位），沿用旧实现。
            self._fill_tri(target, quads, prog)
            return
        dual = len(self._tex[target][0]) > 1
        gl.glUseProgram(self._progs["cover"])
        gl.glBindVertexArray(self._vao_empty)
        gl.glColorMask(True, True, True, True)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
        if dual:
            # 附件 0（掩码）饱和成 0/1 → MAX；附件 1（计数）累加 → ADD。
            # 必须用 per-draw-buffer 的 glBlendEquationi：glBlendEquationSeparate
            # 只区分 RGB/Alpha，两个附件同属 RGB，会一起变成 MAX（计数永远 ≤1）。
            gl.glBlendEquationi(0, gl.GL_MAX)
            gl.glBlendEquationi(1, gl.GL_FUNC_ADD)
        else:
            gl.glBlendEquation(gl.GL_FUNC_ADD)
        p = self._progs["cover"]
        for quad in quads:
            pts = np.asarray(quad, np.float64)
            if pts.shape[0] < 3:
                continue
            if len(pts) > 4:                     # 只取前 4 个角（本工程一律是四边形）
                pts = pts[:4]
            kx = self.c2w / float(self.w)
            ky = self.c2h / float(self.h)
            # quad 是数学坐标（y 向上）→ 画布像素坐标（y 向下，与 _verts 一致），
            # 再翻成 GL 行序（gl_FragCoord.y 自下而上）供片元里的内测试用。
            vs = np.zeros((4, 2), np.float64)
            vs[:len(pts), 0] = pts[:, 0] * kx
            vs[:len(pts), 1] = self.c2h - pts[:, 1] * ky
            if len(pts) == 3:
                vs[3] = vs[2]
            gl.glUniform2fv(self._loc(p, "u_v"), 4,
                            np.ascontiguousarray(vs[:4], dtype=np.float32))
            gl.glUniform1i(self._loc(p, "u_nv"), int(len(pts)))
            # 数值平局 epsilon：极小（远小于半个 texel），只吸收 float 误差
            gl.glUniform1f(self._loc(p, "u_poly_eps"), 0.0)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glBindVertexArray(0)
        gl.glDisable(gl.GL_BLEND)

    def _read_rg(self, idx: int, w: int, h: int) -> np.ndarray:
        """读回 RG32F RT → (h, w, 2) float32（行序与 numpy 一致，不翻）。"""
        gl = self.gl
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo[idx])
        gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
        out = np.empty((h, w, 2), np.float32)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 4)
        gl.glReadPixels(0, 0, w, h, gl.GL_RG, gl.GL_FLOAT, out)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        return out

    def _read_low(self, tex: int) -> np.ndarray:
        """把一个低分辨率 RT 纹理读回 numpy（numpy 行序）。"""
        gl = self.gl
        fb = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fb)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                                  gl.GL_TEXTURE_2D, int(tex), 0)
        gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
        out = np.empty((self.lh, self.lw), np.float32)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 4)
        gl.glReadPixels(0, 0, self.lw, self.lh, gl.GL_RED, gl.GL_FLOAT, out)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glDeleteFramebuffers(1, [fb])
        return out[::-1]

    def _fill_pil(self, target: int, quads, excl: bool) -> None:
        """用 PIL 在 2× 画布上光栅化四边形，上传到 ``target``。

        与 CPU 参考 ``block_field._poly_mask`` / ``_poly_exclusive_mask`` 逐位一致：
          * 普通组：每个 quad ``fill=255`` 叠画（后画覆盖，PIL 语义）→ 附件 0；
          * 互斥组：每个 quad 单独 ``fill=1`` 再相加，``count == 1`` 才留 → 附件 0；
            原始计数写进附件 1 供 ``_down(exclusive=True)`` 用。
        行序：PIL 是行 0 = 图像顶，2× 画布纹理也是 texel 行 0 = 图像顶 → 不翻。
        """
        from PIL import Image, ImageDraw
        gl = self.gl
        cw, ch = self.c2w, self.c2h
        if not quads:
            self._bind_target(target, cw, ch)
            return
        if excl and len(quads) > 1:
            count = np.zeros((ch, cw), np.int16)
            for quad in quads:
                im = Image.new("L", (cw, ch), 0)
                pts = [(p[0] * self._kx2, p[1] * self._ky2) for p in quad]
                if len(pts) >= 3:
                    ImageDraw.Draw(im).polygon(pts, fill=1)
                count += np.asarray(im, dtype=np.int16)
            mask = (count == 1).astype(np.float32)
            cnt = count.astype(np.float32)
        else:
            # 一组 quad 叠画在同一张图上（PIL 后写覆盖 = 并集），计数恒为 1/0
            im = Image.new("L", (cw, ch), 0)
            draw = ImageDraw.Draw(im)
            for quad in quads:
                pts = [(p[0] * self._kx2, p[1] * self._ky2) for p in quad]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=1)
            mask = (np.asarray(im) > 0).astype(np.float32)
            cnt = mask
        self._upload_2x(target, mask, cnt)

    def _upload_2x(self, target: int, mask: np.ndarray, cnt: np.ndarray) -> None:
        """把 2× 画布的掩码/计数写进 target（附件 0 / 附件 1），并清掉上一帧内容。"""
        gl = self.gl
        tex = self._tex[target][0]
        # 清目标（避免上一帧残留）
        self._bind_target(target, self.c2w, self.c2h)
        for i, arr in enumerate((mask, cnt)):
            if i >= len(tex):
                break
            gl.glBindTexture(gl.GL_TEXTURE_2D, int(tex[i]))
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.c2w, self.c2h,
                               gl.GL_RED, gl.GL_FLOAT,
                               np.ascontiguousarray(arr, np.float32))

    def _fill_tri(self, target: int, quads, prog: str) -> None:
        """三角形光栅化版填充（仅 ``prog == "uv"`` 的块本地 uv0 paste 用）。"""
        gl = self.gl
        self._bind_target(target, self.c2w, self.c2h)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        if not quads:
            return
        p = self._progs[prog]
        gl.glUseProgram(p)
        gl.glUniform2f(self._loc(p, "u_frame"), float(self.c2w), float(self.c2h))
        gl.glColorMask(True, True, True, True)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendEquation(gl.GL_FUNC_ADD)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
        arr = self._verts(quads, self.c2w, self.c2h)
        gl.glBindVertexArray(self._vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
        if len(arr) > self._vbo_cap:
            self._vbo_cap = max(len(arr) * 2, 64)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, self._vbo_cap * _STRIDE, None,
                            gl.GL_DYNAMIC_DRAW)
        gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, arr.nbytes, arr)
        gl.glEnable(gl.GL_STENCIL_TEST)
        gl.glStencilMask(0xFF)
        gl.glClearStencil(0)
        for q_i in range(len(quads)):
            gl.glClear(gl.GL_STENCIL_BUFFER_BIT)
            gl.glStencilFunc(gl.GL_EQUAL, 0, 0xFF)
            gl.glStencilOp(gl.GL_KEEP, gl.GL_KEEP, gl.GL_REPLACE)
            gl.glDrawArrays(gl.GL_TRIANGLES, q_i * 6, 6)
        gl.glDisable(gl.GL_STENCIL_TEST)
        gl.glBindVertexArray(0)
        gl.glDisable(gl.GL_BLEND)

    def _fs(self, name: str, target: int, w: int, h: int, samplers=(),
            ints=(), floats=(), vec2s=()) -> None:
        gl = self.gl
        self._bind_target(target, w, h)
        gl.glDisable(gl.GL_BLEND)
        p = self._progs[name]
        gl.glUseProgram(p)
        for unit, tex in samplers:
            gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
            gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        for uname, v in ints:
            gl.glUniform1i(self._loc(p, uname), int(v))
        for uname, v in floats:
            gl.glUniform1f(self._loc(p, uname), float(v))
        for uname, (x, y) in vec2s:
            gl.glUniform2f(self._loc(p, uname), float(x), float(y))
        gl.glBindVertexArray(self._vao_empty)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glBindVertexArray(0)
        gl.glActiveTexture(gl.GL_TEXTURE0)

    def _down(self, src_idx: int, dst_idx: int, exclusive: bool) -> None:
        """2× 画布 → 1/8 屏掩码（PIL BILINEAR 定点语义）。

        ``exclusive`` 时读附件 1（覆盖计数）；普通组读附件 0（掩码）。
        """
        tex = self._tex[src_idx][0]
        mask = tex[0]
        cnt = tex[1] if len(tex) > 1 else tex[0]
        self._fs("down", dst_idx, self.lw, self.lh,
                 samplers=((0, mask), (1, cnt)),
                 ints=(("u_exclusive", 1 if exclusive else 0),))

    def _read(self, idx: int) -> np.ndarray:
        """读回 1/8 屏 R32F RT（只有 fade 帧用）。"""
        gl = self.gl
        _tex, w, h, _fmt = self._tex[idx]
        out = np.empty((h, w), np.float32)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo[idx])
        gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 4)
        gl.glReadPixels(0, 0, w, h, gl.GL_RED, gl.GL_FLOAT, out)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        # 低分辨率链内部一致：texel 行 0 与 numpy 行 0 同向（实测 raw-same 优于 raw-flip）
        return out

    def _upload_r32f(self, arr: np.ndarray, idx: int) -> int:
        """numpy (1/8 屏) → R32F RT ``idx``，返回纹理 id。"""
        gl = self.gl
        self._rt(idx, self.lw, self.lh, "r32f")
        tex = int(self._tex[idx][0][0])
        data = np.ascontiguousarray(arr, np.float32).reshape(self.lh, self.lw)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.lw, self.lh,
                           gl.GL_RED, gl.GL_FLOAT, data)
        return tex

    # -- 每帧 ---------------------------------------------------------------
    def render(self, groups: dict, t: float, puv_quads=None,
               need_preview_uv: bool = False) -> dict | None:
        """跑整条低分辨率链，返回与 ``block_field.gpu_inputs()`` 同键名的 dict。"""
        gl = self.gl
        saved = self._save_state(gl)
        try:
            return self._render_impl(groups, t, puv_quads, need_preview_uv)
        finally:
            self._restore_state(gl, saved)

    def _save_state(self, gl):
        """保存本类会改动的全局 GL 状态（主渲染器下一帧要用）。"""
        return {
            "fbo": gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING),
            "viewport": gl.glGetIntegerv(gl.GL_VIEWPORT),
            "clear": gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE),
            "scissor": gl.glIsEnabled(gl.GL_SCISSOR_TEST),
            "scissor_box": gl.glGetIntegerv(gl.GL_SCISSOR_BOX),
            "blend": gl.glIsEnabled(gl.GL_BLEND),
            "blend_eq": gl.glGetIntegerv(gl.GL_BLEND_EQUATION_RGB),
            "blend_src": gl.glGetIntegerv(gl.GL_BLEND_SRC_RGB),
            "blend_dst": gl.glGetIntegerv(gl.GL_BLEND_DST_RGB),
            "depth": gl.glIsEnabled(gl.GL_DEPTH_TEST),
            "cull": gl.glIsEnabled(gl.GL_CULL_FACE),
            "stencil": gl.glIsEnabled(gl.GL_STENCIL_TEST),
            "active_tex": gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE),
            "program": gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM),
            "vao": gl.glGetIntegerv(gl.GL_VERTEX_ARRAY_BINDING),
            "color_mask": gl.glGetIntegerv(gl.GL_COLOR_WRITEMASK),
        }

    def _restore_state(self, gl, s) -> None:
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, s["fbo"])
        vp = s["viewport"]
        gl.glViewport(int(vp[0]), int(vp[1]), int(vp[2]), int(vp[3]))
        c = s["clear"]
        gl.glClearColor(float(c[0]), float(c[1]), float(c[2]), float(c[3]))
        gl.glBlendEquation(s["blend_eq"])
        gl.glBlendFunc(s["blend_src"], s["blend_dst"])
        if s["blend"]:
            gl.glEnable(gl.GL_BLEND)
        else:
            gl.glDisable(gl.GL_BLEND)
        if s["depth"]:
            gl.glEnable(gl.GL_DEPTH_TEST)
        else:
            gl.glDisable(gl.GL_DEPTH_TEST)
        if s["cull"]:
            gl.glEnable(gl.GL_CULL_FACE)
        else:
            gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_STENCIL_TEST)
        if s["scissor"]:
            sb = s["scissor_box"]
            gl.glEnable(gl.GL_SCISSOR_TEST)
            gl.glScissor(int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3]))
        else:
            gl.glDisable(gl.GL_SCISSOR_TEST)
        cm = s["color_mask"]
        gl.glColorMask(bool(cm[0]), bool(cm[1]), bool(cm[2]), bool(cm[3]))
        gl.glActiveTexture(s["active_tex"])
        gl.glUseProgram(s["program"])
        gl.glBindVertexArray(s["vao"])

    def _render_impl(self, groups, t, puv_quads=None, need_preview_uv=False):
        """实际的低分辨率链（状态保存/恢复见 ``render``）。"""
        from . import field as BF
        lw, lh = self.lw, self.lh
        q = {k: list(groups.get(k) or ()) for k in SLOT_KEYS}
        if (not q["ready_normal"] and not q["ready_subtract"]
                and groups.get("ready")):
            q["ready_normal"] = list(groups.get("ready") or ())
        fade = []
        for gname in ("fade_normal", "fade_subtract"):
            is_normal = (gname == "fade_normal")
            for item in groups.get(gname) or ():
                if (isinstance(item, tuple) and len(item) == 2
                        and isinstance(item[1], (int, float))):
                    fade.append((list(item[0]), float(item[1]), is_normal))
                else:
                    fade.append((list(item), 1.0, is_normal))
        if not any(q.values()) and not fade:
            return None

        # ---- 1) 掩码：2× 画布（掩码 + 计数）→ 1/8 屏 ----------------------
        # ★ 多边形填充用 **PIL** 在 CPU 上做（不是 GPU 三角形/点内测试）：
        #   PIL 的 scanline 规则在贴边/斜边上与任何 GL 填充规则都差半个 texel，
        #   2× 画布差 1 行 → 降采样 + 8× 放大后就是一条整宽横带（实机可见的
        #   红色细线 / 鬼影带）。PIL 实测只要 ~2.4 ms/帧（8 张掩码），而把它
        #   搬到 GPU 省下的只有这点时间；后面整条 compose/edge 链仍在 GPU 上。
        # ★ 直接用 CPU 参考的 `BF._rasterize` 产出 8 张 1/8 屏掩码（PIL 逐位语义），
        #   再上传成 GPU 纹理。原因：PIL 的 scanline 填充规则与任何 GL 填充规则都
        #   差半个 texel；而它的 2:1 BILINEAR 降采样也是 8 位定点、带中间截断的
        #   实现（实测权重和 254/256、4 像素下限 47/255），在 GLSL 里复刻不可能
        #   逐位一致 —— 差 1/255 的 texel 经 8× 放大就是画面上看到的横带。
        #   代价只有 ~4 ms/帧（8 张 240×135），后面 compose/edge 链仍在 GPU 上。
        rts = BF._rasterize(groups, (lw, lh), self.w, self.h)
        for s, key in enumerate(SLOT_KEYS):
            arr = getattr(rts, LOW_FIELD[key])
            self._upload_r32f(arr, _RT_LOW + s)
        rts_fade_n = getattr(rts, "fade_weight", None)
        low = {k: self._tex[_RT_LOW + s][0][0] for s, k in enumerate(SLOT_KEYS)}

        # ---- 2) fade：同样用 CPU 的 PIL 结果 ---------------------------------
        # `_rasterize` 已经把 fade 合并进 normal/subtract/dis_*；这里只需要
        # 加权后的 `fade_weight` 给 ActiveBlock 当 alpha 系数。
        fade_w = rts_fade_n
        fade_n = fade_s = None

        # ---- 3) fade 并入 normal/subtract/disabled_* ----------------------
        # `_max_tex`：把 b（numpy）并进 a（纹理）取逐纹素最大值，返回新纹理。
        # 每次调用用**独立的两张 RT**（上传槽 + 输出槽），永不复用 —— 复用会让
        # "上一步的输出"变成"下一步的输入"（读写的同一张纹理 → 结果被清 0），
        # 这是这条链里踩过的坑，别为了省两张 1/8 屏纹理再优化回去。
        _max_n = [0]

        def _max_tex(a_tex: int, b_arr) -> int:
            k = _max_n[0]
            _max_n[0] += 1
            up_idx = _RT_MAX + 2 * k
            dst_idx = _RT_MAX + 2 * k + 1
            b_tex = self._upload_r32f(b_arr, up_idx)
            self._fs("max", dst_idx, lw, lh, samplers=((0, a_tex), (1, b_tex)))
            return self._tex[dst_idx][0][0]

        normal_t = low["normal"]
        subtract_t = low["subtract"]
        disn_t = low["disabled_normal"]
        diss_t = low["disabled_subtract"]
        if fade_n is not None:
            normal_t = _max_tex(normal_t, fade_n)
            disn_t = _max_tex(disn_t, fade_n)
        if fade_s is not None:
            subtract_t = _max_tex(subtract_t, fade_s)
            diss_t = _max_tex(diss_t, fade_s)
        # CPU `gpu_inputs` 的 disn/diss 是
        #   max(dis_normal, appear_normal, ready_normal) / ..._subtract，
        # 这里补上 appear_* 与 ready_*（compose1 的输入）。
        # ★ 全在 GPU 上做（max3），**不要** readback 成 numpy 再 _max_tex ——
        #   一次 glReadPixels 在这个尺寸上约 6 ms，四次就吃掉大半帧预算。
        def _max3(a_tex, b_tex, c_tex, slot: int) -> int:
            self._fs("max3", slot, lw, lh,
                     samplers=((0, a_tex), (1, b_tex), (2, c_tex)))
            return self._tex[slot][0][0]

        disn_t = _max3(disn_t, low["appear_normal"], low["ready_normal"], _RT_MAX + 8)
        diss_t = _max3(diss_t, low["appear_subtract"], low["ready_subtract"],
                       _RT_MAX + 9)

        # ---- 4) BlockCompose pass0 / pass1 --------------------------------
        p = self.params
        dirx, diry = _normalize2(p.get("ComposeDisplaceDirection", (0.5, 0.5)))
        st = p.get("ComposeDisplaceMapScale", (2.13, 1.02))
        displace = self.materials.displace
        self._fs("compose0", _RT_COMPOSE0, lw, lh,
                 samplers=((0, normal_t), (1, subtract_t),
                           (2, self._displace_tex or normal_t)),
                 ints=(("u_has_displace", 1 if displace is not None else 0),),
                 floats=(("u_speed", float(p.get("ComposeDisplaceSpeed", 2.59))),
                         ("u_strength", float(p.get("ComposeDisplaceStrength", 0.10))),
                         ("u_time", float(t))),
                 vec2s=(("u_displace_st", (_f32(st[0]), _f32(st[1]))),
                        ("u_dir", (_f32(dirx), _f32(diry)))))
        # ★ 白扫光覆盖率：CPU 是 `max(rts.ready_normal, rts.ready_subtract)`
        #   （`gpu_inputs` 的 `ready_only_low`），**不是** compose1 的 `abs(s*s-n)`。
        #   把 compose1 当 ready 用会让扫光可见范围与红色平涂差 1–2 px
        #   （实测告 3：「ready 噪域和红色区之前仍存在 1–2 像素的误差」）。
        #   证据：block_field.py `ready_only_low = np.maximum(rts.ready_normal,
        #   rts.ready_subtract)`，紧跟注释「白扫光只在 ready 阶段 … 用与平涂层同一张
        #   覆盖率掩码 ⇒ 扫光与平涂四条边完全对齐」。
        self._fs("max", _RT_READY, lw, lh,
                 samplers=((0, low["ready_normal"]), (1, low["ready_subtract"])))
        ready_sweep_t = int(self._tex[_RT_READY][0][0])
        compose_t = self._tex[_RT_COMPOSE0][0][0]
        # parmask = (compose_act > 1e-4)。PHI_APPEAR_COMPOSE 默认 0 时
        # compose_act 就是 compose 本身。缺这个字段下游会退化成全 1，
        # 让 appear（预告）区也被位移 —— Ametrine IN t=57 的残差来源。
        self._fs("thresh", _RT_PARMASK, lw, lh,
                 samplers=((0, compose_t),),
                 floats=(("u_thr", 1e-4),))
        parmask_t = int(self._tex[_RT_PARMASK][0][0])
        # compose1 仍然跑：CPU 用它算 has_active（`dis_x_low`），且保留便于对拍。
        self._fs("compose1", _RT_COMPOSE1, lw, lh,
                 samplers=((0, disn_t), (1, diss_t)))

        # ---- 5) edge_mask：2× 最近邻放大 → edge_size 次 9 tap → - compose --
        # CPU 的 edge_mask：先 nearest 放大 2×（`_upscale(compose, 2)`），
        # 再 9 tap max；2× 图 → 下一轮时它的大小不变（不会被"魔法地"按 tap 重采样），
        # 最后 `clamp(d - compose_2x, 0, 1)` 用的也是 2× compose。
        # 这里 dilate 的 shader 自己按 target/compose 尺寸关系做最近邻放大，
        # 所以只要把 cur 一路按"2× 图"传下去即可（首轮 cur 是 1× compose 纹理，
        # shader 里用 u_have2x == 0 标记）。
        cur, dst_idx = compose_t, _RT_EDGE      # cur = 纹理句柄，dst_idx = RT 索引
        first = True
        for k in range(self.edge_size):
            self._fs("dilate", dst_idx, self.ew, self.eh, samplers=((0, cur),),
                     ints=(("u_have2x", 0 if first else 1),))
            cur = self._tex[dst_idx][0][0]
            dst_idx = _RT_EDGE_P if dst_idx == _RT_EDGE else _RT_EDGE
            first = False
        # ★ `edge` 读**最后一次 dilate 写的那个 RT**（cur），写进**另一个** RT。
        #   注意 dst_idx 在循环里已经翻到了"下一个"，所以 edge 的目标就用 dst_idx：
        #   它既不等于 cur 所在的 RT，初值也正确。之前写成 `edge_idx = dst`（同一个
        #   循环残留变量）会让 edge 读对面那张空 RT → effect 只剩 compose 本身，
        #   画面底边出现整条红线（实测 effect 底行 0.206 vs CPU 0.000）。
        self._fs("edge", dst_idx, self.ew, self.eh,
                 samplers=((0, cur), (1, compose_t)))
        effect_t = self._tex[dst_idx][0][0]

        # ---- 6) 预告层：preview 掩码 + 块本地 uv0 -------------------------
        # 与 CPU ``gpu_inputs`` 逐行一致：preview = max(ready_n, ready_s,
        # appear_n, appear_s)；全空时是 None（`_fs("max")` 是原地 max，
        # 所以累加器必须换着用，不能反复写同一个 RT 又把结果当输入）。
        preview_t = None
        puv_u = puv_v = None
        if any(q[k] for k in ("ready_normal", "ready_subtract", "appear_normal",
                              "appear_subtract")):
            acc = low["ready_normal"]
            acc_idx = _RT_TMP + 3
            for n, other in enumerate((low["ready_subtract"], low["appear_normal"],
                                       low["appear_subtract"])):
                dst_idx = _RT_TMP + 3 + (n % 2)
                self._fs("max", dst_idx, lw, lh, samplers=((0, acc), (1, other)))
                acc = self._tex[dst_idx][0][0]
                acc_idx = dst_idx
            preview_t = acc
            self._preview_idx = acc_idx
        # 预告层块本地 uv0：GPU 上算成一张 1/8 屏 RG32F，但下游 `block_field_gl`
        # 的 `u_puvu`/`u_puvv` 是**两张独立 R32F**（CPU 侧就是两个 numpy 数组）。
        # 这里读回来拆成两张图。代价是一次 240×135 的 RG 读回。
        # ★ 已知限制：读回的行序/转置与 CPU 的 `_local_uv_fields` 尚未对齐
        #   （实测开启后 LAB 97.5 帧从 0.4481 劣化到 1.1710），所以默认**不启用**；
        #   有预告块时由 `gl_backend._gpu_blocks_inputs` 回退到 CPU 的 preview_uv。
        if puv_quads and need_preview_uv:
            gl = self.gl
            # CPU 的 `_local_uv_fields` 用 -1.0 初始化画布（未覆盖处最后 clamp 成 0），
            # 而 `_fill(prog="uv")` 是加法混合、不清屏 → 必须先把画布清成 -1。
            self._bind_target(_C2_UV, self.c2w, self.c2h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
            self._fill(_C2_UV, puv_quads, prog="uv")
            self._fs("down_uv", _RT_UVLOW, lw, lh,
                     samplers=((0, self._tex[_C2_UV][0][0]),))
            puv_rg = self._read_rg(_RT_UVLOW, lw, lh)
            # CPU 的 `_local_uv_fields` 返回 (lw, lh) 的数组（PIL "F" 图的宽高顺序），
            # 而 RT 读回是 (lh, lw) → 转置对齐，否则 `_upload_f32` 的 reshape 会错位。
            puv_u = np.ascontiguousarray(puv_rg[..., 0].T)
            puv_v = np.ascontiguousarray(puv_rg[..., 1].T)

        return {
            "lw": lw, "lh": lh, "ew": self.ew, "eh": self.eh,
            "compose": compose_t,
            "effect": effect_t,
            "ready": ready_sweep_t,
            "disn": disn_t,
            "diss": diss_t,
            "preview": preview_t,
            "parmask": parmask_t,
            "preview_uv": (None if puv_u is None else (puv_u, puv_v)),
            "fade": fade_w,
            #: 有块时 CPU 的 ``has_active`` 恒为 True（compose/effect/shine 三者析取的
            #: 条件在 GPU 侧由 ActiveBlock 逐像素的 cover 判据处理，不需要 CPU 预算）
            "has_active": True,
            "_textures": True,
            #: GPU 的 RT 与 numpy 数组同序（`_rasterize` 上传走 glTexImage2D，RT 直读
            #: 也是 raw-same 优于 raw-flip），而 CPU 上传的 `_upload_f32` 同样是
            #: numpy 行 0 → texel 行 0 ⇒ **两者的 `lf_rc` 行号约定一致，不要翻**。
            #: （置 True 会让噪域整体上下颠倒、画面底边出一条红线。）
            "flip_v": False,
            "params": p, "materials": self.materials, "t": float(t),
            "displace": displace, "spark": self.materials.spark,
            "exact": None,
            "edge_size": self.edge_size,
        }