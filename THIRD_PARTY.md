# 第三方素材说明（THIRD-PARTY NOTICE）

本仓库的**代码与文档**采用 [MIT](LICENSE)。

## 游戏素材

以下内容是从 **Phigros（4.1.0.1，Android arm64）** 的安装包中读出的，用于
**互操作与逆向研究**（让第三方渲染器能复现官方观感）：

| 文件 | 内容 |
|---|---|
| `assets/block/*.npy` | 4 张贴图的原始像素（0..1 float32） |
| `assets/block/materials.json` | 材质 `m_SavedProperties` 的数值（uniform 真值） |

这些素材的版权归 **Pigeon Games / Phigros 开发组**所有，**不在 MIT 许可范围内**，
本仓库也不代表官方立场。

## 不想包含这些素材怎么办

删掉 `assets/block/` 即可：加载器会退回固定种子的程序化噪声，代码仍然完整可跑
（观感与游戏内不同）。也可以把 `assets/block/` 换成你自己从游戏里导出的同名 PNG，
用环境变量 `NOISEFIELD_ASSETS` 或 `noisefield.set_asset_dir()` 指过去。

## 示例数据

`examples/sample_blocks.json` 为人工合成，不含任何官方谱面内容。