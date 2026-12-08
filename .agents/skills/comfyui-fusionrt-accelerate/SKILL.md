---
name: comfyui-fusionrt-accelerate
description: 将现有 ComfyUI 工作流（JSON / API / 节点图）准确接入 ComfyUI-FusionRT 加速节点，覆盖扩散主模型、文本编码器、LoRA Bypass、非因果注意力与 Sol VAE，避免漏接或误用原生节点导致回退慢路径。
---

# ComfyUI-FusionRT 工作流加速指南

当需要为 ComfyUI 工作流接入 `ComfyUI-FusionRT` 加速时，严格按以下 4 步核对并替换/串联节点（所有节点均位于 `FusionRT` 分类下，具体定义见 `fusionrt_comfy/nodes.py`）。

## 1. 扩散主模型（二选一，禁止重复套用）

| 原工作流加载方式 | 加速改法 | 关键参数设置 |
|---|---|---|
| **方案 A：加载 GGUF 扩散模型**（替换原生 / `Unet Loader (GGUF)`） | 直接替换为 **`FusionRTGGUFLoader`**（显示名：`FusionRT GGUF Loader`） | `repack_for_mmq: true`（默认），`repack_q6_a: false`（`Q6_K` 省空间留 `false`），`dequant_dtype: "default"`，`attention_mode` 见第 4 节 |
| **方案 B：加载原生 `NVFP4`（`BF16/FP16` 计算）模型，或保留第三方 `ComfyUI-GGUF` 加载器** | 在模型输出端串联 **`FusionRTApplyOps`**（显示名：`Apply FusionRT Ops`） | 原生 `NVFP4` 模型在 RTX 50 系（`sm_120+`）上设 `nvfp4: true`；`ComfyUI-GGUF` 保持 `nvfp4: false`；`strict: false`（调试验证时可临时开 `true` 排查回退） |

**严禁踩坑**：不要在 `FusionRT GGUF Loader` 后面再串 `Apply FusionRT Ops`（重复包装无效，且 `FusionRT GGUF Loader` 本身已直接管理打包权重、AIMDO/LowVRAM 卸载与注意力配置）。

## 2. 文本编码器（CLIP / Text Encoder）

- 仅当加载 **`.gguf` 文本编码器** 且属于以下 3 个受支持家族之一时，才替换为 **`FusionRTGGUFCLIPLoader`**（显示名：`FusionRT GGUF CLIP Loader`）：
  - `family` 可选值：**`"qwen_image"` | `"minimax"` | `"moss_image"`**
  - 按需填写 `projector_name`（视觉投影 GGUF）与 `connector_name`（连接器 GGUF），`repack_for_mmq: true`。
- **其他模型家族**（如 FLUX / SD3.5 / Wan 的 CLIP/T5 或非 GGUF safetensors 文本编码器）：**保留工作流原有 CLIP 加载器**，不要强行替换。

## 3. LoRA 加速（极其关键，极易漏改）

- 工作流中凡是挂在主模型（和受支持 CLIP）上的原生 **`Load LoRA`** / `LoraLoader` / `LoraLoaderModelOnly`，**必须全部替换为 `FusionRTLoRABypass`**（显示名：`FusionRT LoRA Bypass`）。
- 若继续使用原生 `Load LoRA` 修改已紧致打包的 GGUF 权重，会触发 host weight patches，迫使对应线性层回退到稠密计算或解包路径。
- **`Apply FusionRT Ops` 与 LoRA 顺序**：先挂 `FusionRT LoRA Bypass` 还是先挂原生补丁时，尽量统一走 `FusionRT LoRA Bypass`，保持底座权重零解包。

## 4. 注意力模式与 Sol VAE 选择

- **`attention_mode`（`FusionRT GGUF Loader` 与 `Apply FusionRT Ops` 均提供）**：
  - `"auto"`：默认，支持时启用原精度 FusionRT 非因果注意力，兼容已有后端；
  - `"fusionrt"`：优先使用原精度 FusionRT 非因果注意力（画质零妥协首选）；
  - `"fusionrt_lowprec"`：启用 **INT8 Q/K** 低精度注意力（实测 `MiniMax-H3` 视频采样 1.21× 提速常用档，建议先抽测画质）；
  - `"fusionrt_fp8_pv"`：实验性 **SM 120 FP8 P/V**（启用前必须验证输出质量与显存余量）；
  - `"default"`：完全交回 ComfyUI 原生/其他注意力后端。
- **Sol VAE**：仅当工作流明确使用 **Sol-H3 VAE** 时，在 VAE 输出端串联 **`FusionRTApplySolVAE`**（显示名：`Apply FusionRT Sol VAE`）；普通 FLUX / Qwen-Image / Wan 官方 VAE 保持原样即可。

## 5. 接完后的快速核查清单

1. 检查主模型是否只走了“方案 A（`FusionRT GGUF Loader`）”或“方案 B（原加载器 + `Apply FusionRT Ops`）”，无重复叠加；
2. 检查所有 `Load LoRA` 是否已换成 `FusionRT LoRA Bypass`；
3. 检查 `attention_mode` 是否已按需求设为 `fusionrt` / `fusionrt_lowprec`；
4. 注意限制：已打包的 FusionRT 模型**不支持**接 `Model Save` 导出权重；如要开启磁盘重排缓存，启动 ComfyUI 前设置环境变量 `FUSIONRT_REPACK_CACHE_DIR`（默认配额 `FUSIONRT_REPACK_CACHE_MIB=8192`）。
