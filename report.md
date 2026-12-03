# MI308X 上 Anima 的第二阶段实验

## 实验结论

固定 1536×1024、batch 4、30 步、seed 768902144333071、四个 LoRA 与 FlashAttention。原始 BF16 为 **3.1829 s/it**。两套已验证配置都超过历史 L20 的 2.66 s/it。

|适用条件|配置与入口|采样中位|HTTP 复核四图平均 SSIM|
|---|---|---:|---:|
|尽量保持原 BF16 画面|原始 API JSON，使用 [BF16 调优启动脚本](scripts/comfy-tuned.sh)|2.2413 s/it|0.9038|
|追求最低延迟|原启动参数，使用 [AITER ASM 工作流](patches/ComfyUI_00061_AITER-ASM_api.json)|1.9102 s/it|0.7661|

BF16 调优与融合 ASM 分别缩短约 29.6%、40.0% 的单步时间。后者相对历史 L20 的单步时间缩短 28.2%。现有服务下次正常启动时会载入已安装的新节点。命令 `bash scripts/comfy-tuned.sh` 使用本机已验证的解，并传递原来的三个 ComfyUI 启动参数。调优 CSV 绑定 gfx942 和本机库版本。

### 各配置实测

|配置|Batch|热测次数|s/it 中位|最快–最慢|it/s|热图执行 s|图/小时¹|冷图执行 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|AITER-ASM|4|3|1.9102|1.9095–1.9109|0.5235|58.33|246.9|79.87|
|FNUZ|4|3|1.9716|1.9712–1.9720|0.5072|60.12|239.5|80.39|
|FNUZ-unshared|4|3|2.0046|2.0043–2.0051|0.4989|61.13|235.6|81.35|
|ASM-FFN|4|3|2.0658|2.0649–2.0661|0.4841|63.00|228.6|83.02|
|AITER-INT8|4|3|2.1973|2.1969–2.1979|0.4551|66.93|215.2|86.52|
|Tuned-0|4|3|2.2413|2.2412–2.2419|0.4462|68.19|211.2|117.59|
|BF16-layout|4|3|2.2600|2.2583–2.2604|0.4425|68.77|209.4|87.49|
|LayoutNode|4|3|2.2639|2.2603–2.2663|0.4417|68.89|209.0|88.41|
|H3|4|3|2.9908|2.9901–2.9951|0.3344|90.70|158.8|114.26|
|H2|4|3|3.0170|3.0170–3.0172|0.3315|91.50|157.4|114.24|
|H1|4|3|3.0221|3.0212–3.0236|0.3309|91.66|157.1|115.01|
|H4|4|3|3.1829|3.1824–3.1829|0.3142|96.43|149.3|114.71|
|H5|4|3|3.2910|3.2906–3.2924|0.3039|99.73|144.4|117.11|
|LayoutNode-B1|1|3|0.6767|0.6765–0.6770|1.4777|20.57|175.0|38.71|
|LayoutNode-B2|2|3|1.3349|1.3341–1.3350|0.7491|40.55|177.6|58.71|

¹ 用固定 batch 除以热图执行墙钟的中位数换算。编码缓存命中，包含采样和 VAE 解码。小时数为折算吞吐。

### 图像保真度

|配置|张数|RGB MAE 均值|PSNR 均值 dB|SSIM 均值|SSIM 范围|
|---|---:|---:|---:|---:|---:|
|AITER-ASM|4|9.70|22.42|0.7661|0.7458–0.7801|
|AITER-INT8|4|33.22|15.59|0.5658|0.5061–0.6722|
|ASM-FFN|4|9.07|23.03|0.7783|0.7190–0.8427|
|BF16-layout|4|4.41|27.14|0.8957|0.8445–0.9267|
|FNUZ|4|19.29|18.87|0.6556|0.5835–0.7314|
|FNUZ-unshared|4|19.29|18.87|0.6556|0.5835–0.7314|
|H1|4|37.52|14.71|0.5322|0.4637–0.5885|
|H2|4|26.65|16.68|0.5997|0.5540–0.6509|
|H3|4|28.40|16.21|0.5868|0.5545–0.6104|
|H5|4|38.47|14.51|0.5302|0.4632–0.5872|
|LayoutNode|4|4.41|27.14|0.8957|0.8445–0.9267|
|Tuned-0|4|3.00|29.91|0.9354|0.9175–0.9523|

对照为同 seed 原工作流的 H4。指标按每张图单独计算后汇总。Batch 专项变更了潜变量批形状，相关指标应仅作为附录；这组配置只作吞吐对照。SSIM 表示与参考图的相似程度。全尺寸图片在 images/，汇总提供 [速度与保真度图](benchmarks/speed-quality.png)、[四图逐配置对照](images/comparison.jpg)、[逐图指标](benchmarks/workflow-quality.md)、[逐次计时记录](benchmarks/measurements.csv)。

## 探查过程与归因

<!-- measurements-end -->

在 gfx942 上，原始 BF16 GEMM 的慢路径对权重布局高度敏感。保持矩阵的逻辑形状、元素和数据类型不变，将转置后的右操作数连续存放后，两个最慢的常用投影分别达到 198.9 和 176.8 TFLOPS。模型中的 FFN 升维保留原布局。

|形状 M×N×K|默认 ms|右操作数连续 ms|沿 M 每 4096 行分块 ms|
|---|---:|---:|---:|
|49152×8192×2048|9.015|9.349|9.474|
|49152×2048×8192|21.593|8.291|11.116|
|49152×2048×2048|5.639|2.332|2.812|

每项预热一次，表中为五次 GPU 事件的中位数。输入和权重使用固定种子的 BF16 随机数，与 FP32 计算后转回 BF16 的左上 8×8 子块比较。权重预排布在计时区间外。单独对输入、权重、两者或再加输出的行步幅增加 8 个 BF16 元素均未再现布局转换的收益。BF16 降维在五种环境变量设置下默认布局为 21.59–21.61 ms，右操作数连续为 8.29–8.30 ms。仅凭耗时不能确认实际后端。服务进程中映射的库为 librocblas.so.5.2.70201 和 libhipblaslt.so.1.2.70201。

## 生图口径

scripts/workflow.py 通过 ComfyUI 节点 API 实际运行原始 JSON 至 VAE 解码。运行参数为 --gpu-only --use-flash-attention --disable-xformers。每配置独立进程。轮次 0 包括首次采样，后三轮缓存文本编码、模型、LoRA、空潜变量并强制重新执行采样和解码。MEASURE 记录同步计时的单步均值及该轮从图执行到解码完成的墙钟秒数。写 PNG 在计时区间外。此口径不含 HTTP、排队和落盘。images 中每种配置留存第二轮四张图。BF16-layout 是进程内原型，用于固定权重的单工作流实验。LayoutNode 是为正常工作流提供的独立节点，挂在最后一个 LoRA 与采样器之间，仅在采样期间调换权重布局。

混合策略使用已有 mixed.py。BF16 分支来自原始 BF16 模型。H1/H5 使用严格 W8A8 文本编码器，使 H1 与 H5 使用同一文本编码器。H2/H3/H4 使用原编码器。logs/*-layers.json 存储各实际加载线性层的名称、类型。调整文本编码器会影响图像对比。

## 复现

在本目录运行下列命令。GEMM 另以 ROCBLAS_USE_HIPBLASLT=0、=1、TORCH_BLAS_PREFER_CUBLASLT=1 和 TENSILE_SOLUTION_SELECTION_METHOD=2 各运行一次。

```bash
python scripts/gemm.py
bash scripts/run-workflows.sh BF16-layout H4 H2 H1 H3 H5 LayoutNode
bash scripts/followup.sh
python scripts/summarize.py
```

可导入的 API 工作流在 patches/ComfyUI_00061_bf16_layout_api.json，对应文件 patches/anima_bf16_layout.py 已复制到 ComfyUI/custom_nodes。运行中的服务在下次正常启动时加载此节点。

## 已复核的 BF16 布局原型

三次预热后采样为 2.2604、2.2600、2.2583 s/it，中位 2.2600 s/it（0.4425 it/s）。每批固定四张，缓存文本编码后，从开始执行到解码完成的中位耗时 68.77 s。首轮 87.49 s（含模型加载和编码，未含 Python 进程启动）。原版 H4 同环境首轮测得 3.1852 s/it。在此工作流和采样口径下，布局原型已经超过历史 L20 的 2.66 s/it。按历史 3.18 s/it 计算，每步耗时下降约 29%。

与 H4 同 seed 的四张图逐张比较，SSIM 为 0.9092、0.8445、0.9023、0.9267，RGB MAE 为 3.82、6.38、4.20、3.24（0–255）。对照拼图中四张的人物姿势、服饰主色、构图与海滩背景保持一致。第二张的翅膀边缘、羽毛及头发细节差异最明显。四张图都完成解码且数值有限。该工作流保留 BF16 权重和计算类型，实际生成图像存在像素差异。此检验覆盖一个 seed 的四张图。

[逐轮测量与图像指标](benchmarks/workflow-quality.md) · [批内逐图对照](images/comparison.jpg)

## 已确认的内核切换与低精度兼容性

rocprofv3 的带标记轨迹确认两个原始慢投影都派发 MT256x224x64_MI16x16x1。权重布局调整后，降维切换到 MT256x128x32_MI32x32x1，2048 方投影切换到 MT128x256x32_MI32x32x1。此处同时改变了访存布局与内核，两个因素的贡献无法独立归因。完整内核名与单次派发耗时见 profiles/layout-kernels.tsv。

|完整投影链（GPU 事件 ms）|FFN 升维|FFN 降维|2048 投影|
|---|---:|---:|---:|
|原严格 W8A8|18.56|15.54|5.50|
|AITER 动态逐行量化 + CK 缩放输出 BF16|8.25|7.84|2.25|
|E4M3FNUZ，AITER 动态逐张量量化 + _scaled_mm 输出 BF16|5.58|5.34|1.90|

每种形状 M=49152，权重提前量化。每项先预热一次，再采集五次事件耗时取中位数。对随机激活输出的前 128 行，相对 FP32 参考的 L2 误差，严格 W8A8 为 1.18–1.30%，AITER CK 为 1.84–2.04%，E4M3FNUZ 为约 3.75%。AITER 与严格版本输入 scale 相同，量化后逐元素相同率约 50.3–50.4%。ASM 按接口示例预排布的输出误差超过 140%，排除这组成绩。E5M2FNUZ 也成功，普通 E5M2 在三个形状均报告 HIPBLAS_STATUS_NOT_SUPPORTED。普通 E4M3FN 使用前期失败记录。完整链包含激活量化，不含离线权重转换。低精度测量原始输出和报错见 benchmarks/low-precision.log。

H2 只将 28 个 FFN 降维层切为 INT8，其余 487 个 Anima 线性层保留 BF16。端到端约 3.02 s/it，与任务书的量级预估相符。H1 的分配相反于全 INT8 中的 28 个 FFN 升维，即 487 个 INT8 和 28 个原始 BF16。混合策略对照的图像差异大于 BF16 布局优化，单项算子误差无法直接推断最终视觉差异。

进一步对同一 ASM 内核测试权重预排布，发现本版本 gfx942 的实际数值结果与接口注释存在差异。整数输入下，对照 _int_mm 后逐行逐列缩放再转 BF16，使用 (16,16) 时三个形状的相对误差约 0.4%，使用注释中的 (32,16) 时约 140%。测试保留相同的权重元素与缩放系数，详见 benchmarks/asm-layouts.log。

修正 ASM 预排布后，另用 Triton 将 BF16 转型、行最大值、缩放、最近偶数舍入与裁剪融合到一次派发。三种形状对严格参考的激活 INT8 逐元素相同率均超过 99.995%，scale 最大绝对差 3.73e-9。以完整输出张量计算，融合投影相对严格 W8A8 输出的 L2 差约 0.405%，全零输入行得到全零输出。包含激活量化及缩放输出的中位耗时依次为 5.069、5.238、1.544 ms。详见 benchmarks/verified-asm.log。

## 原布局下的 hipBLASLt 算法选择

用本机 hipBLASLt C++ API 对每个形状、两种布局以及 0/32/128 MiB 三档真实 workspace 上限各取前 16 个启发式候选。每个候选先预热，再用 HIP 事件测三次，并对 32 行输出与 FP32 参考作比较。480 行原始结果见 benchmarks/native.csv。原布局下，降维从 21.59 ms 降到约 7.97 ms，2048 投影从 5.64 ms 降到约 2.27 ms。三档 workspace 的最优值几乎相同。将选中算法写成带本机库版本校验的 TunableOp 结果文件，关闭搜索后，PyTorch 确认重放为 8.05、2.29 ms。这证明原始布局也可进入高速内核。转置权重是规避原默认选核的一个途径。单靠“BF16 峰值低”或“必须增加 workspace”无法解释本次落差。

原布局三个代表形状的 solution index 依次为 197268、197500、197268。库和架构校验保存在 benchmarks/solutions-native.csv。初次尝试让 TunableOp 全量搜索时，首个大矩阵运行约五个 GPU 活跃分钟仍未返回首个解，终止该搜索后采用上述有界候选搜索；首次搜索耗时排除在采样计时之外。scripts/native.sh 可重建 C++ 库、重新搜索并复核重放。scripts/comfy-tuned.sh 加载当前库版本匹配的结果后，以用户提供的三个启动参数运行 ComfyUI。

正式布局节点已经完成四轮。后三轮中位 2.2639 s/it，范围 2.2603–2.2663；产出的四张 PNG 与同 seed 的布局原型逐文件完全一致。推荐优先复现 patches/ComfyUI_00061_bf16_layout_api.json，用相同启动参数加载已有节点。全速低精度节点先在采样开始、四个 LoRA 应用完成后量化权重，替换 224 个扩散模型大投影的热路径，保留原文本编码器及其余模块；采样结束恢复模块。共享开启时，28 个自注意力模块在一次 forward 内对相同对象的 Q/K/V 输入共用量化结果，并在该次 attention 返回时清除，跨注意力不复用。独立实验的 QKV 共享开关用于测量其贡献。

ASM 方案在第一批预热后的实测为 1.9102 s/it，解码完成 58.34 s。相较原 BF16，四张图的 SSIM 为 0.7729、0.7655、0.7801、0.7458。四张的人物位置、海滩、服饰主色均保持，翅膀、浪花和装饰细节发生变化；H1/H2 的背景及姿势漂移更大。这些数字描述固定 seed 的保真度，并非审美评分。

FNUZ 节点实测读取已经应用 LoRA 的原始 BF16 权重，按本机 torch.finfo(torch.float8_e4m3fnuz).max 计算权重量程，激活由 AITER 动态逐张量量化，_scaled_mm 直接输出 BF16。大投影执行失败将抛出错误。采样期间另用 rocm-smi 间隔约 0.65 s 记录 12 次整卡时钟与功耗，见 benchmarks/clocks-FNUZ.csv；该采样不具备分辨单个毫秒级内核时钟的时间分辨率。

method=2 的 TunableOp 搜索在保留原布局 4096 方阵为未调优条目时，首调用耗时 64.44 s，得到 Gemm_Rocblas_-621284727。该安装版本在进程退出时写回结果。脚本初版在搜索结束后额外调用不存在的 write_file() 而报错；完整日志已归档，结果文件已核实含新条目，随后在新进程关闭搜索重放成功。脚本已修正。其余大型形状在 method=0/2 的重放复用经过验证的 hipBLASLt 候选，故这组数据只衡量固定方案在不同选择设置下的表现。

在同一组三次 GEMM 派发中，rocprof 的降维中位时间从 21.571 降至 8.258 ms，2048 投影从 5.607 降至 2.305 ms。两个慢内核均报告 63,488 B LDS、352 个累加 VGPR、120 个 VGPR；两个新内核分别报告 25,600/26,624 B LDS、128 个累加 VGPR、112 个 VGPR。六个内核 scratch 均为 0。分配量下降与调度资源压力减小相容，不能仅凭寄存器分配数推出实际占用率。完整网格、工作组和内核名见 benchmarks/kernel-resources.csv。

H3 覆盖 196 个扩散模型线性层，319 个保持 BF16；H5 覆盖全部 515 个。H3、H2、H1 在同一固定工作流上的三次热测中位分别为 2.9908、3.0170、3.0221 s/it。H4 为 3.1829。H3 是本次 H1–H5 中最快的混合策略。H1/H5 的文本编码器沿用旧严格加载器。旧的 AnimaStrictModel 加载器请求 torch.float16，混合加载器以原模型 BF16 为基底后置换选中层，所以 H1 与 H5 虽沿用一致的严格整数 GEMM 算法，外围浮点计算配置也可能影响两者差值。新融合节点以 H4 的模型与文本编码器为起点，LoRA 合并后再量化，更适合做 BF16 对照。

## HTTP 正常入口复核

在独立回环端口启动 ComfyUI，保留用户给定的三个运行参数，用 /prompt 提交 patches/ComfyUI_00061_AITER-ASM_api.json，经 /history 验证 success。正式 SaveImage 节点写出四张 1536×1024 PNG。在服务已就绪、模型未预热条件下，提交至完成历史可读为 83.52 s，服务端完整任务日志为 82.86 s。服务启动和节点导入在这两个时间之外。四张解码后的 RGB 数组与实验驱动保存的同 seed ASM 图逐像素一致。日志和图片在 logs/http-result.json、logs/http-server.log 与 images/http/。此复核使用独立服务进程；用户原有 8188 服务保持运行。

真实采样第 3–4 步的独立 ROCTx 窗口显示，LayoutNode 的升维仍是 28 次、251.23 ms/步；降维变为 28 次、230.75 ms/步；主要 2048 投影为 168 次、393.13 ms/步。前期 BF16 轨迹对应为 252.0、604.0、942.5 ms/步。布局优化的主要来源正是这两组投影。全部 GPU 内核合计 2257.65 ms/步。

融合 ASM 轨迹每步派发 224 次 aiter::I8gemm_bf16_perTokenI8_BpreShuffle_112x256，包含缩放输出的 GEMM 合计 443.53 ms。Triton _quantize 只派发 168 次，合计 79.91 ms。224 减去 28 组自注意力各节省的两次重复输入量化恰好为 168。FlashAttention 的 725.07 ms 基本持平于 BF16 布局轨迹的 724.99 ms。所有内核累计 1906.23 ms，同一带同步标记窗口墙钟 1910.90 ms。其余约 658 ms 分布在其他计算内核中。旧 W8A8 的输入量化及输出处理占 1369 ms；新路径除融合外还缩小了量化覆盖范围并共享 QKV，不能把全部端到端差异归给单个融合内核。

## 硬件计数器

公开计数器在本实例可以采集。针对固定 M=49152 的两组原始慢内核，单独重复采各计数器以避免多路复用。下表依次列出原布局与右操作数连续布局。带宽按 FetchSize、WriteSize 的 KiB 计数与派发时长换算；多次独立 pass 的比值为近似值。

|指标|降维原布局|降维新布局|2048 投影原布局|2048 投影新布局|
|---|---:|---:|---:|---:|
|实发 BF16 MFMA 指令数|201850880|100663296|50462720|25165824|
|MeanOccupancyPerActiveCU|1.000|1.978|1.000|1.965|
|TCC 命中率|69.15%|75.41%|67.11%|75.65%|
|HBM 读写 GB/s|203|780|226|888|
|LDS bank conflict 停顿占比|0.62%|约 0%|0.68%|约 0%|

两个新内核以约一半数量的 MFMA 指令完成相同逻辑乘加量，实测占用率接近翻倍；核心忙碌周期总数近似不变，同一工作在明显更短的时间内完成。新布局的实测 HBM 读取量甚至上升。原布局的瓶颈与不利的矩阵指令和工作组配置相符；以“HBM 总线达到上限”或“512 B 步幅单独造成降速”解释不了这些数据。每个计数器的原始值与内核资源记录在 profiles/ 和 benchmarks/pmc-summary.csv。

对 49152×2048×2048 的完整严格 INT8 投影，独立计数器测得输入量化约读 2497、写 2017 MiB；整数 GEMM 读 388、写 384 MiB；INT32 输出转型和缩放读 1537、写 1344 MiB。融合版本的输入量化读 192、写 97 MiB，带缩放输出的 ASM GEMM 读 432、写 192 MiB。合计写入量从约 3745 降至 289 MiB（减少约 92%）。这里是单个代表形状的显存计数，并非整步模型的总流量。FNUZ _scaled_mm 代表内核记录到 12,582,912 条 F8 MFMA，BF16 MFMA 计数为 0；真实工作流每步同类原生内核 224 次、480.77 ms，排除了仅用 FP8 储存后退回 BF16 GEMM 的解释。

原布局 + TunableOp 重放（Tuned-0）在真实图执行中取得 2.2413 s/it，三次 2.2412–2.2419。与 H4 的四张图逐张 SSIM 为 0.9289、0.9523、0.9175、0.9430，平均 0.9354，优于本次保持 BF16 的布局节点。热态每批含 VAE 解码约 68.19 s。首次图执行为 117.59 s，包含模型加载、编码与初始化。启动脚本中的环境变量已用独立 Python 进程复核：启用 TunableOp、关闭搜索、载入全部十个解，原布局降维对应 Gemm_Hipblaslt_197500。复现此配置使用原始 API 工作流，无需更改其节点连接。

## 复现文件索引

- [工作流固定参数](logs/workflow-settings.json)、[工作流 SHA-256](logs/workflow-hashes.txt)、[软件版本](logs/software.txt)、[ComfyUI Git 版本](logs/comfy-revision.txt)。
- [BF16 原工作流调优启动脚本](scripts/comfy-tuned.sh)、[可单独使用的布局节点工作流](patches/ComfyUI_00061_bf16_layout_api.json)、[最快 ASM 节点工作流](patches/ComfyUI_00061_AITER-ASM_api.json)。
- [BF16 节点代码](patches/anima_bf16_layout.py)；融合节点代码为 [包入口](patches/anima_fused_projection.py) 与 [Triton 逐行量化](patches/anima_row_quant.py)。本机融合节点安装在 ComfyUI/custom_nodes/anima_fused_projection/，包入口保存为 __init__.py。旧严格加载器及混合策略完整拷贝在 patches/anima_strict_w8a8/。
- [固定工作流重复测量](scripts/workflow.py)、[正常 HTTP 调用复核](scripts/http-smoke.py)、[五种后端设置](scripts/bench-backends.sh)、[独立低精度算子](scripts/low_precision.py)、[ASM 预排布验证](scripts/check-asm.py)、[Triton + ASM 数值验收](scripts/verify-asm.py)、[原生候选搜索](scripts/native.sh)、[TunableOp 搜索与重放](scripts/tune.sh)、[硬件计数器与其他实验命令](scripts/followup.sh)。
- AITER 接口以本机 0.1.10.post3 的 ops/quant.py 与 ops/gemm_op_a8w8.py 为准。[AMD AITER](https://github.com/ROCm/aiter)
- XCC 自定义计数器按 ROCm 7.2 文档从 SQ_WAVES 中选择对应维度，再对各 SE 求和。[ROCm 7.2 counter collection services](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.2.0/api-reference/counter_collection_services.html)

关闭 FNUZ 的 QKV 量化共享后，三次热测从中位 1.9716 上升至 2.0046 s/it，约多用 33.0 ms/步。共享与不共享的四张结果逐文件完全相同。只将 56 个 FFN 大投影接入融合 ASM、其余注意力保留布局优化的 BF16 时为 2.0658 s/it，四图平均 SSIM 为 0.7783。完整 AITER CK 为 2.1973 s/it，完整 ASM 为 1.9102 s/it；CK 使用 AITER 内建逐行量化，ASM 使用更接近严格舍入的 Triton 量化。

后端复核中，每种环境设置均记录到 438 次 BF16 rocblaslt_matmul API 调用；连同 5 次 FP32 参考计算，五组 rocprof 轨迹内 11 个 GEMM 内核的名称和调用次数完全一致。ROCBLAS_USE_HIPBLASLT=0 在该 PyTorch 基准里也走 hipBLASLt。原始五种环境配置的耗时不能直接命名为“纯 rocBLAS 对 hipBLASLt”。默认及所选布局的大内核名均带 SK0。Origami 选择设置在这些形状上未单独带来可重复收益；没有证据将提速归为 Stream-K。

批量实验固定使用布局节点。Batch 1/2/4 的采样热测中位分别为 0.6767/1.3349/2.2639 s/it。以包含 VAE 解码的热图执行时间折算，每小时分别约 175.0/177.6/209.0 张。就这三种实测批量，Batch 4 吞吐最高。ASM 在固定 Batch 4 下为 246.9 张/小时，调优 BF16 为 211.2 张/小时。

同一派发同时测 SQ_VALU_MFMA_BUSY_CYCLES 和 GRBM_GUI_ACTIVE，按 AMD 针对 gfx942 的 ROCprof Compute 公式归一化，降维的 MFMA 利用率由 **33.33% 升至 89.51%**，2048 投影由 **32.02% 升至 79.50%**。本来较快的 FFN 升维为 81.86%。这说明本次异常是特定默认内核只利用了约三分之一的矩阵运算资源。自定义每 XCC 的 SQ_WAVES 计数也表明，两种慢投影在原布局均为每 XCC 1760 个 wave，布局优化后四个 XCC 各 3072 个。两组在 XCC 之间的派发数量都很均匀，无法把差距解释为其中某个 XCC 没有被分配 wave。详见 [MFMA 利用率](benchmarks/mfma-util.csv)、[计数器汇总](benchmarks/pmc-summary.csv)、[AMD gfx942 指标定义](https://github.com/ROCm/rocprofiler-compute/blob/amd-staging/src/rocprof_compute_soc/analysis_configs/gfx942/0200_system_speed_of_light.yaml)。

Tuned-0 的真实轨迹中，三个大投影形状合计 224 次、856.41 ms/步，内核名对应 MT256x192x64_MI32x32x1。整步 GPU 内核累计 2239.04 ms，FlashAttention 为 725.05 ms。AITER-ASM 与 FNUZ 的 FlashAttention 也在约 725 ms/步；目前这是最快方案中耗时最多的单组内核，约占其总内核时间的 38%。

绕过 PyTorch 封装直接调用 rocblas_gemm_ex 后，原布局下纯 rocBLAS/Tensile 的升维、降维、2048 投影分别为 13.65、11.49、3.47 ms；同一调用允许使用 hipBLASLt 的默认值为 9.01、21.59、5.64 ms。纯 rocBLAS 在两种原始慢形状上更快，升维更慢，仍落后于经过候选搜索的 hipBLASLt。首次直接调用纯 rocBLAS 时，临时编译的库令 Tensile 从 /tmp/rocblas/library 定位数据库而失败，原始错误已归档。显式设置 ROCBLAS_TENSILE_LIBPATH=/opt/rocm/lib/rocblas/library 后六组布局测试均成功，结果分别保存在 benchmarks/direct-rocblas-0-retry.log 与 benchmarks/direct-rocblas-1.log。

调优 BF16 的原始 API JSON 通过 HTTP 运行成功，冷模型提交至完成为 112.95 s，服务日志记录完整任务 112.38 s。相对于节点驱动测试图，同 seed 的实际 HTTP 调优 BF16 图存在细节差异。单独提交原始 BF16 的 HTTP 对照时，首次客户端轮询上限约 108 s，在 30 步结束后、保存完成前超时；已将测试客户端改为 600 s 的单调时钟截止时间并重复测量。

同一 HTTP 入口重测原始工作流成功，冷模型从提交至四张图保存完成为 119.12 s（服务日志 118.66 s）。该组基准四图与 H4 驱动逐像素一致。以正常服务生成的基准为参考，调优 BF16 四图 SSIM 为 0.9392、0.8823、0.8758、0.9179，平均 **0.9038**；融合 ASM 平均 **0.7661**。调优 BF16 的节点驱动三次计时测量与 HTTP 服务对比采用不同独立进程，画质均值分别为 0.9354 和 0.9038，差异来源尚未定位。两种入口都保留了相同的采样速度结论。正常服务的冷模型完整耗时中，基准、调优 BF16、融合 ASM 分别为 119.12、112.95、83.52 s，包含文本编码、模型和 LoRA 加载、采样、解码、预览与最终 PNG 保存，不含服务启动。[HTTP 逐图复核](benchmarks/http-quality.csv)

本次 15 个配置共记录 60 轮完整图执行，并成功完成基准、调优 BF16 和融合 ASM 三组独立 HTTP 提交。其余不确定性包括更多 seed 与 LoRA 上的画质分布、XCC 内部 wave 完成时刻，以及不同 ROCm/PyTorch 版本是否有相同默认选核。当前数据能定位本机版本的慢内核，不能判定出现回归的首个版本。原始日志中进程退出阶段偶有 ModelPatcher.__del__ 的 ON_DETACH 异常，已保留；各有效配置均在退出之前完成四轮并检查输出。
