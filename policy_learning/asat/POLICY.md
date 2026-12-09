# RoboPolicy policy 实现说明（FM 原版 + 我们的 AR / 样条扩展）

本文写给要拿这个仓库的 policy 部分去训**另一个任务**的人。新任务只用 **state + vision**，不用力反馈。

全文以仓库 `ASAT` 分支（`GuanhuaJi/haptic-policy-learning`）的代码为准，路径都相对 `policy_learning/`。

所有数字（形状、参数量、超参）都直接从代码、配置和训练好的 checkpoint 读出，不是凭印象写的。去掉力输入的路径已经实际跑通过，见 §9：
- 原版 FM、ASAT FM、ASAT AR 三种模型去掉力后都训练了 20 步，存了 checkpoint；
- 再用部署 runtime 加载推理，输出 (16, 8) 的动作块。

目录：
1. 总览
2. 代码地图
3. 数据格式
4. 样本构造
5. 归一化
6. 观测编码器
7. FM 动作头与 flow matching
8. 训练
9. 去掉力反馈（state + vision）
10. 推理与部署
11. 我们的扩展：AR 与样条 FM
12. 迁移到新任务的清单
13. 坑

---

## 1. 总览

```
两路相机 × 2 帧 (BGR uint8 256×256)
   └─ 随机/中心裁剪 224 → DINOv2-small（冻结）→ 每张图 256 个 patch × 384 维
        └─ 2 个可学习 query（按 object_id / container_id 选）做 4 层 cross-attention 池化 → 每张图 2 个 token × 64 维
             └─ 拼成 context：2 帧 × 2 相机 × 2 query = 8 个 token × 64 维（有力时 +1 个力 token = 9）

state 历史 20 步 × 9 维（minmax 归一化）→ LSTM(hidden 24) → LayerNorm+Linear → 256 维
flow 时间 t ∈ [0,1] → 正弦编码 256 → MLP → 256 维
   └─ cond = [t_emb | state_emb] = 512 维，通过 AdaLN 注入每一层

动作头（DiT 风格 AdaLN Transformer，8 层，d=512）：
   输入 16 个带噪动作 token (16×8) → self-attn（双向）→ cross-attn 到 8 个 context token → FFN
   输出速度场 16×8 → Euler 10 步 → 反归一化 → 绝对 EEF 动作块 16×8
```

我们的扩展只换"动作头 + 训练目标"，观测编码器（上面前两块）完全不动：
- **AR**：同一个 AdaLN Transformer 改成**因果**的，输入 token 嵌入，输出 vocab 上的 logits，用交叉熵训练、贪心解码。
- **样条 FM**：同一个 FM 模型，目标从 16×8 的动作块换成 11×6 的 B 样条控制点。

## 2. 代码地图

### 他们的原版代码（我们没改）

| 文件 | 内容 |
|---|---|
| `scripts/policies/test_robot_flow_trainer_v2.py` | **训练入口**：读配置 → 数据 → processor → 模型 → AdamW + cosine 调度 → 训练循环 |
| `src/policies/config/run_config.py` | 配置 schema（pydantic），对应 JSON 里的 `feature / dataset / processor / model / algo / train / logging` |
| `src/policies/policies/flow_policy_config.py` | `AttentionModelConfig`：所有 `model.*` 字段及默认值 |
| `src/policies/policies/flow_policy_transformer.py` | **`FlowMatchingTransformerAttentionNetwork`**，主模型 |
| `src/policies/modules/vision/dino.py` | `DinoImageEncoder`：裁剪、ImageNet 归一化、DINOv2 |
| `src/policies/modules/fusion/attention_projector.py` | `CrossAttentionPooling`：query 对 patch 做 cross-attention |
| `src/policies/modules/task/learnable_query.py` | `LearnableQueryTokens`：按任务 id 选 query |
| `src/policies/modules/state/history_encoder.py` | `StateHistoryEncoder`：LSTM / MLP |
| `src/policies/modules/policy_head/transformer.py` | `TransformerActionDecoder`、`AdaLNTransformerBlock`、`AdaLN` |
| `src/policies/modules/force/force_encoder.py` | `ForceWindowEncoder`（不用力时不会被构造） |
| `src/policies/algorithms/flow_matching.py` | 路径、时间采样、ODE 求解器、`compute_loss`、`generate_samples` |
| `src/policies/datasets/robot_datasetv2.py` | `RobotDataset`：读 HDF5 + mp4 shard，在线解码视频 |
| `src/policies/datasets/schema.py` | `FeatureDef` / `FeatureConfig`：history / future 窗口 |
| `src/policies/training/robot_processor.py` | 归一化统计和 minmax / zscore |
| `src/policies/training/input_adapters.py` | `ImageInputAdapter`：把 batch 打包成模型入参 |
| `src/policies/training/train_loop.py` | `RobotFlowTrainer`：AMP、梯度裁剪、eval、存 checkpoint |
| `src/policies/training/policy_wrapper.py`、`policy_loading.py` | 模型 + processor 一起存 / 读 |
| `scripts/policies/fanuc_policy_runtime.py` | 部署推理：图像预处理、历史堆叠、采样、反归一化 |
| `tools/lampshade_force_window_training/convert_fanuc_batch_to_robopolicy.py` | FANUC 原始录制 → small-files 数据集（FANUC 专用） |

### 我们加的代码（`asat/`）

| 文件 | 内容 |
|---|---|
| `train_token_policy.py` | 我们的训练入口：直接调用上面的原版 `main()`，只替换数据加载器、模型类和 adapter |
| `token_policy.py` | `TokenARTransformerNetwork`（AR）、`SplineFMTransformerNetwork`（样条 FM）、`RawFMRTCNetwork`（原版 FM + RTC）、`TokenInputAdapter` |
| `token_codecs.py` | 每种表示的 token 表、解码、语法约束 |
| `build_pairs.py`、`pairs_data.py` | 把原版 loader 产出的样本预先 dump 成 `.npy`，训练时用 mmap 随机读，不再在线解码视频 |
| `chunks.py`、`make_spline_mats.py`、`build_fixed_reps.py`、`build_fast.py`、`build_acodec2.py`、`build_oat.py`（+ `oat/`、`oat_train.sh`）、`export_oat_decoder.py` | 逐帧动作块 → 各种表示（离散 tokenizer 都在数据集上拟合） |
| `rtc.py` | 各表示的 RTC 衔接、ΠGDM Euler 采样器 |
| `make_configs.py`、`train.sh`、`launch_all.sh` | 配置生成和批量启动 |
| `eval_offline.py` | 验证集离线误差 |
| `policy_runtime.py`、`policy_server.py`、`serve.sh` | 部署：加载任意表示的 checkpoint、KV cache、RTC |

## 3. 数据格式（small-files）

训练读的是转换后的目录，例如 `datasets/lamp_four_conditions_state20_fw64/haptic_with_shade/`：

```
<data_dir>/
  dataset_manifest.json          # tasks: [{task, task_slug, manifest}]
  normalization_stats__tasks_<hash>.npz   # 第一次训练时自动生成的归一化缓存
  <task_slug>/
    demo_manifest.json           # shards: [{hdf5, demos:[{demo_key, task, length, ...}], videos:{cam:{mp4, sidecar}}}]
    shards/shard_000.hdf5
    videos_shards/<cam>/shard_000.mp4    # 一个 shard 内所有 demo 的帧首尾相接
    videos_shards/<cam>/shard_000.json   # sidecar: segments[{demo_key, frame_start}]
```

HDF5 里每个 demo 是 `data/<demo_key>/`，FANUC 数据集里有这些字段：

| 路径 | 形状 | 说明 |
|---|---|---|
| `actions` | (T, 8) | `[x, y, z, qx, qy, qz, qw, gripper]`，**绝对** EEF 目标；只有 yaw 在变，所以 qx = qy ≡ 0；gripper 是 0/1 |
| `modalities/robot_state/robot0_eef_pos` | (T, 3) | 测得的位置 |
| `modalities/robot_state/robot0_eef_quat` | (T, 4) | 上一条指令的 yaw 对应的四元数（"previous command"，防止同一步的动作标签泄漏进 state） |
| `modalities/robot_state/robot0_gripper_qpos` | (T, 2) | `[上一条夹爪指令, 0]` |
| `modalities/robot_state/robot0_joint_pos` | (T, 7) | 有这个字段，但配置里没用 |
| `obs/force_window` | (T, 64, 6) | 力窗口，**新任务不需要** |
| `modalities/*/timestamps`、`timestamps` | (T,) | 对齐用 |

- **时间网格**：10 Hz 均匀网格。每一步取最近的 state 和最近的视频帧（`state_match / video_match = latest`）。视频也是 10 fps，第 t 帧就是 HDF5 的第 t 行；对应关系是 `frame_index = sidecar.frame_start + t`。
- **图像**：mp4 里存的是 256×256，cv2 解码出来是 **BGR**，后面的流程都**不转 RGB**（见 §13）。
- **配置**：`feature` 里每个特征用 `paths` 指向 HDF5 字段，多个 path 会按最后一维拼接。例如 `state` = pos(3) + quat(4) + gripper_qpos(2) = 9 维。

新任务如果原始数据不是 FANUC 格式，需要自己写一个转换脚本，产出同样的目录结构。字段名可以随意，只要配置里的 `paths` 对得上。可以参考 `convert_fanuc_batch_to_robopolicy.py` 的写出部分。

## 4. 样本构造（`robot_datasetv2.py`）

每个特征 `FeatureDef(key, shape, source_type, paths | camera_names, history, future)` 定义一个窗口 `[t-history, …, t, …, t+future]`，长度 = history + 1 + future。

| 特征 | 配置 | 张量 |
|---|---|---|
| `actions` | history 0, future 15 | (16, 8)：从当前步 t 开始的 16 步动作块 |
| `state` | history 19, future 0 | (20, 9)：t-19 … t |
| `images` | `source_type: video`，cameras `[external, wrist]`，history 1 | 每个相机 (2, 3, 256, 256) uint8：t-1、t |
| `force` | history 1 | (2, 64, 6)，只用最后一步。**新任务删掉这一项** |

规则：
- **起点**：每个 demo 的样本起点是 `t = 0 … n-1-max_future`，也就是 `n-16`。**末尾不补齐**，所以最后 15 帧不会作为"当前帧"出现。
- **历史补齐**：`history_padding: "first"`，t-k < 0 时重复第 0 帧。部署端也按这个规则补齐。
- **train/val 划分**：按 `md5(split_seed|task_slug|shard_id|demo_key)` 打分，分数小于 `val_fraction` 的进验证集。这是确定性的，但比例只是近似（FANUC 50 条 → 44/6）。
- **任务 id**：processor 用 `obj_to_idx / container_to_idx` 在任务字符串里做词匹配，生成 `task_indices` (B, 2)，没匹配上就记 0。单任务时直接配置 `{"fanuc": 0}` / `{"haptic": 0}`，两个 id 全是 0。**模型要求必须有这两个 id**，见 §6。
- **原版 loader**：k-pass 窗口加后台线程按块解码 mp4，很慢（会刷 `STALL decode_wait`）。我们用 `asat/build_pairs.py` 把它产出的样本原样 dump 成 `.npy`（逐字节一致），训练时用 `pairs_data.py` 随机读，见 §11.1。

## 5. 归一化（`robot_processor.py`）

- `normalization_type: "minmax"`，作用在 actions 和 state 上；图像不做这一步，由 DINO 内部做 ImageNet 归一化。
- 公式：`x01 = (x - min) / (max - min + 1e-6)`，**范围是 [0, 1]**，不是 [-1, 1]。flow 的噪声是 N(0, 1)，但数据落在 [0, 1]。
- min / max 是在**整个数据集的所有帧**上算的，**验证集也算在内**。算完缓存到 `<data_dir>/normalization_stats__tasks_<hash>.npz`。**换了数据一定要删掉这个缓存**，否则会静默沿用旧的统计量。
- 常数维（FANUC 的 qx、qy）：max = min，归一化后恒为 0，反归一化回到常数。
- checkpoint 里存了 `processor_stats`，部署时直接用它，不需要原始数据。
- 反归一化：`x = x01 * (max - min + 1e-6) + min`。

## 6. 观测编码器（`FlowMatchingTransformerAttentionNetwork.encode_observations`）

FANUC 配置下各张量的形状，B 是 batch：

1. **图像**：
   - 输入 `images` (B, 2 帧, 2 相机, 3, 256, 256) uint8，先展平成 (B·4, 3, 256, 256)。
   - `DinoImageEncoder`：/255 → 训练时 `RandomCrop(224)`、eval 时 `CenterCrop(224)` → ImageNet mean/std → `facebook/dinov2-small`（`freeze_vision_backbone: true`，22.1M 参数全部冻结）。
   - 取 `last_hidden_state[:, 1:]`，得到 **256 个 patch × 384 维**（16×16 网格，patch 14）。
2. **任务 query**：
   - `obj_query`、`cont_query` 是两个 `LearnableQueryTokens(num_tasks=…)`，按 object_id / container_id 各选 1 个 384 维 token，得到 q (B·4, 2, 384)。
   - **`num_query_tokens` 必须是 2**，代码里写死了。
3. **融合**：
   - `CrossAttentionPooling`：patch 先过 Linear + LayerNorm；然后 4 层 TransformerStack（query 自注意力 + 对 patch 的 cross-attention，8 头，FFN 256，dropout 0.1）；最后 LayerNorm + Linear 投到 64 维。
   - 每张图输出 (2, 64)。
   - `camera_feature_combine: concat`：两个相机的 token 拼接，**不是**平均。
   - 最终 **context = (B, 2 帧 × 2 相机 × 2 query = 8, 64)**。有力时再拼上 1 个力 token，变成 9。
4. **state**：
   - 输入 (B, 20, 9)，已经 minmax 归一化。
   - `StateHistoryEncoder(lstm, hidden 24, 1 层)` 取最后的 hidden，再 LayerNorm + Linear 到 256 维。
   - `relative_history: false`，两个辅助损失权重都是 0。
   - 这一块很小，约 1 万参数。

可选的模态 dropout（`drop_*_prob`）和 state 辅助损失在所有 FANUC 配置里都是 0。

## 7. FM 动作头与 flow matching

### 动作头 `TransformerActionDecoder`（42.8M 参数）

- **输入嵌入**：`tokens = Linear(8→512)(x_t) + pos_embed(1, 16, 512)`。
- **条件 `cond` (512)**：`[time_mlp(SinusoidalPosEmb(256)(t)) | state_emb]`。
  - `t` 直接取 [0, 1] 里的值，**没有 ×1000**。
- **8 个 `AdaLNTransformerBlock`**，d_model 512，8 头，FFN 2048（GELU），dropout 0.1：
  ```
  x += SelfAttn(AdaLN1(x, cond))           # 16 个动作 token 之间双向
  x += CrossAttn(AdaLN2(x, cond), context) # 对 8 个观测 token
  x += FFN(AdaLN3(x, cond))
  ```
  `AdaLN(x, c) = LayerNorm(x, 无仿射) * (1 + scale(c)) + shift(c)`，其中调制层的 Linear 用零初始化。
- **输出**：`out_proj(LayerNorm(x))` 得到 (B, 16, 8) 的速度，`out_proj` 也是零初始化。

### Flow matching（`algorithms/flow_matching.py`，配置 `algo`）

- 路径：`linear`，`x_t = (1-t)·x0 + t·x1`，其中 x0 ~ N(0, I) 是噪声，x1 是数据（归一化后的动作）。目标速度是 `x1 - x0`。
- 时间采样：`uniform`，`t ~ U(0, 1)`，再 `clamp(max = t_max = 0.999)`。
- 损失：速度的 MSE，所有元素取平均。不做 padding mask，因为末尾本来就不补齐。
- 采样：`euler` 10 步，t 从 0（噪声）走到 1（数据），`linspace(0, 1, 11)`。没开 velocity clamp，`guidance_scale = 1`，即不用 CFG。
- **没有 EMA**。

### 参数量（FANUC 配置）

| 部分 | 参数 |
|---|---|
| DINOv2-small | 22.1M（冻结） |
| 融合、query 等 | 5.7M |
| FM 头 | 42.8M |
| 力编码器 | 0.027M |
| **可训练合计** | 约 48.5M |

## 8. 训练

入口：

```bash
cd policy_learning
PYTHONPATH=$PWD/src python scripts/policies/test_robot_flow_trainer_v2.py --config <cfg.json> [--resume latest]
```

我们的入口（会自动调用上面的原版 `main()`）：

```bash
PYTHONPATH=$PWD/src python asat/train_token_policy.py --rep <rep> --config <cfg.json>
```

| 项 | 值 |
|---|---|
| 优化器 | AdamW，lr 1e-4，weight decay 1e-4 |
| 调度 | 线性 warmup 500 步，然后 cosine 衰减到 lr × 1e-4 |
| 步数 / batch | 100k 步，batch 16（单卡） |
| 精度 | AMP（fp16 autocast + GradScaler），梯度裁剪 1.0 |
| eval | 每 1000 步在验证集上取 2 个 batch，生成动作，记 `val/mse_norm`、`val/mse_raw` 等 |
| 存档 | 每 10k 步存一次，最后存 `ckpt_final.pt`。`keep_last_checkpoints` 默认 0，**不会自动删旧档**，每份约 670 MB（含优化器状态） |
| checkpoint 内容 | `run_config`（完整配置）、`model_state_dict`、`processor_stats`、优化器 / 调度器 / scaler 状态、`step` |
| 输出 | `logging.out_dir/`：`run_config.resolved.json`、`metrics.jsonl/csv`、`loss_curves.png`、`checkpoints/` |
| 耗时 | 用预 dump 的 pairs 时，100k 步约 1.8–2.0 小时，峰值显存约 1.5 GB（RTX PRO 6000）。原版在线解码视频会慢很多 |

**一定要用完整的 JSON 配置**，比如 `asat/configs/haptic_with_shade/fm_raw/seed0.json`。`AttentionModelConfig` 的默认值和 FANUC 配置不一样：
- `freeze_vision_backbone` 默认 False；
- `policy_head_type` 默认 `conv`；
- `transformer_context_dim` 默认 256，`fusion_ff_dim` 默认 512；
- `state_encoder_type` 默认 `mean`。

## 9. 去掉力反馈（state + vision）

在 FANUC 配置上只改 3 处（和他们自己的 `scripts/policies/gen_ablation_noforce_configs.py` 做法相同）：

```python
cfg["feature"]["features"] = [f for f in cfg["feature"]["features"] if f["key"] != "force"]  # 不加载 force
cfg["model"]["use_force"] = False                                                            # 不构造力编码器、不加力 token
cfg["processor"]["norm_type_overrides"] = {}                                                 # 如果里面有 force 的条目就去掉
```

其余字段（`force_dim`、`force_window` 等）留着也没关系，`use_force = False` 时不会被读取。

效果：
- context 从 9 个 token 变成 8 个；
- adapter 和部署 runtime 看到 feature 里没有 force，就不会要求 `force` 输入（`predict(force_window=None)`）；
- 其他部分完全一样。

**已实测**（2026-12-09，GPU 0）。三种模型各改成无力版本，训练 20 步：

| 模型 | 训练 20 步 | 存档 | 用 runtime 加载推理 | 输出 | 延迟 |
|---|---|---|---|---|---|
| 原版 FM | ✓ | ✓ | `FanucPolicyRuntime` | (16, 8) | 32 ms |
| ASAT AR | ✓ | ✓ | `asat/policy_runtime.AsatPolicyRuntime` | (16, 8) | 176 ms |
| ASAT FM | ✓ | ✓ | `asat/policy_runtime.AsatPolicyRuntime` | (16, 8) | 33 ms |

可训练参数约 48.5M，比带力少 0.027M。

## 10. 推理与部署（`scripts/policies/fanuc_policy_runtime.py`）

1. **图像预处理**：每帧相机原图（BGR）先取**居中正方形**；如果配置了 `external_crop_xywh`，外部相机就用这个框。然后用 `cv2.resize(…, INTER_AREA)` 缩到 `raw_image_size = 256`。模型内部再做 `CenterCrop(224)`。
2. **历史**：
   - 图像取最后 2 帧，state 取最后 20 步；
   - 历史不够时按 checkpoint 的 `history_padding` 补齐（`first`：重复最早那帧）；
   - state 就是 §3 里的 9 维（位置、上一条 yaw 指令的四元数、`[夹爪指令, 0]`），由 `policy_client.make_policy_state` 组装。
3. 组装 `task_indices = zeros(1, 2)`，调用 processor 归一化，然后 `generate_actions`（Euler 10 步），反归一化得到 (16, 8) 的绝对动作块。
4. **客户端**（`robot_control/deploy/policy_client.py`）：默认每个动作块执行前 `--exec-steps 8` 步。也可以用流水线（异步）方式执行。我们在这里加了 `--rtc`（见 `asat/ONBOARDING.md`）。
5. **服务端**：`policy_server.py` 通过 pickle socket 收发 `info` / `predict` / `quit`。我们的 `asat/serve.sh <rep>` 可以起任意表示的模型。

## 11. 我们的扩展：AR 与样条 FM（`asat/`）

### 11.1 训练方式

`asat/train_token_policy.py` 会**原样运行**原版 `test_robot_flow_trainer_v2.main()`，配置、processor、优化器、调度、训练循环、eval、checkpoint 都不变，只在那个模块里替换 3 个名字：

| 替换 | 作用 |
|---|---|
| `create_robot_dataloader` → `pairs_data.create_pairs_dataloader` | 读预 dump 的 `runs/asat_pairs/<group>/{train,val}/`：`images_<cam>.npy` (N, 2, 3, 256, 256) uint8，以及 `state.npy`、`actions.npy`（有力时还有 `force.npy`），用 mmap 打开。训练用无限随机采样器（按 seed），验证按固定顺序。`--online` 可以退回原版 loader |
| `FlowMatchingTransformerAttentionNetwork` → `TokenARTransformerNetwork` 或 `SplineFMTransformerNetwork` | 观测编码器继承原版，只换动作头 |
| `ImageInputAdapter` → `TokenInputAdapter` | 在原 adapter 基础上，按 `(demo_key, frame_idx)` 查预先算好的 token 序列或控制点。**每个 batch 都会校验查到的动作块和 loader 给的 `actions` 一致**（误差 < 1e-4），不一致直接报错 |

每次训练都会写 `asat_train_info.json`（rep、vocab、seq_len 等），部署时靠它重建 codec。

`build_pairs.py --config <cfg>` 用的是原版 `RobotDataset`，按配置里的 feature 生成样本，所以去掉 force 后它就不会 dump force。FANUC 4357 个样本占 3.3 GB，大小随样本数 × 相机数 × 2 帧线性增长。

### 11.2 训了哪些模型（FANUC haptic_with_shade，seed 0，各 100k 步）

8 个模型 = 2 个 FM + 6 个 AR。代码也支持 BEAST FM（`beast_fm`），但没有训。

| `--rep` | 类型 | 目标 / token | vocab | 序列长度 |
|---|---|---|---|---|
| `fm_raw` | FM（原版） | 16×8 动作块 | – | – |
| `asat_fm` | FM | ASAT 控制点 11×6（连续） | – | – |
| `asat` | AR | ASAT 控制点 11×6，每维 1024 档 | 1024 | 66（固定） |
| `beast` | AR | BEAST 控制点 11×6，每维 1024 档 | 1024 | 66（固定） |
| `bin` | AR | 每步每维 1024 档，16×6 | 1024 | 96（固定） |
| `fast` | AR | FAST（DCT + BPE，官方 processor，scale 30，在训练集上拟合） | 1024 | ≤57 + EOS（可变） |
| `acodec2` | AR | ActionCodec2（官方 EEF profile，k = 0.08） | 4096 | ≤46 + EOS（可变） |
| `oat` | AR | OAT（官方训练配置，5001 epoch，horizon 16，32 个 register，6 维） | 1000 | 32（固定） |

### 11.3 表示是怎么构造的（`chunks.py`、`build_*.py`）

- **逐帧动作块**：和训练 loader 完全一样（起点 0…n-16，minmax 用同一套统计量）。token 表示先映射到 `xn = 2·x01 - 1 ∈ [-1, 1]`。
- **只编码 6 个活动维**：`ACTIVE = [x, y, z, qz, qw, grip]`。qx、qy 恒为 0，丢掉；解码给 policy 时再补回（归一化空间里补 -1 / 0）。**新任务要按自己的常数维重设 `ACTIVE`。**
- **ASAT**：
  - 左端 clamp 的均匀三次 B 样条，节点间距 2 步，H = 16 时有 11 个控制点；
  - 用延长窗口拟合：取 H + 3·span = 22 步，超出 demo 末尾的部分重复最后一个动作；
  - 拟合矩阵 `asat_M_ext` (11, 22)，基矩阵 B (16, 11)，见 `make_spline_mats.py`。
- **BEAST**：两端 clamp 的均匀三次样条，ridge 拟合（1e-4）。
- **离散化**：`ids = rint((clip(c, -1, 1) + 1) / 2 · 1023)`。控制点按"控制点优先、维度其次"展平，11×6 = 66 个 token。BIN 按"时间步优先"，16×6 = 96 个 token。
- **重建误差**：在 tokenizer 层面、全部帧上测（`runs/asat_reps/<group>/report_*.json`）：

  | 表示 | 位置 RMSE |
  |---|---|
  | BIN | 0.05 mm |
  | BEAST | 0.49 mm |
  | ASAT | 0.54 mm |

  也就是说，最终误差几乎全部来自 policy，tokenizer 本身的误差可以忽略。

### 11.4 AR 头（`token_policy.DiscreteARHead`）

**结构**和 FM 头相同：`AdaLNTransformerBlock` × 8，d 512，8 头，FFN 2048，dropout 0.1，cross-attention 到同样的 8 个 context token。区别：

| | FM 头 | AR 头 |
|---|---|---|
| self-attention | 双向 | **因果**（`causal=True`，同一套参数） |
| 输入 | `Linear(action)` + pos_embed(16) | `Embedding(vocab + 3)` + pos_embed(seq_len)。特殊 id：EOS = vocab，PAD = vocab+1，BOS = vocab+2 |
| AdaLN 条件 | `[t_emb | state_emb]` | `[可学习常量 cond_const (256) | state_emb]`：AR 没有 flow 时间，用常量占位，保证维度一致 |
| 输出 | 速度 (16, 8)，零初始化 | logits (vocab + 1)，即动作 token + EOS |
| 损失 | 速度 MSE | teacher forcing 交叉熵：输入 `[BOS, y_0 … y_{L-2}]`，目标 `y`，忽略 PAD |
| 参数量 | 42.8M | 43.6M（asat）～ 46.8M（acodec2），差别只在 embedding / 输出层 |

**解码**（`TokenARTransformerNetwork.generate_actions`）：
- **贪心 argmax**，带 KV cache（复用原仓库的 `KVCache`）。self-attention 缓存之前 token 的 K/V，cross-attention 只算一次。开不开 cache 输出 token 完全一样。
- 固定长度的表示屏蔽 EOS；可变长度的表示遇到 EOS 就停。
- **语法约束**：
  - FAST：移植 ArmTrack 的 FASTGrammar，保证解出来的 DCT 系数个数合法；
  - ACodec2：用官方的 `processor.grammar(16).next_token_mask`，通过 py3.12 worker 调用；
  - 无路可走时允许 EOS，这种情况解码无效，部署端会保持上一个位置。
- token 交给 codec 解码，再补回常数维，得到 (B, 16, 8) 的 minmax 空间动作。所以原版的 evaluator、反归一化和部署代码都能原样使用。

### 11.5 样条 FM（`SplineFMTransformerNetwork`）

- 原版 FM 模型完全不改，只是 `action_dim = 6`、`horizon = 11`。
- 目标是控制点 `ctrl01 = (ctrl + 1) / 2`，和动作处在同一个 minmax 尺度。B 的每一行和为 1，所以 `B @ ctrl01 = x01` 精确成立。
- 采样同样是 Euler 10 步，然后 `B @ ctrl01` 得到 16×6，再补回 8 维。

### 11.6 RTC（异步执行时的块间衔接，`rtc.py`）

| 表示 | 做法 |
|---|---|
| `asat`（AR） | 细分：把正在执行的样条在执行到的位置 `start` 处重新锚定（精确的节点插入；偶数 `start` 时残差约 1e-16）。前 `ceil(delay/2) + 3` 个控制点的 token 直接固定 |
| `asat_fm` | 同样用细分得到前几行控制点，对它们做 ΠGDM 引导，掩码是**硬的 0/1**（不做软条件） |
| `fm_raw` | Black et al. 2025 原版 RTC：ΠGDM，软掩码（已提交步权重 1，其余重叠部分指数衰减），β = 5 |
| `bin` | 固定已提交步的 token |
| `beast` | 控制点平移（近似） |
| `fast` / `acodec2` / `oat` | 没有时间局部性，只能 naive async |

ΠGDM 更新：`v += min(β, (1-t)/(t·r²)) · Jᵀ·W·(target - x̂1)`，其中 `x̂1 = x + (1-t)·v`，`r² = (1-t)² / (t² + (1-t)²)`。

### 11.7 结果（FANUC haptic_with_shade，验证集 526 个样本，最终 checkpoint，离线）

| 模型 | 位置 RMSE (mm) | yaw RMSE (°) | 夹爪错误率 | batch 1 推理延迟 |
|---|---|---|---|---|
| **ASAT FM** | **7.6** | **3.8** | 2.1% | 约 33 ms |
| RAW FM（原版） | 8.4 | 4.0 | 2.1% | 约 33 ms |
| OAT AR | 10.8 | 5.0 | 2.2% | 约 110 ms |
| BEAST AR | 11.8 | 6.3 | 2.6% | 约 190 ms |
| ACodec2 AR（语法约束） | 11.9（不用语法约束 17.5） | 8.0 | 3.5% | 80–130 ms |
| BIN AR | 12.8 | 6.8 | 4.0% | 约 250 ms |
| ASAT AR | 12.9 | 6.2 | 2.9% | 约 210 ms |
| FAST AR（语法约束） | 15.5（不用语法约束 23.8） | 6.4 | 4.0% | 85–130 ms |

- 平滑度：ASAT FM 的 jerk 是 0.64，RAW FM 是 2.22。
- 离线误差只是参考。原版 RAW FM 在真机上是 29/30。
- 在这么小的数据量（44 条 demo）下，FM 明显优于各种 AR。

## 12. 迁移到新任务的清单

### 只用原版 FM（最简单）

1. 把数据转成 §3 的格式：
   - 动作建议用绝对 EEF；
   - state 字段自己定，写进 `paths`；
   - 相机名对应 `cameras` 和 `camera_names`；
   - 视频 256×256，保持 BGR；
   - 帧和动作在同一个时间网格上一一对应。
2. 从 `asat/configs/haptic_with_shade/fm_raw/seed0.json` 复制一份，然后：
   - 按 §9 去掉 force；
   - 改 `actions.shape`、`state.shape`、`state.paths`，以及 `images.camera_names` 和 `dataset.cameras`；
   - 改 `dataset.data_dir` 和 `task_filter.include_task_slugs`；
   - 需要时改 `processor.obj_to_idx` / `container_to_idx`，单任务保持各 1 个即可；
   - 改 `logging.out_dir` 和 `seed`。
3. chunk 长度 / 历史长度：改 `actions.future`（H - 1）、`state.history`、`images.history`。
4. 删掉旧的 `normalization_stats__*.npz`，然后训练。
5. 部署：
   - `FanucPolicyRuntime` 里写死了相机名 `external` / `wrist`，state 是 9 维，`task_indices` 是 0；
   - 换相机名或 state 时要改 `predict`，大约 10 行。

### 要用我们的 AR / ASAT

还要做这些：
1. `chunks.py`：改 `GROUP`、`ACTIVE` / `CONST`（常数维）、`H`；验证集 key 现在是从 FANUC 的 `experiment.json` 读的，要换成新任务的划分。
2. `make_spline_mats.py`：按新的 H 重新生成样条矩阵。span 2 时控制点数 = H/2 + 3。
3. 依次运行 `build_fixed_reps.py`（raw、bin、beast、asat）、`build_fast.py`、`build_acodec2.py`、`oat_train.sh` + `build_oat.py` + `export_oat_decoder.py`。离散 tokenizer 都**在新数据上重新拟合**。
4. `build_pairs.py --config <新配置>`，然后用 `make_configs.py` 生成各表示的配置（改里面的 `GROUP` / `DATA_DIR`），再用 `train.sh` / `launch_all.sh` 训练。
5. 部署时 `policy_runtime.py` 会通过 `asat_train_info.json` 找到 reps 目录，或者从 `asat/artifacts/<group>/` 加载。

## 13. 坑

- **BGR**：训练（cv2 解码 mp4）和部署（相机 BGR）都没有转 RGB，DINO 看到的是 BGR 图却用 RGB 的 ImageNet mean/std。两边一致所以没问题，但**新数据如果用 RGB 存，部署端也要用 RGB**，不要只改一边。
- **默认值陷阱**：见 §8 末尾，一定要从完整配置开始改。
- **归一化缓存**：换数据、换字段以后要删掉旧缓存。另外统计量包含验证集。
- **minmax 是 [0, 1]**：自己写的 tokenizer 或后处理不要假设是 [-1, 1]。我们的 token 表示是自己再乘 2 减 1。
- **末尾不补齐**：每条 demo 的最后 H-1 帧不会作为当前帧出现。如果任务在结束时需要特定行为（比如松手后停住），要考虑在动作末尾补几帧。
- **`num_query_tokens = 2` 且必须提供 `task_indices` (B, 2)**：单任务时就传全 0。
- **图像历史和 state 历史是独立的**：`images.history = 1` 表示 2 帧，`state.history = 19` 表示 20 步。DINO 的计算量只和图像帧数有关。
- **原版 loader 在线解码视频**，CPU 是瓶颈。大数据集建议先用 `build_pairs.py` dump，注意磁盘占用（N × 相机数 × 2 帧 × 196 KB）。
- **不会自动删 checkpoint**，100k 步会产生 10 + 1 份，每份约 670 MB。我们发布时用 `release_checkpoints.py` 去掉了优化器状态，每份约 280 MB。
- AR 解码比 FM 慢 3–8 倍（每个 token 一次前向，即使有 KV cache 也只快 3–15%）。实时性要求高的任务优先用 FM / ASAT FM。
