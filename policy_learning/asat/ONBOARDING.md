# ASAT 基线真机部署：上手文档（给部署电脑上的 Claude Code session）

> 读完这份文档就能接手部署。仓库：`https://github.com/GuanhuaJi/haptic-policy-learning`，分支 **`ASAT`**。
> 所有我们新增的代码都在 `policy_learning/asat/`；客户端只改了 `robot_control/run-policy-client.sh` 和
> `robot_control/deploy/policy_client.py`（新增参数，默认行为不变）。更短的命令速查见同目录 `DEPLOY.md`。

## 0. 协作规则（用户的偏好，务必遵守）

- 用**中文**和用户沟通；时间用 **PST**；汇报结果时总是**和 ActionCodec2 配对**说。
- git：只在 `ASAT` 分支上**本地提交**；**不要 push**、不要动 `main`，除非用户明确要求。
- **删除任何东西前先问用户**（录制数据、checkpoint、环境等）；**不要停掉正在运行的任务**（kill 只按 PID，不用 `pkill -f`）。
- 不要修改 `policy_learning/asat/vendor/`（官方 FAST / ActionCodec2 原样拷贝）和 `asat/artifacts/`（训练时拟合好的表示，改了就和 checkpoint 对不上）。
- 机器人有安全风险：任何改动先离线验证（第 8 节），真机上先单个 chunk / 低速试。

## 1. 背景：我们在做什么

- 任务：FANUC 机械臂 lampshade 任务里的 **"有灯罩 + 力反馈（haptic_with_shade）"** 条件。训练数据 `batch_20261106-153546`（50 条成功示教，44 训练 / 6 验证）。他们原版模型（RoboPolicy flow matching）在这个条件下部署成功率 **29/30**。
- 目标：用**完全相同的设置**（10 Hz、action chunk 16、绝对位姿 + 四元数 + 夹爪 8 维动作、两路相机 DINOv2 + 20 步状态 LSTM + 64 帧力窗口、100k 步）只替换**动作表示 / 解码头**，在真机上对比各个 baseline，重点是我们的方法 **ASAT**（左端 clamp 的 B 样条 + 细分；节点间距 2 步，11 个控制点）。
- 动作是**绝对 EEF 目标**；四元数只有 yaw 在变（qx = qy ≡ 0），离散表示只编码 6 维，解码时补回 qx = qy = 0。
- 当前只有 **seed 0**（每个模型一个 checkpoint）。

## 2. 8 个模型（命令里的 `<rep>`）

| `<rep>` | 模型 | 离线验证误差*（位置 RMSE） | 推理延迟** | 支持 RTC |
|---|---|---|---|---|
| `fm_raw` | 他们原版 flow matching（**基线**，先复现它） | 8.4 mm | ~33 ms（RTC ~100 ms） | ✓ ΠGDM 软掩码（原版 RTC） |
| `asat_fm` | 同一 FM 模型，预测 ASAT 控制点 | **7.6 mm** | ~33 ms（RTC ~100 ms） | ✓ ΠGDM 硬掩码 |
| `asat` | ASAT 离散 AR | 12.9 mm | ~210 ms | ✓ 细分衔接（固定前缀 token） |
| `acodec2` | ActionCodec2 离散 AR（官方语法约束） | 11.9 mm | ~80–130 ms | ✗（只能 naive async） |
| `bin` | BIN 离散 AR | 12.8 mm | ~250 ms | ✓ 固定已提交步 token |
| `beast` | BEAST 离散 AR | 11.8 mm | ~190 ms | ✓ 平移控制点（近似） |
| `fast` | FAST 离散 AR（语法约束） | 15.5 mm | ~85–130 ms | ✗ |
| `oat` | OAT 离散 AR | 10.8 mm | ~110 ms | ✗ |

\* 全部 526 个验证样本、最终 checkpoint，只是离线参考；真机成功率才是目标（原版 8.4 mm 也有 29/30）。
\** RTX PRO 6000、batch 1、预热后；部署电脑的 GPU 可能更慢，第一次推理有额外预热开销。

## 3. 3 种执行方式（只改客户端参数）

| 方式 | 客户端参数 | 说明 |
|---|---|---|
| **同步**（和他们原版部署一样） | `--exec-steps 8` | 每个 16 步 chunk 执行前 8 步，停下等下一次推理 |
| **naive async** | `--pipeline --replan-steps 2` | 边执行边推理；新 chunk 到了跳过已执行步直接切换（他们原有功能） |
| **RTC async** | `--pipeline --rtc --rtc-delay-steps D --replan-steps 2` | 新 chunk 接着正在执行的 chunk 走；D ≥ 推理延迟 × 10 Hz：**FM 用 D=1，AR 用 D=3** |

RTC 在离线测试里的效果（切换点位置跳变，naive → RTC）：asat 5–6 → **0.01–0.04 mm**；bin 6–8 → 0.00；beast 6–8 → 0.4–1.6；
`asat_fm` / `fm_raw` 本来只有 1–3 mm 且 ΠGDM 几乎不起作用（这两个 FM 在给定观测时接近确定性输出，∂x̂₁/∂x ≈ 0.03–0.13，这是已知现象，不是 bug）。

## 4. 一次性准备

前提：conda 环境 `robopolicy`（他们的 policy 环境：torch、transformers、scipy、h5py、opencv、huggingface_hub）和 `fanuc-realsense`（机器人客户端环境），uv（`curl -LsSf https://astral.sh/uv/install.sh | sh`），C++ 编译器（g++），能访问 huggingface.co。

```bash
cd <haptic-policy-learning 的 clone>
git fetch origin && git switch ASAT && git pull
cd policy_learning
conda activate robopolicy
bash asat/setup_deploy.sh        # 建 asat/.venv-ac2（ActionCodec2 官方源码，Python 3.12，编译原生扩展）并检查 robopolicy 环境
bash asat/fetch_checkpoints.sh   # 从 HF 公开仓库下载 8 个模型 -> asat/checkpoints/haptic_with_shade/，自动校验 sha256（不需要登录）
```

`setup_deploy.sh` 结尾应打印 `[setup] ActionCodec2 env ok` 和 `[setup] RoboPolicy env ok: ... cuda True`。
只部署不含 ActionCodec2 的模型时可用 `bash asat/setup_deploy.sh --no-acodec2`。

checkpoint 的存放位置：Hugging Face 公开数据集仓库 `DiscreteRTC/dRTC` 的 `fanuc/checkpoints/haptic_with_shade/`（说明见 `fanuc/README.md`）。
只下某几个：`bash asat/fetch_checkpoints.sh fm_raw asat_fm`。备用来源：GitHub 草稿 Release（`bash asat/fetch_checkpoints.sh --gh`，需要 `gh auth login` 且账号对仓库有写权限），或从训练机 tams02 拷贝 `/scratch/wangpc/BSplineEncoder/third_party/ref_code/haptic-policy-learning/policy_learning/runs/asat_release/haptic_with_shade/*` 到 `policy_learning/asat/checkpoints/haptic_with_shade/`。

每个模型下载后是三个文件：`<rep>_seed0_ckpt_final.pt`（权重 + 运行配置 + 归一化统计）、`<rep>_seed0.json`（客户端的 `CONFIG`）、`<rep>_seed0_info.json`（表示类型）。

## 5. 部署命令

**终端 1：推理服务器**

```bash
cd <clone>/policy_learning && conda activate robopolicy
bash asat/serve.sh <rep> 9555 0          # 模型名、端口、GPU 编号；只监听 127.0.0.1
```

`serve.sh` 启动时会打印本模型对应的客户端命令（`CONFIG` 已填好）。看到 `[asat-runtime] rep=<rep> ...` 和 `[policy-server] listening on 127.0.0.1:9555` 即就绪。

**终端 2：机器人客户端**（`fanuc-realsense` 环境由 run-policy-client.sh 自己用 `conda run` 调起）

```bash
cd <clone>/robot_control
POLICY_SERVER_MODE=external POLICY_PORT=9555 \
CONFIG=../policy_learning/asat/checkpoints/haptic_with_shade/<rep>_seed0.json \
POLICY_RECORD_ROOT=<录制根目录>/<rep>_<执行方式>/deploy_recordings \
./run-policy-client.sh \
  --anchor <FANUC85_Control>/dataset/batch_20261106-153546/anchor.json \
  --action-mode absolute --rotation-encoding quat --control-hz 10 \
  --initial-gripper-state <open|closed> \
  <执行方式参数：--exec-steps 8 | --pipeline --replan-steps 2 | --pipeline --rtc --rtc-delay-steps D --replan-steps 2> \
  [--picture-anchor <...>/picture_anchor.json]
```

- `--anchor`：这批数据采集时的起始位姿（机器人电脑上 `FANUC85_Control/dataset/batch_20261106-153546/anchor.json`）。
- `--initial-gripper-state`：只声明夹爪当前状态、不会动它（8 维动作带夹爪，必须声明或先手动 `o`/`c`）。夹爪输出 ≤0.4 开、≥0.6 合，中间保持。
- 力安全阈值默认 `--force-limit-n 50`（|F| 超过即停止并回起点），保持默认。
- `POLICY_SERVER_MODE=external` 表示服务器已在跑、客户端不再自己启动（不设时 run-policy-client.sh 行为和原来一样，启动他们原版服务器）。

**例子**

```bash
# 复现基线：原版 FM，同步
bash asat/serve.sh fm_raw 9555 0
#   客户端 ... CONFIG=.../fm_raw_seed0.json ... --exec-steps 8
# ASAT AR，RTC
bash asat/serve.sh asat 9555 0
#   客户端 ... CONFIG=.../asat_seed0.json ... --pipeline --rtc --rtc-delay-steps 3 --replan-steps 2
# ASAT FM，RTC
bash asat/serve.sh asat_fm 9555 0
#   客户端 ... CONFIG=.../asat_fm_seed0.json ... --pipeline --rtc --rtc-delay-steps 1 --replan-steps 2
```

换模型：终端 1 里 Ctrl-C 停服务器、换 `<rep>` 重启；终端 2 的 `CONFIG` 和录制目录跟着换。

**服务器放在 GPU 服务器上（部署电脑没 GPU / 太慢时）**：在 GPU 机器上同样 `bash asat/serve.sh <rep> 9555 0`，部署电脑先开隧道 `ssh -N -L 9555:127.0.0.1:9555 <user>@<GPU 机器> &`，再按上面启动客户端（`CONFIG` 用部署电脑本地那份 `<rep>_seed0.json`）。训练机 tams02 上已有全部 checkpoint 和环境。

## 6. 机器人键盘操作（他们原有）

有 `--picture-anchor` 时：`Space` 开始；`p` 结束并保存、移动到拍照位姿拍白板，然后等待标注；`r` 空闲时回起点；`t` 成功；`f` 失败；`d` 丢弃本次；`q`/`Esc` 退出。
无 `--picture-anchor` 时：`Space` 开始；`r` 停止并回起点；`t/f/d` 标注或丢弃；`q`/`Esc` 退出。

## 7. 实验记录规范（建议）

- 录制目录按 `<rep>_<sync|naive|rtc>` 分开（`POLICY_RECORD_ROOT`），每次试验都用 `t`/`f` 标注，失败原因（力超限 / 没对准 / 卡住等）记在一个表里。
- 他们原版的评估是 3 seeds × 10 次；我们只有 seed 0，建议每个 模型×执行方式 至少 10 次，先跑：
  1. `fm_raw` 同步（复现 29/30 的基线）→ 2. `asat_fm` 同步 → 3. `asat` 同步 → 4. `acodec2` 同步 → 再跑 async / RTC 对比 → 其余模型。
- 每次试验的录制包含机器人力 / 位置日志、两路视频和结果标签，后续可算轨迹平滑度（jerk、切换处跳变）。

## 8. 验证与自检

```bash
cd <clone>/policy_learning && conda activate robopolicy
PYTHONPATH=src python asat/deploy_selftest.py asat/checkpoints/haptic_with_shade/*_ckpt_final.pt
```

对每个模型用模拟观测调用推理：应输出 `action_dim 8 shape [16, 8] finite True valid 1.0` 和延迟。
（`asat/rtc_selftest.py`、`eval_offline.py` 需要训练机上的验证数据对 `runs/asat_pairs/`，部署电脑上没有，不用跑。）

## 9. 日志提示和排错

| 现象 | 含义 / 处理 |
|---|---|
| 服务器 `[asat-runtime] WARNING: token stream did not decode; sending a hold-pose chunk` | 这次解码失败，发出去的是"保持当前位姿"（不会乱动）。偶发正常；频繁出现说明输入异常（相机 / 状态），停下检查 |
| 客户端 `[rtc] inference took N steps > --rtc-delay-steps D` | 推理比预期慢，切换点落在衔接段之外；把 D 调大到 N |
| 回复里 `rtc.reason = unknown chunk_id` | 服务器重启过或对应 chunk 已被覆盖；新 episode 第一次请求不带 rtc，属正常 |
| `ActionCodec2 needs its Python 3.12 env` | 没跑 `setup_deploy.sh`（或失败），重跑；需要 uv 和 g++ |
| `no checkpoint for <rep>` | 没下载 checkpoint：`bash asat/fetch_checkpoints.sh <rep>`（HF 访问不了时用 `--gh` 或从 tams02 拷贝） |
| `No policy server on 127.0.0.1:9555` | 终端 1 的服务器没起来 / 端口不对 / 隧道没开 |
| 端口被占用 | 换端口（服务器和客户端的 `POLICY_PORT` 一致） |
| 相机超时、力超限、REJECTED | 他们原有的安全机制，见 `robot_control/DEPLOYMENT.md` |

## 10. 已知问题与注意

- **FM 的 RTC 基本无效**：两个 FM 模型接近确定性，ΠGDM 改变不了输出；它们 naive 的跳变本来就只有 1–3 mm。是否改方案由用户决定，部署时照常跑即可。
- **原版部署的确切执行参数未知**：仓库没记录他们这个条件当初用的 `--exec-steps / --control-hz / --pipeline`；我们按他们同类 10 Hz chunk-16 模型的惯例用 `--control-hz 10 --exec-steps 8`。若用户拿到原始命令，以原始为准。
- AR 模型推理 0.1–0.25 s（KV cache 已开，序列短，主要是每 token 的 GPU 调度开销），同步执行时每个 chunk 之间机器人会停顿这么久。
- RTC 对 ASAT 精确的前提是切换步是偶数（落在节点上）；奇数时是最小二乘近似（离线误差 0.04 mm 量级，可忽略）。
- checkpoint 公开放在 HF `DiscreteRTC/dRTC/fanuc/`；GitHub Release `asat-haptic_with_shade-seed0` 是同一批文件的**草稿**备份（只有仓库写权限账号可见）。

## 11. 文件地图（`policy_learning/asat/`）

| 文件 | 作用 |
|---|---|
| `serve.sh` | 启动推理服务器（部署入口） |
| `policy_server.py` / `policy_runtime.py` | 服务器：他们的 server 主循环 + 我们的 runtime（按 checkpoint 表示建模型、chunk_id、RTC、解码失败兜底） |
| `token_policy.py` | 模型：离散 AR 头（KV cache、前缀固定、语法约束）、ASAT FM、RAW FM 的 RTC 采样 |
| `token_codecs.py` | 8 种表示的解码器（BIN / BEAST / ASAT / FAST / ActionCodec2 / OAT / 样条控制点） |
| `rtc.py` | RTC：ASAT 细分重拟合、BEAST 平移、原版 RTC 软掩码权重、ΠGDM 积分 |
| `acodec2_worker.py` | ActionCodec2 解码 / 语法子进程（在 `.venv-ac2` 里跑） |
| `setup_deploy.sh` / `fetch_checkpoints.sh` | 一次性准备 / 下载 checkpoint |
| `deploy_selftest.py` | 部署自检 |
| `artifacts/haptic_with_shade/` | 拟合好的表示文件（tokenizer、样条矩阵、OAT TorchScript 解码器等） |
| `vendor/fast`, `vendor/actioncodec2` | 官方 FAST 处理器、ActionCodec2 源码（原样，含许可证） |
| `DEPLOY.md` | 命令速查 |
| 训练相关（部署用不到） | `chunks.py`、`build_*.py`、`build_pairs.py`、`pairs_data.py`、`train_token_policy.py`、`train.sh`、`launch_all.sh`、`make_configs.py`、`configs/`、`eval_offline.py`、`rtc_selftest.py`、`oat/`、`oat_train.sh`、`export_oat_decoder.py`、`release_checkpoints.py`、`make_spline_mats.py` |

训练机信息（如需回溯）：tams02，`/scratch/wangpc/BSplineEncoder/third_party/ref_code/haptic-policy-learning/policy_learning/`，
训练输出 `runs/asat_policies/haptic_with_shade/<rep>/seed0/`，离线评估结果在各目录 `eval_offline_ckpt_final.json`。
