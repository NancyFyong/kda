# 单卡昇腾 RSI：FlowGRPO CPS 回放

先在一张空闲的 910B 上回答一个小问题：**给定同一条轨迹，哪种 PyTorch 写法能更快地重算 CPS 的均值、log-prob 和反向梯度，同时保持 PPO 裁剪决策？** 不需要加载模型、启动 Ray 或调用模型 API。

这是一个有界的迭代搜索原型。它复用 KDA 的 [校验器](../../src/kda/harness/verify.py) 和[文件锁](../../src/kda/gpu_locks.py)，不走 CUDA launcher、NVML 或 CUPTI。它不会自动生成新算子，也不是隔离的 KDA Judge。只运行自己审查过的候选代码。

## 在仓库根目录运行

**CPU 验证**：只检查全部 7 种非空组合，不计时、不选优。

```bash
PYTHONPATH=src uv run --no-project --python 3.12 --with torch --with numpy \
  python -m examples.ascend_rsi.run --device cpu
PYTHONPATH=src uv run --no-project --python 3.12 --with torch --with numpy --with pytest \
  python -m pytest -q examples/ascend_rsi
```

**910B 搜索**：先激活已有的 CANN、PyTorch 和匹配的 `torch_npu` 环境。确认当前 `python` 就是该环境的解释器。不要用上面的 `--with torch` 覆盖真机版本，也不需要安装整个 KDA。此示例支持从源码导入校验器，未改变 KDA 包的 Python 版本要求。

```bash
npu-smi info
mkdir -p experiments
set -o pipefail
PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" uv run --no-project --python "$(command -v python)" \
  python -m examples.ascend_rsi.run --device npu \
  | tee "experiments/cps-$(date +%Y%m%d-%H%M%S).jsonl"
```

只使用逻辑设备 `npu:0`。同一锁目录下同时启动的第二个 RSI 进程会退出；文件锁不能阻止其他训练进程占卡。没有 NPU 时不回退到 CPU 计时。保留运行时的 `npu-smi info`、CANN 版本和 Git 修订号，便于复测。

## 怎么读结果

- [candidates.py](candidates.py) 有三个开关：`factor` 先合并广播系数，`addcmul` 改写乘加，`late_neg` 把取负移到归约后。每轮只翻转当前最优方案的一个开关，不重复测同一组合。没有未试过的相邻组合就停，不保证全局最优。
- [cps.py](cps.py) 固定参考实现、输入和阈值。检查 FP32 均值、log-prob、对模型输出的梯度、ratio、`clip_ratio=1e-4` 两侧的裁剪标记和输入是否被修改。浮点检查使用 `atol=1e-6`、`rtol=1e-5`、相对 L2 上限 `1e-4`，布尔标记必须完全一致。`incorrect` 不参与计时。
- [run.py](run.py) 对合成形状 `[2, 4096, 128]` 计时，包含 eager 前向及 `grad(logp.sum(), velocity)`，不含造数和校验。预热后，每组 `aba_ms` 分别是当前方案、候选、当前方案各 20 次的同步墙钟均耗时（毫秒）。5 组中至少 4 组比两次当前方案都快至少 3% 才 `promote`，否则 `keep`。该阈值是筛选规则，不是统计置信区间。
- 最终候选必须再与原始实现比较。只有最后一条 `done.selected` 是本轮选择，`[]` 表示保留原实现。未出现 `done` 表示本轮未完成。脚本不会改写训练代码。

## 进入下一轮前

参考公式取自 [verl-omni 的 FlowMatchSDEDiscreteScheduler](https://github.com/verl-project/verl-omni/blob/93f6e4f0229ffc6f2df5f3bc8eec63f0f56dd101/verl_omni/pipelines/schedulers/flow_match_sde.py#L244-L268)。这里只模拟 BF16 轨迹保存和 FP32 actor 回放，不测实际 rollout、随机数消耗、完整 PPO loss 或训练 step。

把结果交给 Agent 时，只让它根据失败或提速证据在 `candidates.py` 中提出一个新改写。保持参考实现、测试和计时规则不变，人工审查后再运行。合成数据上的胜出不代表真实瓶颈：先用真实 trace 验证形状与耗时占比，再比较训练阶段耗时、整步耗时、峰值显存和数值稳定性。
