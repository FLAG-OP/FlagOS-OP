# 应用层按交付目标选择最小消费者或真实引擎，见 docs/testing.md#framework。
# C1 可参考 ops/spmm/test/framework_level.py，实现同输入的基线/注入对拍。
# C2 使用真实引擎。vLLM 可复用 tests/framework_level/_harness.py。
from __future__ import annotations


def run(profile):
    # <TODO: 组装注入环境>
    #   A1: sitecustomize 桥 + FLAGGEMS 黑名单
    #   A2/B: VLLM_FL_PLUGIN_MODULES=<本模块> + VLLM_FL_PER_OP 钉选
    # 然后调用 harness 的基线/插件双跑，断言:
    #   1) 目标业务阶段调用计数 > 0（按进程与阶段分开记录）
    #   2) 输出比对（恒等实现→前缀全等；自定义数值→前 2 token 一致率）
    #   3) 黄金回归
    raise NotImplementedError("请完成 framework 层注册、实际消费和结果断言后再运行三层验收")
