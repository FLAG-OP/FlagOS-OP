# 910C 回归环境（issue #41）

| 项 | 值 |
|---|---|
| 仓库提交 | e4fba6496dc985e219ed8d1aae9b750338cfef7f (main) |
| profile | ascend910（npu:0, Ascend910_9382, CANN 9.0.0） |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0 |
| python | 3.11.15 |
| vllm | 0.20.2（editable /vllm-workspace/vllm） |
| flag_gems | 5.3.5 |
| CANN | 9.0.0 |
| 命令 | `python3 ops/test_packaging.py`（仓库根目录） |
| 退出码 | 0（PACKAGING ALL GREEN） |
| 设备 | npu-smi: Ascend910_9382 ×16, 用卡 0 |
