# 算子交付任务跟踪

快照日期 2026-12-15。总表仅链接主要实现 PR，本页保留辅助 PR、原始任务和已有算子的后续工作。开放状态不代表验收通过。

| 任务 | 类型 | 算子 | 平台 | 当前主线状态 | 作用 |
|---|---|---|---|---|---|
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten._local_scalar_dense` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.clone` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.detach` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.detach_` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.empty_like` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.empty_strided` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.item` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.result_type` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#34](https://github.com/FLAG-OP/FlagOS-OP/pull/34) | PR | `aten.type_as` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#35](https://github.com/FLAG-OP/FlagOS-OP/pull/35) | PR | `aten.matmul` | 昆仑芯 P800 | 待合入或待补证据 | P800 matmul 原始 PR，由 #82 整合 |
| [#40](https://github.com/FLAG-OP/FlagOS-OP/issues/40) | Issue | `aten.embedding` | 寒武纪 MLU590 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#48](https://github.com/FLAG-OP/FlagOS-OP/pull/48) | PR | `aten.embedding` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#48](https://github.com/FLAG-OP/FlagOS-OP/pull/48) | PR | `aten._scaled_dot_product_attention_math` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#49](https://github.com/FLAG-OP/FlagOS-OP/pull/49) | PR | `aten.sigmoid` | 昆仑芯 P800 | 待合入或待补证据 | 平台实现或核验 |
| [#52](https://github.com/FLAG-OP/FlagOS-OP/pull/52) | PR | `aten._scaled_dot_product_attention_math` | 寒武纪 MLU590 | 待合入或待补证据 | 平台实现或核验 |
| [#53](https://github.com/FLAG-OP/FlagOS-OP/pull/53) | PR | `aten.matmul` | 寒武纪 MLU590 | 待合入或待补证据 | MLU matmul 原始 PR，由 #82 整合 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.linear` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.layer_norm` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.native_layer_norm` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.gelu` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.matmul` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten.softmax` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#55](https://github.com/FLAG-OP/FlagOS-OP/issues/55) | Issue | `aten._softmax` | 真武 810E | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#56](https://github.com/FLAG-OP/FlagOS-OP/issues/56) | Issue | `aten._efficient_attention_forward` | 真武 810E | 待合入或待补证据 | 需求与验收跟踪 |
| [#58](https://github.com/FLAG-OP/FlagOS-OP/pull/58) | PR | `aten.matmul` | 壁仞 166M | 待合入或待补证据 | 壁仞 matmul 原始 PR，由 #82 整合 |
| [#62](https://github.com/FLAG-OP/FlagOS-OP/pull/62) | PR | `aten.scatter_` | 昆仑芯 P800 | 待合入或待补证据 | 平台实现或核验 |
| [#63](https://github.com/FLAG-OP/FlagOS-OP/pull/63) | PR | `aten.scatter_` | 昇腾 910C | 待合入或待补证据 | 平台实现或核验 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten.linear` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten.layer_norm` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten.native_layer_norm` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten.gelu` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten.softmax` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#64](https://github.com/FLAG-OP/FlagOS-OP/issues/64) | Issue | `aten._softmax` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 需求与验收跟踪 |
| [#65](https://github.com/FLAG-OP/FlagOS-OP/issues/65) | Issue | `aten._efficient_attention_forward` | 昆仑芯 P800 | 待合入或待补证据 | 需求与验收跟踪 |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten.linear` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten.layer_norm` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten.native_layer_norm` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten.gelu` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten.softmax` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#68](https://github.com/FLAG-OP/FlagOS-OP/pull/68) | PR | `aten._softmax` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | P800 六入口主实现 PR |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten._local_scalar_dense` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.detach` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.detach_` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.empty_like` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.empty_strided` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.item` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.result_type` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#76](https://github.com/FLAG-OP/FlagOS-OP/pull/76) | PR | `aten.scatter_` | 真武 810E | 待合入或待补证据 | 平台实现或核验 |
| [#77](https://github.com/FLAG-OP/FlagOS-OP/pull/77) | PR | `aten.gelu` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | GELU 历史实现与证据，迁移至 #68 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.softmax` | 昇腾 910C | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.softmax` | 真武 810E | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.softmax` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.softmax` | 寒武纪 MLU590 | 待合入或待补证据 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.softmax` | 壁仞 166M | 待合入或待补证据 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.layer_norm` | 昇腾 910C | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.layer_norm` | 真武 810E | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.layer_norm` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.layer_norm` | 寒武纪 MLU590 | 待合入或待补证据 | 平台实现或核验 |
| [#79](https://github.com/FLAG-OP/FlagOS-OP/pull/79) | PR | `aten.layer_norm` | 壁仞 166M | 待合入或待补证据 | 平台实现或核验 |
| [#82](https://github.com/FLAG-OP/FlagOS-OP/pull/82) | PR | `aten.matmul` | 昇腾 910C | 已有平台交付，跟踪后续修改 | matmul 五平台实现整合主 PR |
| [#82](https://github.com/FLAG-OP/FlagOS-OP/pull/82) | PR | `aten.matmul` | 真武 810E | 已有平台交付，跟踪后续修改 | matmul 五平台实现整合主 PR |
| [#82](https://github.com/FLAG-OP/FlagOS-OP/pull/82) | PR | `aten.matmul` | 昆仑芯 P800 | 待合入或待补证据 | matmul 五平台实现整合主 PR |
| [#82](https://github.com/FLAG-OP/FlagOS-OP/pull/82) | PR | `aten.matmul` | 寒武纪 MLU590 | 待合入或待补证据 | matmul 五平台实现整合主 PR |
| [#82](https://github.com/FLAG-OP/FlagOS-OP/pull/82) | PR | `aten.matmul` | 壁仞 166M | 待合入或待补证据 | matmul 五平台实现整合主 PR |
| [#84](https://github.com/FLAG-OP/FlagOS-OP/pull/84) | PR | `aten.gelu` | 昆仑芯 P800 | 已有平台交付，跟踪后续修改 | GELU 证据迁移辅助 PR |

公共整理任务 [#50](https://github.com/FLAG-OP/FlagOS-OP/issues/50) 与 [#71](https://github.com/FLAG-OP/FlagOS-OP/pull/71) 不分摊到所有算子。
