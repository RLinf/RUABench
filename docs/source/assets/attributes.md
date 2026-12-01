# 外观属性与历史证据适用范围

外形、纹理和颜色分别记录，尺寸变化需要同步物理与功能标注。共享包的参数使用方见[功能标注](annotations.md)，当前选择入口是任务单文件 `variants`，不存在通用“一次选好所有任务属性”的现行命令。

2026-10-19旧交付覆盖21任务、105个seed-0形状组，其中50组为修复后批准，55组仅为“未见明显问题”的暂定意见。这不是3375种外观或全部种子验收。历史105段录像映射、原JSON、配置哈希、用户选择和runtime-integration字段保留在PR本轮迁移审计的 `before-docs/source/development/shared-task-attributes-review.json` 及Git历史 `c62830af2` 中；它不是当前注册表或运行输入。

```{warning}
历史D-COOL-01/02/03录像依赖未提交的recorder hooks：允许持盖接触边缘，指尖力高于0.1 N时将张开的夹爪抬升20 mm，并以盖根高0.884 m、释放、低接触和低速约束完成。通用runner不会安装这些逻辑；历史YAML不能据此证明当前原生成功。原Task 7 / shape 5选择的是较早的象牙拉丝托盘成功录像，后来的白色粉末涂层失败不能替换它。
```

旧 `scripts.select_task_attributes`、`scripts.check_task_attributes` 和独立 `task_attributes_shape_N.yaml` 已退役，没有认证旧组合矩阵的现行替代命令。现有资产索引检查只能验证其自身契约，不能继承旧录像的验收结论。重放须取得原源码、配置、资产、环境和证据包；原报告没有可确认的公共媒体下载地址。
