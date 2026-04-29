# 添加数据集

在 `configs/dataset/<name>.yaml` 下添加一个 YAML 文件。

必需字段：

- `name`
- `family`
- `supported_splits`
- `split_aliases`
- `expression_templates`
- `frame_templates`
- `annotation_templates`
- `gt_policy`

所有加载器都会规范化为：

```text
dataset/video/exp_id
```

并返回 `coast.datasets.SampleEntry`。
