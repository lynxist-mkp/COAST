# Adding A Dataset

Add a YAML file under `configs/dataset/<name>.yaml`.

Required fields:

- `name`
- `family`
- `supported_splits`
- `split_aliases`
- `expression_templates`
- `frame_templates`
- `annotation_templates`
- `gt_policy`

All loaders normalize to:

```text
dataset/video/exp_id
```

and return `coast.datasets.SampleEntry`.
