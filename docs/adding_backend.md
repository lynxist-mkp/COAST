# Adding A Backend

Backends are declared in `configs/backend/<name>.yaml` and implemented behind
the `coast.segmentation.Segmenter` protocol.

Keep backend-specific model paths in `${model_root}` templates or local config.
Do not commit machine absolute paths.

The first production backend to complete should be `sa2va`, followed by
`mllm-sam2`, `lisa`, `referdino`, and `sam3lite`.
