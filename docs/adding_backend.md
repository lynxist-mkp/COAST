# 添加后端

后端在 `configs/backend/<name>.yaml` 中声明，并在 `coast.segmentation.Segmenter` 协议之下实现。

后端特定的模型路径请放在 `${model_root}` 模板或本地配置中。不要提交机器上的绝对路径。

第一个需要完成的生产后端应该是 `sa2va`，然后依次是 `mllm-sam2`、`lisa`、`referdino` 和 `sam3lite`。
