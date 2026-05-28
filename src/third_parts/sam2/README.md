# Vendored SAM2 Code

This directory contains a vendored copy of [Meta SAM2](https://github.com/facebookresearch/sam2),
used for full-video mask propagation from clip-level predictions.

## Source

- Upstream: https://github.com/facebookresearch/sam2
- License: Apache 2.0 (see [LICENSE](LICENSE))

## Modifications

The `__init__.py` adds a `sys.modules.setdefault("sam2", ...)` adapter that
registers the vendored `third_parts.sam2` package under the top-level name `sam2`.
This allows configs and code that reference `sam2.*` to resolve correctly when
the package is installed as a vendored dependency rather than as a standalone
`sam2` package.

Hydra-based configs in `sam2_configs/` are registered via
`hydra.core.global_hydra.GlobalHydra.instance().initialize_config_module()`.

## Connected Components CUDA Code

`csrc/connected_components.cu` is adapted from the cctorch project
(https://github.com/pytorch/extension-cpp), licensed under BSD 3-Clause.
See [csrc/LICENSE_cctorch](csrc/LICENSE_cctorch).
