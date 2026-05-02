from __future__ import annotations

from third_parts.sam2.build_sam import _rewrite_target_prefixes


def test_rewrite_target_prefixes_maps_modelscope_sam2_targets_to_vendor_package() -> None:
    payload = {
        "model": {
            "_target_": "sam2.modeling.sam2_base.SAM2Base",
            "neck": {"_target_": "sam2.modeling.backbones.image_encoder.FpnNeck"},
            "unchanged": {"_target_": "third_parts.sam2.modeling.memory_attention.MemoryAttention"},
        }
    }

    rewritten = _rewrite_target_prefixes(payload)

    assert rewritten["model"]["_target_"] == "third_parts.sam2.modeling.sam2_base.SAM2Base"
    assert rewritten["model"]["neck"]["_target_"] == "third_parts.sam2.modeling.backbones.image_encoder.FpnNeck"
    assert rewritten["model"]["unchanged"]["_target_"] == "third_parts.sam2.modeling.memory_attention.MemoryAttention"
