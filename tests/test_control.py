import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import QwenImageTransformer2DModel
from peft import LoraConfig

from caupano.backbone.circular import install_circular_padding
from caupano.control.attention import project_regions
from caupano.control.data import compile_objects
from caupano.control.distributed import micro_indices
from caupano.control.model import (
    IMAGE,
    TEXT,
    FullStateContext,
    TrainingProcessor,
    freeze_base,
)
from caupano.control.region_loss import object_region_loss, region_weights
from caupano.control.train import cube_velocity_loss, yaw_velocity_loss
from caupano.geometry.losses import panorama_loss


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_projection_wraps_seam_and_keeps_same_name_instances(self):
        objects = [
            dict(id=str(i), name="chair", center_local_m=[0.0, 0.0, depth], size_aabb_local_m=[1.0, 1.0, 1.0])
            for i, depth in enumerate((-3.0, 3.0))
        ]
        support, _ = project_regions(objects, 8, 16, 1)
        grid = support.reshape(8, 18, 2)
        self.assertTrue(torch.equal(grid[:, 0], grid[:, -2]))
        self.assertTrue(torch.equal(grid[:, -1], grid[:, 1]))
        self.assertTrue(grid[:, 1, 0].any() and grid[:, -2, 0].any())
        self.assertFalse((support[:, 0] & support[:, 1]).any())

    def test_instance_weights_and_compile_preserve_geometry(self):
        raw = dict(
            id="fixture",
            objects=[
                dict(
                    instance_id="1",
                    category_id=39,
                    center_valid=True,
                    size_valid=True,
                    center_local_m=[0.0, 0.0, -2.0],
                    size_aabb_local_m=[1.0, 1.0, 1.0],
                )
            ],
        )
        kept, excluded = compile_objects(
            raw, {"1": {"mpcat40index": "39", "raw_category": "vase", "category": "vase"}}, {"39": "objects"}
        )
        self.assertFalse(excluded)
        self.assertEqual(kept[0]["name"], "vase")
        self.assertEqual(kept[0]["center_local_m"], raw["objects"][0]["center_local_m"])
        instance = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
        weights = region_weights(instance, np.ones_like(instance, dtype=bool), [1], (2, 4))
        self.assertEqual(float(weights.mean()), 1.0)
        self.assertFalse(weights[:, 2:].any())
        prediction = torch.ones(1, 1, 1, 2, 4, requires_grad=True)
        region = object_region_loss(prediction, torch.zeros_like(prediction), weights)
        (prediction.square().mean() + 0.25 * region).backward()
        self.assertTrue((prediction.grad[..., 2:] > 0).all())

    def test_query_mask_and_rope(self):
        ctx = FullStateContext(
            [torch.ones(2, 4), torch.ones(1, 4)],
            torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.bool),
            [2, 4],
        )
        ctx.append(torch.ones(1, 3, 4), None)
        allowed = ctx.mask_rows(0, 12, 6)
        self.assertTrue(allowed[3:6, 6:].all())
        self.assertFalse(allowed[:3, 3:6].any() or allowed[10:, 3:6].any())
        self.assertTrue(allowed[7, 3:6].all())
        self.assertFalse(allowed[9, 3:6].any())
        self.assertEqual(ctx.text_rope(torch.arange(6)[:, None])[:, 0].tolist(), [0, 1, 2, 2, 3, 4])

    def test_tiny_qwen_backward_and_frozen_base(self):
        torch.manual_seed(7)
        model = QwenImageTransformer2DModel(
            in_channels=4,
            out_channels=1,
            num_layers=1,
            attention_head_dim=12,
            num_attention_heads=2,
            joint_attention_dim=8,
            axes_dims_rope=(4, 4, 4),
            zero_cond_t=True,
        )
        model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=IMAGE), adapter_name="pano")
        model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=IMAGE + TEXT), adapter_name="control")
        model.set_adapters(["pano", "control"], weights=[0.5, 1.0])
        freeze_base(model)
        model.set_attn_processor({k: TrainingProcessor(v) for k, v in model.attn_processors.items()})
        install_circular_padding(model, 1, "temporary")
        # 2x4 unpadded ERP with two extra columns, followed by two Local tokens.
        ctx = FullStateContext([torch.randn(2, 8)], torch.ones(12, 1, dtype=torch.bool), [1], chunk_size=6)
        text, _ = ctx.append(torch.randn(1, 3, 8), None)
        image = torch.randn(1, 10, 4)
        prediction = model(
            hidden_states=image,
            encoder_hidden_states=text,
            timestep=torch.tensor([0.5]),
            img_shapes=[[(1, 2, 4), (1, 1, 2)]],
            attention_kwargs={"regional_context": ctx},
            return_dict=False,
        )[0]
        self.assertEqual(list(prediction.shape), [1, 10, 4])
        prediction[:, :8].square().mean().backward()
        grads = {name: weight.grad for name, weight in model.named_parameters() if weight.grad is not None}
        self.assertTrue(grads and all(".control." in name for name in grads))
        for target in (".to_v.", ".add_k_proj."):
            self.assertTrue(any(target in name and grad.count_nonzero() for name, grad in grads.items()))

    def test_losses_zero_at_target_and_global_batch_order(self):
        clean, noise = (torch.randn(1, 2, 1, 8, 16) for _ in range(2))
        velocity = noise - clean
        # Sampling separately can leave roundoff from the interpolation.
        for loss in (
            cube_velocity_loss(velocity, noise, clean),
            yaw_velocity_loss(velocity, noise, clean, 60),
        ):
            self.assertTrue(math.isfinite(float(loss)))
            self.assertLess(float(loss), 1e-12)
        args = SimpleNamespace(
            mask_reduction="valid", lambda_cube=0.5, lambda_yaw=0.5, geometry_start_epoch=2
        )
        loss, details = panorama_loss(
            velocity + 1, velocity, torch.ones(1, 1, 8, 16), torch.ones(1), 1, args, noise=noise, clean=clean
        )
        self.assertEqual(float(loss), 1.0)
        self.assertGreater(float(details["cube"]), 0.0)
        self.assertEqual([i for rank in (0, 1) for i in micro_indices(7, 8, rank, 2)], list(range(56, 64)))


if __name__ == "__main__":
    unittest.main()
