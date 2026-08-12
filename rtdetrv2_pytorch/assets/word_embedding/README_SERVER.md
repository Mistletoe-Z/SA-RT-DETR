# RemoteCLIP 31-class semantic assets

Upload `remoteclip_prototypes_31_tensor.pth` and `remoteclip_prompts_31.json`. The optional `remoteclip_prototypes_31.pth` contains validation metadata.

The tensor row index is exactly the COCO category ID (`0..30`) in `instances_train.json`; row 30 is FSC.

```python
import torch

prototypes = torch.load(
    "remoteclip_prototypes_31_tensor.pth",
    map_location="cpu",
    weights_only=True,
)
assert prototypes.shape == (31, 512)
assert prototypes.dtype == torch.float32
assert torch.isfinite(prototypes).all()
assert torch.allclose(prototypes.norm(dim=-1), torch.ones(31), atol=1e-5)
```

Register the tensor as a model buffer. Keep it frozen in the first experiment; the decoder-side projection from dimension 256 to 512 remains trainable.

Each prompt embedding is L2-normalized. Name prompts and visual prompts are averaged and normalized separately. The final class prototype is `L2_normalize(0.35 * name_centroid + 0.65 * visual_centroid)`.

The prompts retain the useful human-observed overhead characteristics and add standard names, aliases, and remote-sensing phrasing. RemoteCLIP encoding is completed offline, so the training server does not need RemoteCLIP or internet access.
