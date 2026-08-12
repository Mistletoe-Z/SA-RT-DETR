import tempfile
import unittest
from pathlib import Path
import torch
from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2

ASSET = Path('assets/word_embedding/remoteclip_prototypes_31_tensor.pth')
PROMPTS = Path('assets/word_embedding/remoteclip_prompts_31.json')

class XSemanticDecoderTests(unittest.TestCase):
    def build(self, enabled=False, gate=.01):
        kwargs=dict(num_classes=31, hidden_dim=32, feat_channels=[16,32,64], feat_strides=[8,16,32], num_layers=2, num_queries=10, num_denoising=0, eval_spatial_size=[64,64])
        if enabled: kwargs.update(semantic_classifier_enabled=True, semantic_prototype_path=str(ASSET), semantic_class_names_path=str(PROMPTS), semantic_gate_init=gate)
        return RTDETRTransformerv2(**kwargs)
    def test_disabled_has_no_semantic_parameters(self):
        model=self.build(False); self.assertFalse(any('semantic' in n for n,_ in model.named_parameters()))
    def test_gate_zero_is_exact(self):
        torch.manual_seed(5); base=self.build(False).eval(); torch.manual_seed(7); sem=self.build(True,0.0).eval(); sem.load_state_dict(base.state_dict(),strict=False)
        feats=[torch.rand(1,16,8,8),torch.rand(1,32,4,4),torch.rand(1,64,2,2)]
        with torch.no_grad(): a=base(feats); b=sem(feats)
        self.assertTrue(torch.equal(a['pred_logits'],b['pred_logits'])); self.assertTrue(torch.equal(a['pred_boxes'],b['pred_boxes']))
    def test_semantic_shape_and_gate(self):
        model=self.build(True,.01); self.assertEqual(tuple(model.semantic_prototypes.shape),(31,512)); self.assertTrue(torch.allclose(model.semantic_gate_values(),torch.full((2,),.01),atol=1e-7))
    def test_semantic_projection_does_not_advance_global_rng(self):
        torch.manual_seed(19); self.build(False); base_next=torch.rand(4)
        torch.manual_seed(19); self.build(True); semantic_next=torch.rand(4)
        self.assertTrue(torch.equal(base_next, semantic_next))
    def test_bad_prototype_shape_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'bad.pth'; torch.save(torch.randn(30,512),path)
            with self.assertRaises(ValueError):
                RTDETRTransformerv2(num_classes=31,hidden_dim=32,feat_channels=[16,32,64],semantic_classifier_enabled=True,semantic_prototype_path=str(path))
if __name__=='__main__': unittest.main()
