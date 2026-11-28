"""Automated unit & integration tests across all 6 stages of QMA-Net."""

import unittest
import numpy as np
import torch

from src.stage01_preprocessing import PreprocessingConfig, apply_n4_bias_correction, cranial_otsu_crop, build_transforms
from src.stage02_dual_encoder import HaarDWT2D, DualStreamEncoder
from src.stage03_pqc_qnn import BoundedAngleProjection, DualAxisPQCLayer
from src.stage04_qgfr_head import QGFRHeadConfig, QMANet
from src.stage05_training_eval import LabelSmoothedCrossEntropy, evaluate_classification_metrics, paired_significance
from src.stage06_noise_explainability import AblationQMANet, GradCAMPlusPlus, evaluate_noise_sweep, state_crystallization_report


class TestQMANetPipeline(unittest.TestCase):
    def test_stage01_preprocessing_shape(self) -> None:
        cfg = PreprocessingConfig()
        yy, xx = np.ogrid[:128, :128]
        img = np.where((xx - 64) ** 2 + (yy - 64) ** 2 <= 40 ** 2, 200.0, 0.0).astype(np.float32)
        corr = apply_n4_bias_correction(img)
        pil_crop = cranial_otsu_crop(corr, target_size=cfg.image_size)
        tensor = build_transforms(cfg, is_train=False)(pil_crop)
        self.assertEqual(tuple(tensor.shape), (3, 160, 160))

    def test_stage02_haar_parseval_and_shapes(self) -> None:
        dwt = HaarDWT2D(in_channels=3)
        x = torch.randn(2, 3, 160, 160)
        ll, hf = dwt(x)
        self.assertEqual(tuple(ll.shape), (2, 3, 80, 80))
        self.assertEqual(tuple(hf.shape), (2, 9, 80, 80))
        torch.testing.assert_close((x ** 2).sum(), (ll ** 2).sum() + (hf ** 2).sum(), rtol=1e-5, atol=1e-2)

        enc = DualStreamEncoder().eval()
        h_sp, h_wv = enc(x)
        self.assertEqual(tuple(h_sp.shape), (2, 64))
        self.assertEqual(tuple(h_wv.shape), (2, 32))

    def test_stage03_pqc_36_params_and_bounds(self) -> None:
        proj = BoundedAngleProjection()
        h_sp = torch.randn(3, 64) * 10.0
        h_wv = torch.randn(3, 32) * 10.0
        q_sp, q_wv = proj(h_sp, h_wv)
        self.assertLessEqual(float(q_sp.detach().abs().max()), float(np.pi / 2.0) + 1e-6)
        self.assertLessEqual(float(q_wv.detach().abs().max()), float(np.pi / 2.0) + 1e-6)

        pqc = DualAxisPQCLayer(n_qubits=6)
        self.assertEqual(sum(p.numel() for p in pqc.parameters()), 36)
        obs = pqc(q_sp, q_wv)
        self.assertEqual(tuple(obs.shape), (3, 12))
        self.assertLessEqual(float(obs.detach().abs().max()), 1.0 + 1e-5)

    def test_stage04_qma_net_audit_and_backward(self) -> None:
        model = QMANet(QGFRHeadConfig(num_classes=4))
        audit = model.parameter_audit()
        self.assertEqual(audit["quantum"], 36)
        self.assertEqual(audit["pq_bn"], 24)
        self.assertEqual(audit["qgfr"], 832)
        self.assertEqual(audit["classifier"], 308)
        self.assertEqual(audit["frozen"], 147968)

        x = torch.randn(2, 3, 160, 160)
        y = torch.tensor([0, 2], dtype=torch.long)
        logits = model(x)
        loss = LabelSmoothedCrossEntropy(0.05)(logits, y)
        loss.backward()
        self.assertIsNotNone(model.pqc.theta_3.grad)
        self.assertEqual(tuple(logits.shape), (2, 4))

    def test_stage05_metrics_and_significance(self) -> None:
        y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        probs = np.eye(4)[y] * 0.9 + 0.025
        m = evaluate_classification_metrics(y, probs)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertGreaterEqual(m["macro_auroc"], 0.99)

        sig = paired_significance(np.full(20, 0.9875), np.full(20, 0.95) + np.linspace(-0.002, 0.002, 20))
        self.assertLess(sig["t_p"], 0.001)

    def test_stage06_noise_gradcam_and_ablations(self) -> None:
        model = QMANet(QGFRHeadConfig()).eval()
        q_sp = torch.zeros(2, 6)
        q_wv = torch.zeros(2, 6)
        drifts = evaluate_noise_sweep(model.pqc, q_sp, q_wv, noise_levels=(0.0, 0.05))
        self.assertAlmostEqual(float(drifts[0.0]), 0.0, places=5)
        self.assertLessEqual(float(drifts[0.05]), 1.0)

        dyn = state_crystallization_report(np.full(64, 1.0 / 64.0))
        self.assertAlmostEqual(dyn["acs"], 4.0 / 64.0, places=5)
        self.assertAlmostEqual(dyn["entropy_nats"], float(np.log(64.0)), places=4)

        cam = GradCAMPlusPlus(model)
        saliency = cam.generate(torch.randn(1, 3, 160, 160))
        cam.close()
        self.assertEqual(tuple(saliency.shape), (1, 1, 160, 160))

        for var in ("wo_qgfr", "wo_dual_axis", "wo_dwt", "wo_pqc"):
            ab = AblationQMANet(variant=var).eval()
            out = ab(torch.randn(2, 3, 160, 160))
            self.assertEqual(tuple(out.shape), (2, 4))


if __name__ == "__main__":
    unittest.main()
