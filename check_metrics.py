"""Check PSNR, SSIM and LPIPS on inputs with known answers.

    python check_metrics.py
"""
import torch

from training_utils import Evaluator


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = Evaluator(device)
    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64, device=device)
    noise = torch.randn_like(x)
    slight, heavy = (x + 0.02 * noise).clamp(0, 1), (x + 0.3 * noise).clamp(0, 1)

    def flat(v):
        return torch.full_like(x, v)

    def psnr(a, b):
        return float(ev.psnr(a, b))

    def ssim(a, b):
        return float(ev.ssim(a, b, as_loss=False).mean())

    def lpips(a, b):
        return float(ev.lpips(a, b, as_loss=False).mean())

    class Identity(torch.nn.Module):
        def forward(self, t):
            return t

    same, _ = ev.run(Identity(), [{"low": x, "high": x, "name": ["x"]}])
    c1 = 0.01 ** 2
    checks = [  # label, measured, expected, tolerance
        ("PSNR, error 0.1 -> 20 dB", psnr(flat(.3), flat(.4)), 20.0, 1e-3),
        ("PSNR, error 0.5 -> 6.0206 dB", psnr(flat(.2), flat(.7)), 6.0206, 1e-3),
        ("PSNR, identical (Evaluator)", same["psnr"], float("inf"), 0),
        ("SSIM, identical", ssim(x, x), 1.0, 1e-4),
        ("SSIM, flat 0.2 vs 0.4", ssim(flat(.2), flat(.4)), (0.16 + c1) / (0.20 + c1), 1e-3),
        ("LPIPS, identical", lpips(x, x), 0.0, 1e-6),
    ]
    failed = []
    for label, got, want, tol in checks:
        ok = got == want or abs(got - want) <= tol
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {got:.6f} (expected {want:.6f})")
        failed += [] if ok else [label]
    near, far = lpips(x, slight), lpips(x, heavy)
    ok = 0 < near < far
    print(f"[{'PASS' if ok else 'FAIL'}] LPIPS grows with noise: {near:.4f} < {far:.4f}")
    if failed or not ok:
        raise SystemExit("METRIC CHECK FAILED")
    print("METRIC CHECK PASSED")


if __name__ == "__main__":
    main()
