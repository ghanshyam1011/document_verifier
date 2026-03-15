"""
Real-ESRGAN super resolution wrapper.
Improves OCR on low-res or blurry ID card images. Graceful fallback if not installed.
"""

import os


def run_super_resolution(img, weights_path=None, weights_dir=None):
    """
    Run Real-ESRGAN 2x/4x upscale on image.
    img: BGR numpy array (OpenCV).
    weights_path: full path to .pth file, or None to auto-detect.
    weights_dir: directory to look for weights (default: script dir, then models/).
    Returns: upscaled BGR image, or original img if SR skipped/failed.
    """
    if weights_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(os.path.dirname(script_dir))
        search_dirs = [script_dir, root]
        if weights_dir:
            search_dirs.insert(0, weights_dir)
        models_dir = os.path.join(root, "models")
        if models_dir not in search_dirs:
            search_dirs.append(models_dir)
        for d in search_dirs:
            for name in ["RealESRGAN_x2plus.pth", "RealESRGAN_x4plus.pth", "RealESRGAN_x2.pth"]:
                candidate = os.path.join(d, name)
                if os.path.exists(candidate):
                    weights_path = candidate
                    break
            if weights_path:
                break

    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        import torch
        import cv2
    except ImportError:
        return img

    if not weights_path or not os.path.exists(weights_path):
        return img

    scale = 4 if "x4" in os.path.basename(weights_path) else 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model_arch = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=scale
        )
        upsampler = RealESRGANer(
            scale=scale,
            model_path=weights_path,
            model=model_arch,
            tile=400,
            tile_pad=10,
            pre_pad=0,
            half=False,
            device=device,
        )
        sr_img, _ = upsampler.enhance(img, outscale=scale)
        return sr_img
    except Exception:
        return img
