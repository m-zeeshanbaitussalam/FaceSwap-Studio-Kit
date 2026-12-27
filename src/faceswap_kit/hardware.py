"""Hardware capability probe and FaceSwap CLI command planner."""
import os
import platform
import shutil
import subprocess


def detect_hardware() -> dict:
    info = {
        "os": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_threads": os.cpu_count() or 1,
        "gpu_vendor": "none",
        "gpu_name": "CPU / Integrated",
        "vram_gb": 0.0,
    }

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip().splitlines()
            if out:
                name, mem_mb = [p.strip() for p in out[0].split(",", 1)]
                info["gpu_vendor"] = "nvidia"
                info["gpu_name"] = name
                info["vram_gb"] = round(float(mem_mb) / 1024.0, 2)
                return info
        except Exception:
            pass

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        info["gpu_vendor"] = "apple-silicon"
        info["gpu_name"] = "Apple Silicon (Metal)"
        info["vram_gb"] = 8.0
    return info


def recommend_profile(hw: dict) -> dict:
    vendor = hw["gpu_vendor"]
    vram = float(hw.get("vram_gb", 0.0))

    if vendor == "nvidia":
        if vram >= 12.0:
            return dict(backend="nvidia", model="phaze-a", batch_size=32, note="12GB+ VRAM handles high-res Phaze-A cleanly.")
        if vram >= 8.0:
            return dict(backend="nvidia", model="dfl-h128", batch_size=16, note="8GB VRAM fits DFL-H128 / balanced Phaze-A.")
        if vram >= 4.0:
            return dict(backend="nvidia", model="lightweight", batch_size=8, note="4-6GB VRAM: use lightweight or original model.")
        return dict(backend="nvidia", model="lightweight", batch_size=4, note="Low VRAM GPU: reduce batch size and resolution.")
    if vendor == "apple-silicon":
        return dict(backend="apple-silicon", model="lightweight", batch_size=8, note="Use Apple Silicon requirements and keep batch size modest.")
    return dict(
        backend="cpu",
        model="lightweight",
        batch_size=4,
        note="No dedicated NVIDIA/Metal GPU detected — use Google Colab/RunPod/Kaggle GPU for training.",
    )


def build_commands(src_a: str, src_b: str, model_dir: str, work_dir: str, profile: dict) -> dict:
    ext_a = f"{work_dir}/faces_a"
    ext_b = f"{work_dir}/faces_b"
    out_dir = f"{work_dir}/output"
    return {
        "extract_a": f'python faceswap.py extract -i "{src_a}" -o "{ext_a}" -D s3fd -A fan -M extended',
        "extract_b": f'python faceswap.py extract -i "{src_b}" -o "{ext_b}" -D s3fd -A fan -M extended',
        "train": (
            f'python faceswap.py train -A "{ext_a}" -B "{ext_b}" '
            f'-m "{model_dir}" -t {profile["model"]} -bs {profile["batch_size"]} -p'
        ),
        "convert": f'python faceswap.py convert -i "{src_a}" -o "{out_dir}" -m "{model_dir}" -M extended -c avg-color',
    }
