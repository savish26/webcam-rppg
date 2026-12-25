"""Only two audited, pinned PURE releases. No training, model zoo or fallback."""

import hashlib
import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import yaml

from benchmark.setup_toolbox import HERE, REVISION, TOOLBOX, git

MANIFEST = HERE / "configs/checkpoint_manifest.json"
MODELS = HERE / "models"
ALLOWED = {
    "EfficientPhys": ("PURE_EfficientPhys.pth", "EfficientPhys", "EFFICIENTPHYS"),
    "TS-CAN": ("PURE_TSCAN.pth", "TS_CAN", "TSCAN_BASIC"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(entry):
    name = entry["name"]
    if (
        name not in ALLOWED
        or entry.get("training_dataset") != "PURE"
        or entry.get("validation_dataset") != "PURE"
    ):
        raise ValueError("Unverified or disallowed training provenance")
    filename, source, tag = ALLOWED[name]
    required = dict(
        filename=filename,
        repo_commit=REVISION,
        chunk=180,
        frame_depth=10,
        reconstruction="cumsum",
        output="DiffNormalized",
        input_size=72,
        source_url=f"https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/{REVISION}/final_model_release/{filename}",
        model_source=f"neural_methods/model/{source}.py",
        training_config=f"configs/train_configs/PURE_PURE_UBFC-rPPG_{tag}.yaml",
        inference_config=f"configs/infer_configs/PURE_UBFC-rPPG_{tag}.yaml",
    )
    if any(entry.get(k) != v for k, v in required.items()):
        raise ValueError("Checkpoint or preprocessing not allowlisted")
    if git("rev-parse", "HEAD") != REVISION:
        raise ValueError("Unexpected Toolbox revision")
    for key in ("training_config", "inference_config", "model_source"):
        rel = entry[key]
        data = (TOOLBOX / rel).read_bytes().replace(b"\r\n", b"\n")
        check_blob(rel, data)
    train, infer = (
        yaml.safe_load((TOOLBOX / entry[k]).read_text(encoding="utf-8"))
        for k in ("training_config", "inference_config")
    )
    config = infer["TEST"]["DATA"]["PREPROCESS"]
    if (
        any(train[k]["DATA"]["DATASET"] != "PURE" for k in ("TRAIN", "VALID"))
        or infer["INFERENCE"]["MODEL_PATH"] != "./final_model_release/" + filename
        or config["DATA_TYPE"] != entry["input_channels"]
        or config["LABEL_TYPE"] != entry["output"]
        or config["CHUNK_LENGTH"] != entry["chunk"]
        or config["RESIZE"] != {"H": 72, "W": 72}
        or config["CROP_FACE"]["LARGE_BOX_COEF"] != 1.5
        or hashlib.sha256(data).hexdigest() != entry["source_sha256"]
    ):
        raise ValueError("Toolbox provenance mismatch")
    path = MODELS / filename
    weights = path.read_bytes()
    check_blob("final_model_release/" + filename, weights)
    if hashlib.sha256(weights).hexdigest() != entry["sha256"] or len(weights) != entry["bytes"]:
        raise ValueError("Checkpoint digest mismatch")
    return path


def check_blob(rel, data):
    # Compare even the allowlist against the immutable, upstream Git tree.
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != git("rev-parse", f"{REVISION}:{rel}"):
        raise ValueError(f"File differs from the pinned release: {rel}")


def skipped_models(available):
    names = [*ALLOWED, "PhysNet", "RhythmMamba"]
    return [f"SKIP {m} (no allowlisted checkpoint available)" for m in names if m not in available]


def allowlist():
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    candidates = {}
    for e in entries:
        name = e["name"]
        if name not in ALLOWED or name in candidates:
            raise ValueError("Unexpected allowlist")
        candidates[name] = e
    available = {}
    for name in ALLOWED:
        if name in candidates:
            e = candidates[name]
            validate(e)
            available[name] = e
    for msg in skipped_models(available):
        logging.getLogger(__name__).info(msg)
    if not available:
        raise RuntimeError("STOP for Architect review: empty checkpoint allowlist")
    return available


def chunks(n, size):
    if n < size:
        raise ValueError("Window shorter than native chunk")
    for i in range(0, n, size):
        start = min(i, n - size)
        yield slice(start, start + size), i - start


def join_raw(n, size, forward):
    parts = []
    for s, overlap in chunks(n, size):
        result = np.asarray(forward(s)).reshape(-1)
        if len(result) != size or not np.isfinite(result).all():
            raise ValueError("Invalid native output")
        parts.append(result[overlap:])
    return np.concatenate(parts)


def prepare(name, crops):
    """Toolbox channel order. Fit input statistics once to the independent window."""
    if name not in ("EfficientPhys", "TS-CAN"):
        raise ValueError("Unknown model")
    # The caller may reuse the same float32 crops across multiple model runs.
    rgb = np.array(crops, dtype=np.float32, copy=True)
    if name == "TS-CAN":
        # Compute differences from the unmodified input. Leave the padded frame
        # out of the window statistics, just as in the Toolbox reference.
        motion = np.empty_like(rgb)
        delta = motion[:-1]
        np.subtract(rgb[1:], rgb[:-1], out=delta)
        denominator = rgb[1:] + rgb[:-1]
        denominator += 1e-7
        delta /= denominator
        del denominator
        delta /= max(float(delta.std()), 1e-7)
        motion[-1] = 0

    scale = max(float(rgb.std()), 1e-7)
    rgb -= rgb.mean()
    rgb /= scale
    if name == "EfficientPhys":
        return rgb
    return np.concatenate((motion, rgb), axis=-1)


class Predictor:
    def __init__(self, entry, device):
        import torch

        path = validate(entry)
        self.name = entry["name"]
        self.device = device
        self.chunk = entry["chunk"]
        spec = importlib.util.spec_from_file_location(
            "official_model", TOOLBOX / entry["model_source"]
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls = getattr(module, "TSCAN" if self.name == "TS-CAN" else "EfficientPhys")
        net = cls(frame_depth=entry["frame_depth"], img_size=entry["input_size"])
        params = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict({k.removeprefix("module."): v for k, v in params.items()}, strict=True)
        self.net = net.eval().to(device)

    def tensor(self, crops):
        import torch

        x = prepare(self.name, crops)
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device)

    def infer(self, x):
        import torch

        def forward(s):
            z = x[s]
            if self.name == "EfficientPhys":
                z = torch.cat([z, z[-1:]], dim=0)
            return self.net(z).flatten().cpu().numpy()

        with torch.inference_mode():
            return join_raw(len(x), self.chunk, forward)

    def raw(self, crops):
        return self.infer(self.tensor(crops))
