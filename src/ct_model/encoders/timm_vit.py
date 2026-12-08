"""Any timm Vision Transformer as a SliceEncoder (DALE-CT-2S, DINOv2, ...), chosen by config.

Weights:
  * ``hf_safetensors`` -- a safetensors file in a Hugging Face repo, at a pinned ``revision``, loaded
    into ``timm.create_model(arch, **model_args)``. Loading is strict: every missing or unexpected
    key raises, except those under ``weights.ignore_prefixes``. (The DALE model card's own snippet
    uses ``strict=False``, which would silently leave a random layer in place if a key name differed.)
  * ``local_safetensors`` -- a safetensors file on disk (``weights.filename``), loaded the same strict way;
    its sha256 is recorded, since a local file has no commit.
  * ``timm_pretrained`` -- timm's own pretrained weights for ``arch``.
  * ``none`` -- random initialisation (tests, debugging).

Pooling (per slice, from ``forward_features``, i.e. after the final norm):
  * ``cls``        the class token -- identical to ``model(x)`` for ``global_pool="token"`` (the DALE card)
  * ``mean_patch`` mean of the patch tokens (prefix tokens -- class, registers -- excluded)
  * ``cls_mean``   both, concatenated (2x the dimension)
  * ``cls_mean_max`` class token, mean AND max of the patch tokens (3x the dimension; phase 4: keeps the strongest
                   local patch response, which a global summary can wash out for small focal findings)
  * ``cls_grid``   class token + a coarse G x G grid of patch-token region means, each PCA-projected to k dims
                   (``grid_projection``; phase 5: WHERE in the slice a response is, for small structures the CLS
                   token averages away). D + G*G*k dims.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..config import EncoderConfig, WeightsConfig
from .base import SliceEncoder
from .registry import register_encoder
from .transforms import build_input_transform


class TimmViTEncoder(SliceEncoder):
    def __init__(self, cfg: EncoderConfig, model, provenance: dict | None = None):
        dim = model.num_features * {"cls_mean": 2, "cls_mean_max": 3}.get(cfg.pooling, 1)
        grid = None
        if cfg.pooling == "cls_grid":
            import numpy as np

            z = np.load(cfg.grid_projection)
            grid = int(z["grid"])
            mean, comps = torch.as_tensor(z["mean"], dtype=torch.float32), torch.as_tensor(z["components"], dtype=torch.float32)
            if mean.shape != (model.num_features,) or comps.shape[0] != model.num_features:
                raise ValueError(f"{cfg.grid_projection}: projection {tuple(comps.shape)} does not fit width {model.num_features}")
            dim = model.num_features + grid * grid * comps.shape[1]
        super().__init__(cfg, build_input_transform(cfg.input), dim)
        self.grid = grid
        if grid is not None:  # buffers: they follow .to(device); not persistent, the .npz is the source of truth
            self.register_buffer("grid_mean", mean, persistent=False)
            self.register_buffer("grid_components", comps, persistent=False)
        self.model = model
        self._provenance = dict(provenance or {})
        self._check_input_compatible()

    def _check_input_compatible(self) -> None:
        patch = getattr(self.model.patch_embed, "patch_size", None)
        if patch is not None:
            ph, pw = (patch, patch) if isinstance(patch, int) else tuple(patch)
            h, w = self.cfg.input.size_hw
            if h % ph or w % pw:
                raise ValueError(
                    f"input.size_hw {self.cfg.input.size_hw} is not a multiple of {self.cfg.name}'s patch size {(ph, pw)}"
                )
        in_chans = self.model.patch_embed.proj.in_channels
        if in_chans != self.input_transform.channels:
            raise ValueError(
                f"{self.cfg.name} expects {in_chans} input channel(s) but input.transform "
                f"{self.cfg.input.transform} makes {self.input_transform.channels}"
            )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.model.forward_features(x))  # tokens: (K, prefix + patches, D)

    def pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """(K, T, D) tokens after the final norm -> (K, embed_dim), by ``cfg.pooling``. Phase-2 training
        (ct_model.adapt) runs its own forward through the blocks and pools with this, so training and
        encoding cannot drift apart."""
        if tokens.ndim != 3:
            raise RuntimeError(f"{self.cfg.arch}.forward_features returned shape {tuple(tokens.shape)}, expected (K, T, D)")
        cls = tokens[:, 0]
        if self.cfg.pooling == "cls":
            return cls
        tok = tokens[:, self.model.num_prefix_tokens:]
        patches = tok.mean(dim=1)
        if self.cfg.pooling == "cls_mean_max":
            return torch.cat([cls, patches, tok.amax(dim=1)], dim=1)
        if self.cfg.pooling == "cls_grid":
            reg = grid_regions(tok, self.grid).float()  # (K, G*G, D)
            proj = (reg - self.grid_mean) @ self.grid_components  # (K, G*G, k)
            return torch.cat([cls.float(), proj.flatten(1)], dim=1)
        return patches if self.cfg.pooling == "mean_patch" else torch.cat([cls, patches], dim=1)

    def provenance(self) -> dict:
        out = dict(self._provenance)
        if self.cfg.grid_projection:
            from ct_model.training.records import file_sha256

            out["grid_projection_sha256"] = file_sha256(self.cfg.grid_projection)
        return out


def grid_regions(patch_tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """(K, P, D) patch tokens of a square patch grid -> (K, grid*grid, D) region means (adaptive average pooling,
    row-major from the top-left of the slice)."""
    k, p, d = patch_tokens.shape
    side = int(round(p ** 0.5))
    if side * side != p:
        raise ValueError(f"cls_grid needs a square patch grid, got {p} patch tokens")
    x = patch_tokens.transpose(1, 2).reshape(k, d, side, side)
    return torch.nn.functional.adaptive_avg_pool2d(x.float(), grid).flatten(2).transpose(1, 2)


def download_hf_weights(weights: WeightsConfig) -> tuple[Path, str | None]:
    """The local path of the weights file (downloaded once into the HF cache) and its resolved commit."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(weights.hf_repo, weights.filename, revision=weights.revision))
    commit = path.parent.name if path.parent.parent.name == "snapshots" else None
    return path, commit


def load_checkpoint(model: torch.nn.Module, path: str | Path, ignore_prefixes: list[str] = ()) -> dict:
    """Load a safetensors state dict strictly (see module docstring). Returns what was ignored."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    missing, unexpected = model.load_state_dict(state, strict=False)  # shape mismatches still raise here

    def ignorable(key: str) -> bool:
        return any(key.startswith(p) for p in ignore_prefixes)

    bad_missing = [k for k in missing if not ignorable(k)]
    bad_unexpected = [k for k in unexpected if not ignorable(k)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"checkpoint {path} does not match the model: missing {bad_missing[:10]}"
            f"{' ...' if len(bad_missing) > 10 else ''}, unexpected {bad_unexpected[:10]}"
            f"{' ...' if len(bad_unexpected) > 10 else ''}. Fix arch/model_args, or list deliberate "
            "differences under weights.ignore_prefixes."
        )
    return {"ignored_missing": sorted(missing), "ignored_unexpected": sorted(unexpected), "n_tensors": len(state)}


@register_encoder("timm_vit")
def build_timm_vit(cfg: EncoderConfig) -> TimmViTEncoder:
    import timm

    weights = cfg.weights
    model = timm.create_model(cfg.arch, pretrained=weights.source == "timm_pretrained", **cfg.model_args)
    provenance: dict = {"timm_version": timm.__version__, "torch_version": torch.__version__}
    if weights.source == "hf_safetensors":
        path, commit = download_hf_weights(weights)
        report = load_checkpoint(model, path, weights.ignore_prefixes)
        provenance.update(weights_repo=weights.hf_repo, weights_file=weights.filename, weights_commit=commit,
                          weights_ignored=report["ignored_missing"] + report["ignored_unexpected"])
    elif weights.source == "local_safetensors":
        from ct_model.training.records import file_sha256

        report = load_checkpoint(model, weights.filename, weights.ignore_prefixes)
        provenance.update(weights_file=str(weights.filename), weights_sha256=file_sha256(weights.filename),
                          weights_ignored=report["ignored_missing"] + report["ignored_unexpected"])
    elif weights.source == "timm_pretrained":
        pcfg = getattr(model, "pretrained_cfg", {}) or {}
        provenance.update(weights_repo=pcfg.get("hf_hub_id"), weights_tag=pcfg.get("tag"))
    return TimmViTEncoder(cfg, model, provenance)
