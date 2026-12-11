"""Explicitly initialize paired policies from an archived single policy.

Archives are read only. The runtime does not load the old two-encoder design.
Example: python -m simulation.convert_checkpoint SOURCE DESTINATION
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from simulation.encoder import SCHEMA_VERSION, ResourceLimits
from simulation.hand_practice import HandPracticeConfig, save_practice
from simulation.policy import GamePolicy, ModelConfig
from simulation.training_config import TrainingConfig
from simulation.training_evaluation import save_checkpoint
from simulation.agent import PairedPolicy, policy_optimizers


def convert_checkpoint(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(f"conversion output already exists: {destination}")
    archive = torch.load(source, map_location="cpu", weights_only=True)
    if archive.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported archive observation schema")
    architecture = archive.get("architecture")
    if architecture not in {"hand_ranker_v2", "shared_attention_v1", "shared_attention_v2"}:
        raise ValueError(
            "conversion requires a single-policy hand_ranker_v2 or shared_attention checkpoint"
        )
    dimensions = dict(archive["model_config"])
    if dimensions.pop("use_hand_ranker", False):
        raise ValueError(
            "use the original hand-practice archive, not the bundled two-encoder checkpoint"
        )
    is_practice = architecture == "hand_ranker_v2"
    use_hand_head = dimensions.pop("use_hand_head", is_practice)
    model = GamePolicy(
        ModelConfig(**dimensions, use_hand_head=use_hand_head),
        ResourceLimits(**archive["resource_limits"]),
    )
    weights = archive["state_dict"]
    if is_practice:
        transferred = {}
        for key, value in weights.items():
            if key.startswith("encoder."):
                transferred[key.removeprefix("encoder.")] = value
            elif key.startswith("head."):
                transferred["hand_head." + key] = value
            else:
                raise ValueError(f"unexpected archived weight: {key}")
        weights = transferred
    model.load_state_dict(weights, strict=True)
    agent = PairedPolicy(model.config, model.limits)
    agent.policies["blind"].load_state_dict(model.state_dict())
    agent.policies["shop"].load_state_dict({
        key: value for key, value in model.state_dict().items()
        if not key.startswith("hand_head.")
    })
    optimizer = policy_optimizers(agent, 1e-4)
    if is_practice:
        config = HandPracticeConfig(
            source_checkpoint=str(source), checkpoint_path=str(destination)
        )
        save_practice(
            destination,
            agent,
            optimizer,
            archive["updates"],
            config,
            archive["data_metadata"],
            archive.get("evaluation"),
        )
    else:
        config = replace(TrainingConfig(), model=model.config, limits=model.limits)
        save_checkpoint(destination, agent, optimizer, 0, None, config)
    provenance = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_architecture": architecture,
        "independent_policies": ["shop", "blind"],
        "optimizer_reset": True,
        "ante_evaluation": None,
    }
    destination.with_suffix(".conversion.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.destination)
    print(f"Saved paired policies to {args.destination}; archived source preserved.")


if __name__ == "__main__":
    main()
