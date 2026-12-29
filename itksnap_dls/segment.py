"""
The models the server offers. Each model lives in its own package under
models/; this module lists them (or their mock stand-ins) and makes them
"""
from .config import SegmentServerConfig, global_config
from .models.base import ModelWrapper
from .models.nninteractive import nnInteractiveWrapper, nnInteractiveMockWrapper
from .models.sam2 import SAM2Wrapper, SAM2MockWrapper


def get_model_classes(config: SegmentServerConfig = global_config) -> list[type[ModelWrapper]]:
    """Return the model wrapper classes, or their mock stand-ins in mock mode."""
    if config.mock_models:
        return [ nnInteractiveMockWrapper, SAM2MockWrapper ]
    return [ nnInteractiveWrapper, SAM2Wrapper ]

def get_model_listing():
    """Return a list of available models and their capabilities."""
    model_list = []
    for model in get_model_classes():
        model_info = {
            "id": model.ID,
            "channels": model.CHANNELS,
            "dimensions": model.DIMENSIONS,
            "interactions": model.INTERACTIONS,
            "restore_state": model.SUPPORTS_RESTORE,
            "info": model.info()
        }
        model_list.append(model_info)   
    return model_list


def instantiate_model_wrapper(repo_id: str, config: SegmentServerConfig = global_config) -> ModelWrapper:
    """Instantiate a model wrapper based on the given repo ID."""
    for model in get_model_classes(config):
        if repo_id == model.ID:
            return model(config)
    raise ValueError(f"Unknown model repo ID: {repo_id}")
