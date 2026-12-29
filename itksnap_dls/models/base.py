"""The interface every model implements, and the base of the mock models"""
import numpy as np
import SimpleITK as sitk

from ..config import SegmentServerConfig, global_config
from ..masks import BoxMask


class ModelWrapper:
    # Properties supported by this model
    ID: str = ""
    
    # Dimensionality of the model (2 or 3)
    DIMENSIONS: int = 0
    
    # Supported number of channels in the model (e.g., 1 or 3); list of integers, empty means any
    CHANNELS: list[int] = [1]
    
    # Supported interaction types
    INTERACTIONS: list[str] = []

    # Whether the model's state can be restored (restore_state), so that a
    # client can undo and redo interactions on the server
    SUPPORTS_RESTORE: bool = False

    # What to tell the user about the model (see info()): its name, where to
    # read about it, how to cite it, and the license of its weights. None
    # means not known
    NAME: str = None
    URL: str = None
    CITATION: str = None
    LICENSE: str = None

    @classmethod
    def version(cls, config: SegmentServerConfig = global_config) -> str:
        """The version of the model that sessions will use, or None"""
        return None

    @classmethod
    def info(cls, config: SegmentServerConfig = global_config) -> dict:
        """
        The model's information card, which /v3/models sends for clients to
        show to the user. Only what is known is there
        """
        card = {"name": cls.NAME or cls.ID, "version": cls.version(config), "url": cls.URL,
                "citation": cls.CITATION, "license": cls.LICENSE}
        return {k: v for k, v in card.items() if v is not None}

    def __init__(self):
        # The image the session works on, as the client sent it. The server
        # keeps it here after set_image(), so that the masks the client sends
        # can be put on the image's grid (see api_v3.read_mask)
        self.image = None

class MockModelWrapper(ModelWrapper):
    """
    Fast stand-in for a deep learning model, used to test the server and the
    ITK-SNAP client without a GPU. No inference is performed: point clicks paint
    a ball around the point, scribbles are dilated, and lassos are used as-is.
    Foreground interactions add to the mask, background interactions erase it.
    """
    POINT_RADIUS = 5
    SCRIBBLE_RADIUS = 2

    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()
        print(f'Mock {self.ID} model created, no deep learning inference will be performed')

    def set_image(self, sitk_image: sitk.Image):
        self.input_image = sitk_image
        self.mask = np.zeros(sitk_image.GetSize()[::-1], dtype=np.uint8)
        print(f'Image set of size {self.mask.shape}')

    def _apply(self, region, include_interaction):
        if include_interaction:
            self.mask[region] = 1
        else:
            self.mask[region] = 0

    def _get_interaction_array(self, mask: BoxMask):
        if mask.shape != self.mask.shape:
            raise ValueError(f"Interaction image shape {mask.shape} does not match image shape {self.mask.shape}")
        return mask.to_array()

    def add_point_interaction(self, index_itk, include_interaction):
        # Paint a ball within the bounding box of the point, in numpy index order
        center = np.array(index_itk[:self.mask.ndim][::-1])
        lo = np.maximum(center - self.POINT_RADIUS, 0)
        hi = np.minimum(center + self.POINT_RADIUS + 1, self.mask.shape)
        if np.any(lo >= hi):
            return
        box = tuple(slice(l, h) for l, h in zip(lo, hi))
        grid = np.ogrid[box]
        ball = sum((g - c) ** 2 for g, c in zip(grid, center)) <= self.POINT_RADIUS ** 2
        self.mask[box][ball] = 1 if include_interaction else 0

    def add_scribble_interaction(self, mask: BoxMask, include_interaction):
        arr = self._get_interaction_array(mask)
        dilated = sitk.BinaryDilate(sitk.GetImageFromArray(arr.astype(np.uint8)),
                                    [self.SCRIBBLE_RADIUS] * arr.ndim)
        self._apply(sitk.GetArrayFromImage(dilated) > 0, include_interaction)

    def add_lasso_interaction(self, mask: BoxMask, include_interaction):
        self._apply(self._get_interaction_array(mask), include_interaction)

    def reset_interactions(self):
        self.mask[:] = 0

    def restore_state(self, mask_arr, prompts):
        # The mask already has the effect of the prompts
        self.mask[:] = mask_arr > 0

    def get_result(self) -> sitk.Image:
        result = sitk.GetImageFromArray(self.mask)
        result.CopyInformation(self.input_image)
        return result
