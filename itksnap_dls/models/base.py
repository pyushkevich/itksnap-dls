"""The interface every model implements, and the base of the mock models"""
import numpy as np
import SimpleITK as sitk

from ..config import SegmentServerConfig, global_config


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

    def _get_interaction_array(self, sitk_image):
        arr = sitk.GetArrayFromImage(sitk_image) > 0
        if arr.shape != self.mask.shape:
            raise ValueError(f"Interaction image shape {arr.shape} does not match image shape {self.mask.shape}")
        return arr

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

    def add_scribble_interaction(self, sitk_image, include_interaction):
        arr = self._get_interaction_array(sitk_image)
        dilated = sitk.BinaryDilate(sitk.GetImageFromArray(arr.astype(np.uint8)),
                                    [self.SCRIBBLE_RADIUS] * arr.ndim)
        self._apply(sitk.GetArrayFromImage(dilated) > 0, include_interaction)

    def add_lasso_interaction(self, sitk_image, include_interaction):
        self._apply(self._get_interaction_array(sitk_image), include_interaction)

    def reset_interactions(self):
        self.mask[:] = 0

    def restore_state(self, mask_arr, prompts):
        # The mask already has the effect of the prompts
        self.mask[:] = mask_arr > 0

    def get_result(self) -> sitk.Image:
        result = sitk.GetImageFromArray(self.mask)
        result.CopyInformation(self.input_image)
        return result
