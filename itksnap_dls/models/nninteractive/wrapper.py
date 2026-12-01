"""nnInteractive (MIC-DKFZ/nnInteractive): 3D segmentation from clicks, scribbles and lassos"""
import os

import huggingface_hub as hf
import numpy as np
import SimpleITK as sitk
import torch

from ...config import SegmentServerConfig, global_config, config_hf_backend
from ..base import ModelWrapper, MockModelWrapper


class nnInteractiveWrapper(ModelWrapper):
    # Huggingface properties
    HF_REPO_ID = "MIC-DKFZ/nnInteractive"
    HF_MODEL_NAME = "nnInteractive_v1.0" 
    
    # Model descriptor
    ID = "nnInteractive"
    DIMENSIONS = 3
    CHANNELS = [1]
    INTERACTIONS = [ "point", "box", "scribble", "lasso" ]
    SUPPORTS_RESTORE = True
    
    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()

        # Set the environment variables so that nnUnet does not complain
        os.environ['nnUNet_raw'] = '/nnUNet_raw'
        os.environ['nnUNet_preprocessed'] = '/nnUNet_preprocessed'
        os.environ['nnUNet_results'] = '/nnUNet_results'
        
        # Import nnInteractiveInferenceSession here to prevent slow startup
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        
        # Create an interactive session
        self.session = nnInteractiveInferenceSession(
            device=torch.device(config.device),
            use_torch_compile=False,
            verbose=False,
            torch_n_threads=config.n_cpu_threads,
            do_autozoom=True,
            # Clients undo with restore_state, so nnInteractive's own undo,
            # which keeps a copy of what each interaction overwrites, is not used
            enable_undo=False
        )
        
        # Set it as the default session factory - to allow -k flag
        config_hf_backend()

        # Download the model, optionally
        self.model_path = hf.snapshot_download(
            repo_id=self.HF_REPO_ID,
            allow_patterns=[f"{self.HF_MODEL_NAME}/*"],
            local_dir=config.hf_models_path)
        
        # Append the model name
        self.model_path = os.path.join(self.model_path, self.HF_MODEL_NAME)

        # Print where the model was downloaded to
        print(f'nnInteractive model available in {self.model_path}')
        
        # Load the model
        self.session.initialize_from_trained_model_folder(self.model_path)

    def set_image(self, sitk_image):
        
        # Read the image
        self.input_image = sitk_image
        img = sitk.GetArrayFromImage(self.input_image)[None]  # Ensure shape (1, x, y, z)
        
        # Validate input dimensions
        if img.ndim != 4:
            raise ValueError("Input image must be 4D with shape (1, x, y, z)")

        # Set the image for this session
        self.session.set_image(img)
        print(f'Image set of size {img.shape}')
        self.target_tensor = torch.zeros(img.shape[1:], dtype=torch.uint8)  # Must be 3D (x, y, z)
        self.session.set_target_buffer(self.target_tensor)
        
    # The interactions return the bounding box of the region that changed, in
    # numpy order, or None
    def add_point_interaction(self, index_itk, include_interaction):        
        return self.session.add_point_interaction(tuple(index_itk[::-1]), 
                                                  include_interaction=include_interaction)
    
    def add_scribble_interaction(self, sitk_image, include_interaction):  
        img = sitk.GetArrayFromImage(sitk_image)      
        return self.session.add_scribble_interaction(img, include_interaction=include_interaction)
    
    def add_lasso_interaction(self, sitk_image, include_interaction):  
        img = sitk.GetArrayFromImage(sitk_image)      
        return self.session.add_lasso_interaction(img, include_interaction=include_interaction)

    def restore_state(self, mask_arr, prompts):
        """
        Put the session in the state it had after some interactions on the
        current object: the mask (numpy order) is the result after them, and
        the prompts are added again, in the order they were made, without
        running the model. The next interaction then predicts exactly what it
        would have. With no prompts, this starts an object from the mask.
        Each prompt is ("point", index_itk, fg) or ("scribble" | "lasso",
        sitk_image, fg)
        """
        self.session.add_initial_seg_interaction(mask_arr.astype(np.uint8), run_prediction=False)
        for kind, data, fg in prompts:
            if kind == "point":
                self.session.add_point_interaction(tuple(data[::-1]), include_interaction=fg, run_prediction=False)
            elif kind == "scribble":
                self.session.add_scribble_interaction(sitk.GetArrayFromImage(data), include_interaction=fg, run_prediction=False)
            elif kind == "lasso":
                self.session.add_lasso_interaction(sitk.GetArrayFromImage(data), include_interaction=fg, run_prediction=False)
            else:
                raise ValueError(f"Unknown prompt type {kind}")
    
    def reset_interactions(self):
        self.target_tensor = torch.zeros(self.target_tensor.shape, dtype=torch.uint8)
        self.session.set_target_buffer(self.target_tensor)
        self.session.reset_interactions()
        
    def get_result(self):
        result = sitk.GetImageFromArray(self.target_tensor)
        result.CopyInformation(self.input_image)
        return result

class nnInteractiveMockWrapper(MockModelWrapper):
    ID = nnInteractiveWrapper.ID
    DIMENSIONS = nnInteractiveWrapper.DIMENSIONS
    CHANNELS = nnInteractiveWrapper.CHANNELS
    INTERACTIONS = nnInteractiveWrapper.INTERACTIONS
    SUPPORTS_RESTORE = nnInteractiveWrapper.SUPPORTS_RESTORE
