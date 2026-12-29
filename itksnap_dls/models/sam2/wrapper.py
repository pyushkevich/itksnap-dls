"""SAM2 (facebook/sam2.1-hiera-large): 2D segmentation of a slice from clicks"""
import json

import numpy as np
import SimpleITK as sitk
import torch

from ...config import SegmentServerConfig, global_config, config_hf_backend
from ..base import ModelWrapper, MockModelWrapper


class SAM2Wrapper(ModelWrapper):
    # Huggingface properties
    HF_REPO_ID = "facebook/sam2.1-hiera-large"

    # Model descriptor    
    DIMENSIONS = 2
    CHANNELS = [1,3]
    INTERACTIONS = [ "point" ]
    ID = "SAM2"

    # Model information card
    NAME = "SAM 2"
    URL = "https://github.com/facebookresearch/sam2"
    CITATION = ("Ravi, N., Gabeur, V., Hu, Y.-T., Hu, R., Ryali, C., Ma, T., Khedr, H., Rädle, R., Rolland, C., "
                "Gustafson, L., Mintun, E., Pan, J., Alwala, K. V., Carion, N., Wu, C.-Y., Girshick, R., "
                "Dollár, P., & Feichtenhofer, C. (2024). SAM 2: Segment Anything in Images and Videos. "
                "https://arxiv.org/abs/2408.00714")
    LICENSE = "Apache-2.0"

    @classmethod
    def version(cls, config: SegmentServerConfig = global_config) -> str:
        # The repository is named like facebook/sam2.1-hiera-large
        return cls.HF_REPO_ID.split("/")[-1].removeprefix("sam")

    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()
        self.config = config

        # Import transformers here to prevent slow startup
        from transformers import Sam2Processor, Sam2Model

        # Set it as the default session factory - to allow -k flag
        config_hf_backend()
        
        lfo = not config.https_enabled
        self.model = Sam2Model.from_pretrained(self.HF_REPO_ID,local_files_only=lfo).to(self.config.device)
        self.processor = Sam2Processor.from_pretrained(self.HF_REPO_ID, local_files_only=lfo)
        
    def set_image(self, sitk_image: sitk.Image):
        
        # Get the image header information for returning masks later
        self.image_itk = sitk_image

        # Read image and validate input dimensions
        if sitk_image.GetNumberOfComponentsPerPixel() == 3:
            self.image_arr = sitk.GetArrayFromImage(sitk_image)[None, :, :, :]  # Add batch dimension
        elif sitk_image.GetNumberOfComponentsPerPixel() == 1:
            self.image_arr = sitk.GetArrayFromImage(sitk_image)[None, :, :, None]  # Add batch and channel dimension
        else:
            raise ValueError("Input image must have 1 or 3 components per pixel")
        
        # Reset the mask and the embeddings
        self.mask_pt = None
        self.image_embeddings_pt = None
        self.image_sizes = None
        self.all_points = None
        self.all_labels = None
        
    def add_point_interaction(self, index_itk: list[int], include_interaction: bool):
        
        # Map the ITK index to expected format
        input_points = torch.tensor([[[[index_itk[0], index_itk[1]]]]], dtype=torch.float32)
        input_labels = torch.tensor([[[1 if include_interaction else 0]]])
        
        # Append these to the existing interactions
        self.all_points = input_points if self.all_points is None else torch.cat([self.all_points, input_points], dim=-2)
        self.all_labels = input_labels if self.all_labels is None else torch.cat([self.all_labels, input_labels], dim=-1)
        
        # Prepare inputs
        print(f'Interactions {self.all_points.detach().cpu().numpy().squeeze()} with labels {self.all_labels.detach().cpu().numpy().squeeze()}')
        inputs = self.processor(
            images=self.image_arr if self.image_embeddings_pt is None else None,
            original_sizes=self.image_sizes if self.image_embeddings_pt is not None else None, 
            input_points=self.all_points, 
            input_labels=self.all_labels, 
            return_tensors="pt").to(self.model.device)
    
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs, 
                                 multimask_output=False,
                                 # input_masks=self.mask_pt,
                                 image_embeddings=self.image_embeddings_pt)
            
        # DEBUG: store the mask in raw form
        sitk.WriteImage(sitk.GetImageFromArray(outputs.pred_masks.squeeze().detach().cpu().numpy()), '/tmp/masksam.nii.gz')
        with open('/tmp/sam_inputs.json', 'wt') as f:
            json.dump({ 'points': self.all_points.detach().cpu().numpy().tolist(),
                        'labels': self.all_labels.detach().cpu().numpy().tolist() }, f, indent=2)

        # Get and store the best mask
        # self.mask_pt = outputs.pred_masks[:,0,:,:]
        
        # Store the image embeddings for next interaction
        self.image_embeddings_pt = outputs.image_embeddings
        self.image_sizes = inputs["original_sizes"]

        # Resize the mask to original image size and store as numpy array
        m = self.processor.post_process_masks(
            outputs.pred_masks.cpu(), 
            inputs["original_sizes"])
        self.mask_arr = np.array(m[0][0,0,:,:])
    
    def reset_interactions(self):
        
        # Reset the mask - the segmentation will start anew
        self.mask_pt = None
        self.all_points = None
        self.all_labels = None
    
    def get_result(self) -> sitk.Image:
        # Generate an ITK image for the mask
        mask_itk = sitk.GetImageFromArray(self.mask_arr.astype(np.uint8))
        mask_itk.CopyInformation(self.image_itk)
        return mask_itk

class SAM2MockWrapper(MockModelWrapper):
    ID = SAM2Wrapper.ID
    DIMENSIONS = SAM2Wrapper.DIMENSIONS
    CHANNELS = SAM2Wrapper.CHANNELS
    INTERACTIONS = SAM2Wrapper.INTERACTIONS
    NAME = SAM2Wrapper.NAME
    URL = SAM2Wrapper.URL
    CITATION = SAM2Wrapper.CITATION
    LICENSE = SAM2Wrapper.LICENSE
    version = SAM2Wrapper.version
