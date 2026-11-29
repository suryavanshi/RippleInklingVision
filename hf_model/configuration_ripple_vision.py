"""Ripple decoder configuration with the Inkling2 vision backbone."""
from .configuration_ricursive import RicursiveConfig


class RippleVisionConfig(RicursiveConfig):
    model_type = "ripple_vision"

    def __init__(self, vision_config=None, freeze_towers=True, projector_output_divisor=None,
                 vision_revision=None,vision_encoder_type='inkling2',projector_hidden_size=4864, **kwargs):
        super().__init__(**kwargs)
        if vision_encoder_type != 'inkling2':raise ValueError('Unsupported vision encoder')
        self.vision_encoder_type=vision_encoder_type
        self.projector_hidden_size=projector_hidden_size
        self.vision_config = vision_config or {
            'hidden_size':1024,'num_hidden_layers':23,'num_attention_heads':16,'mlp_ratio':4.,
            'native_patch_size':20,'adapter_merge_size':2,'posemb_grid_size':32,
            'layer_norm_eps':1e-5,'projection_hidden_dim':4096,'projector_bias':False,
        }
        self.freeze_towers = freeze_towers
        self.projector_output_divisor = (projector_output_divisor if projector_output_divisor is not None
                                         else self.embed_scale or 1.)
        if self.projector_output_divisor <= 0:
            raise ValueError("projector_output_divisor must be positive")
        self.vision_revision = vision_revision or '1df2d97d45210d94f781f42a6521392e5a539e46'
        self.architectures = ["RippleVisionForConditionalGeneration"]
        self.auto_map = {
            "AutoConfig": "configuration_ripple_vision.RippleVisionConfig",
            "AutoModel": "modeling_ripple_vision.RippleVisionForConditionalGeneration",
            "AutoModelForCausalLM": "modeling_ripple_vision.RippleVisionForConditionalGeneration",
            "AutoModelForVision2Seq": "modeling_ripple_vision.RippleVisionForConditionalGeneration",
            "AutoModelForImageTextToText": "modeling_ripple_vision.RippleVisionForConditionalGeneration",
            "AutoProcessor": "processing_ripple_vision.RippleVisionProcessor",
            "AutoImageProcessor": "image_processing_ripple_vision.RippleVisionImageProcessor",
        }


RippleVisionConfig.register_for_auto_class()
