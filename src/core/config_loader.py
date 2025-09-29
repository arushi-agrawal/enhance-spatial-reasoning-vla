import yaml
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

# --- Component Configs ---
@dataclass
class RealESRGANConfig:
    model_path: str
    scale: int

@dataclass
class GroundingDINOConfig:
    config: str
    checkpoint: str
    box_threshold: float
    text_threshold: float

@dataclass
class MDETRConfig:
    checkpoint: str
    confidence_threshold: float

@dataclass
class DeticConfig:
    config_path: str
    weights_path: str
    confidence_threshold: float

@dataclass
class SAMConfig:
    checkpoint: str
    encoder_version: str

@dataclass
class BLIPConfig:
    model_name: str

@dataclass
class CLIPConfig:
    model_name: str

# --- Top-Level Configs ---
@dataclass
class PreprocessorConfigs:
    realesrgan: Optional[RealESRGANConfig] = None

@dataclass
class DetectorConfigs:
    grounding_dino: GroundingDINOConfig
    mdetr: MDETRConfig
    detic: DeticConfig

@dataclass
class SegmenterConfigs:
    sam: SAMConfig

@dataclass
class SimilarityModelConfigs:
    blip: BLIPConfig
    clip: CLIPConfig

@dataclass
class LabelExtractionConfig:
    source: str
    mode: str = 'replace'

@dataclass
class RunSettings:
    workflow: str
    pipeline: str
    labels: List[str]
    run_on_first_frame_only: bool
    similarity_threshold: float
    save_highest_similarity_only: bool = False
    run_video_pipeline: bool = False
    generate_graph: bool = False
    nms_threshold: float = 0.8
    overlay_labels: Optional[List[str]] = None
    annotation_type: str = 'mask'

@dataclass
class Config:
    device: str
    image_dir: str
    output_dir: str
    dataset_path: str
    workflows: Dict[str, List[Dict[str, str]]]
    preprocessors: Optional[PreprocessorConfigs]
    detectors: DetectorConfigs
    segmenters: SegmenterConfigs
    similarity_models: SimilarityModelConfigs
    label_extraction: LabelExtractionConfig
    run_settings: RunSettings
    episode_number: Optional[str] = None

    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> "Config":
        preprocessor_configs = None
        if 'preprocessors' in cfg_dict and cfg_dict['preprocessors']:
            realesrgan_config = cfg_dict['preprocessors'].get('realesrgan')
            if realesrgan_config:
                preprocessor_configs = PreprocessorConfigs(
                    realesrgan=RealESRGANConfig(**realesrgan_config)
                )

        detector_configs = DetectorConfigs(
            grounding_dino=GroundingDINOConfig(**cfg_dict['detectors']['grounding_dino']),
            mdetr=MDETRConfig(**cfg_dict['detectors']['mdetr']),
            detic=DeticConfig(**cfg_dict['detectors']['detic'])
        )
        segmenter_configs = SegmenterConfigs(
            sam=SAMConfig(**cfg_dict['segmenters']['sam'])
        )
        similarity_model_configs = SimilarityModelConfigs(
            blip=BLIPConfig(**cfg_dict['similarity_models']['blip']),
            clip=CLIPConfig(**cfg_dict['similarity_models']['clip'])
        )
        label_extraction_config = LabelExtractionConfig(**cfg_dict['label_extraction'])
        run_settings_config = RunSettings(**cfg_dict['run_settings'])

        return cls(
            device=cfg_dict['device'],
            episode_number=cfg_dict.get('episode_number'),
            image_dir=cfg_dict['image_dir'],
            output_dir=cfg_dict['output_dir'],
            dataset_path=cfg_dict['dataset_path'],
            workflows=cfg_dict['workflows'],
            preprocessors=preprocessor_configs,
            detectors=detector_configs,
            segmenters=segmenter_configs,
            similarity_models=similarity_model_configs,
            label_extraction=label_extraction_config,
            run_settings=run_settings_config
        )

def load_config(path="config.yaml") -> Config:
    with open(path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    return Config.from_dict(cfg_dict)
