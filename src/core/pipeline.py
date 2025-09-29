import os
import cv2
import torch
import json
import logging
import numpy as np
import argparse
import re
import sys
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Any
from PIL import Image
import random
import shutil
import subprocess
from omegaconf import OmegaConf
# Add local Detic to path
detic_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'scripts', 'Detic'))
if detic_path not in sys.path:
    sys.path.insert(0, detic_path)

# Supervision
import supervision as sv

# Local imports
from src.core.config_loader import load_config, Config
from src.core.utils import crop_and_mask, annotate_with_labels

# Preprocessors
from src.components.preprocessors.base import Preprocessor
from src.components.preprocessors.realesrgan import RealESRGAN

# Detectors
from src.components.detectors.base import Detector
from src.components.detectors.grounding_dino import GroundingDinoDetector
from src.components.detectors.mdetr import MdetrDetector
# from src.components.detectors.detic import DeticDetector

# Segmenters
from src.components.segmenters.base import Segmenter
from src.components.segmenters.sam_wrapper import SAMSegmenter

# Similarity Models
from src.components.similarity.base import SimilarityModel
from src.components.similarity.clip_model import CLIPSimilarity
from src.components.similarity.blip_model import BLIPSimilarity

# NLP
import spacy
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Logging setup
LOG_PATH = "pipeline.log"
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class Pipeline:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        self.models_loaded = False

        # Format paths with episode number
        if hasattr(config, 'episode_number'):
            episode_number = config.episode_number
            config.image_dir = config.image_dir.format(episode_number=episode_number)
            config.output_dir = config.output_dir.format(episode_number=episode_number)
            config.dataset_path = config.dataset_path.format(episode_number=episode_number)
        
        self.preprocessor: Preprocessor = None
        self.detector: Detector = None
        self.segmenter: Segmenter = None
        self.similarity_models: Dict[str, SimilarityModel] = {}
        
        self.label_candidates = self._get_label_candidates()
        self.overlay_labels = self._get_overlay_labels()

    def _get_label_candidates(self) -> List[str]:
        custom_labels = self.config.run_settings.labels if hasattr(self.config, 'run_settings') else []
        extraction_mode = self.config.label_extraction.mode
        
        # Start with custom labels if mode is 'append' or if they are the only source
        if extraction_mode == 'append' and custom_labels:
            logger.info(f"Starting with custom labels from config: {custom_labels}")
            final_labels = set(custom_labels)
        else:
            final_labels = set()

        # If custom labels are provided and mode is 'replace', use them exclusively
        if custom_labels and extraction_mode == 'replace':
            logger.info(f"Using custom labels from config: {custom_labels}")
            return custom_labels

        source = self.config.label_extraction.source
        logger.info(f"Extracting labels using {source}...")

        if not os.path.exists(self.config.dataset_path):
            logger.warning(f"Dataset path {self.config.dataset_path} not found. No additional labels will be extracted.")
            return list(final_labels)

        instructions = []
        metadata_path = os.path.join(self.config.dataset_path, "instruction.json")
        if os.path.exists(metadata_path):
            with open(metadata_path) as f:
                # The instruction file might have a different structure, e.g., a list of instructions
                # or a dict with a specific key.
                metadata = json.load(f)
                if "instruction" in metadata:
                    instructions.append(metadata["instruction"])
                else:
                    logger.warning(f"'instruction' key not found in {metadata_path}. Check file structure.")
        else:
            logger.warning(f"Could not find instruction file at {metadata_path}")

        if not instructions:
            logger.warning("No language instructions found.")
            return list(final_labels)

        spacy_nlp = spacy.load("en_core_web_trf")
        flan_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
        flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

        spacy_labels = set()
        flan_labels = set()

        for instr in instructions:
            # spaCy
            doc = spacy_nlp(instr)
            spacy_labels.update(chunk.text for chunk in doc.noun_chunks)

            # FLAN-T5
            prompt = f"List all objects mentioned in this instruction: {instr}"
            inputs = flan_tokenizer(prompt, return_tensors="pt")
            outputs = flan_model.generate(**inputs, max_new_tokens=30)
            flan_output = flan_tokenizer.decode(outputs[0], skip_special_tokens=True)
            flan_labels.update(obj.strip() for obj in flan_output.split(
                ",") if obj.strip())

        logger.info(f"Extracted {len(spacy_labels)} labels from spaCy.")
        logger.info(f"Extracted {len(flan_labels)} labels from FLAN-T5.")
        logger.info(f"spaCy labels: {spacy_labels}")
        logger.info(f"FLAN-T5 labels: {flan_labels}")

        extracted_labels = set()
        if source == "spacy":
            extracted_labels = spacy_labels
        elif source == "flan":
            extracted_labels = flan_labels
        elif source == "combined":
            extracted_labels = spacy_labels.union(flan_labels)
        else:
            logger.warning(
                f"Unknown label source: {source}. No labels extracted.")

        final_labels.update(extracted_labels)
        
        if not final_labels:
            logger.warning("No labels were found or extracted. Returning empty list.")
            return []
            
        print(f"Final labels extracted: {final_labels}")
        return list(final_labels)


    def _get_overlay_labels(self) -> List[str]:
        """Gets a list of labels for generating a separate annotated image."""
        if hasattr(self.config.run_settings, 'overlay_labels'):
            labels = self.config.run_settings.overlay_labels
            if labels and isinstance(labels, list):
                logger.info(f"Found overlay-specific labels: {labels}")
                return labels
        return []


    def _get_preprocessor(self, name: str) -> Preprocessor:
        if name is None or name.lower() == "none":
            return None
        if name == "realesrgan":
            if hasattr(self.config, 'preprocessors') and hasattr(self.config.preprocessors, 'realesrgan'):
                cfg = self.config.preprocessors.realesrgan
                return RealESRGAN(model_path=cfg.model_path, scale=cfg.scale)
            else:
                raise ValueError("Preprocessor 'realesrgan' is specified in workflow, but not configured in config.yaml")
        raise ValueError(f"Unknown preprocessor: {name}")

    def _get_detector(self, name: str) -> Detector:
        if name == "grounding_dino":
            cfg = self.config.detectors.grounding_dino
            return GroundingDinoDetector(
                config_path=cfg.config,
                checkpoint_path=cfg.checkpoint,
                box_thresh=cfg.box_threshold,
                text_thresh=cfg.text_threshold
            )
        elif name == "mdetr":
            cfg = self.config.detectors.mdetr
            return MdetrDetector(
                checkpoint_path=cfg.checkpoint,
                device=self.device,
                confidence_threshold=cfg.confidence_threshold
            )
        elif name == "detic":
            cfg = self.config.detectors.detic
            return DeticDetector(
                config_path=cfg.config_path,
                weights_path=cfg.weights_path,
                device=self.device,
                confidence_threshold=cfg.confidence_threshold
            )
        raise ValueError(f"Unknown detector: {name}")

    def _get_segmenter(self, name: str) -> Segmenter:
        if name == "sam":
            cfg = self.config.segmenters.sam
            return SAMSegmenter(
                encoder_version=cfg.encoder_version,
                checkpoint_path=cfg.checkpoint,
                device=self.device
            )
        raise ValueError(f"Unknown segmenter: {name}")

    def _get_similarity_model(self, name: str) -> SimilarityModel:
        if name == "blip":
            cfg = self.config.similarity_models.blip
            return BLIPSimilarity(model_name=cfg.model_name, device=self.device)
        elif name == "clip":
            cfg = self.config.similarity_models.clip
            return CLIPSimilarity(model_name=cfg.model_name, device=self.device)
        raise ValueError(f"Unknown similarity model: {name}")

    def _load_models(self, workflow_name: str):
        if workflow_name not in self.config.workflows:
            raise ValueError(f"Workflow '{workflow_name}' not found in config.yaml")

        workflow_steps = self.config.workflows[workflow_name]
        
        # Load models based on workflow
        for step in workflow_steps:
            step_type, model_name = list(step.items())[0]
            if step_type == 'preprocess' and not self.preprocessor:
                logger.info(f"Loading preprocessor: {model_name}")
                self.preprocessor = self._get_preprocessor(model_name)
            elif step_type == 'detect' and not self.detector:
                logger.info(f"Loading detector: {model_name}")
                self.detector = self._get_detector(model_name)
            elif step_type == 'segment' and not self.segmenter:
                logger.info(f"Loading segmenter: {model_name}")
                self.segmenter = self._get_segmenter(model_name)
            elif step_type == 'similarity':
                if model_name not in self.similarity_models:
                    logger.info(f"Loading similarity model: {model_name}")
                    self.similarity_models[model_name] = self._get_similarity_model(model_name)

        self.models_loaded = True

    def _disambiguate_assignments(self, scores_data: Dict) -> Dict:
        """
        Resolves assignment conflicts where one object has the highest score for multiple labels.
        It assigns each object to its highest-scoring label and re-assigns other labels
        to the next-best objects.
        """
        all_assignments = []
        for object_key, data in scores_data.items():
            scores_dict = {}
            if "scores" in data:  # From all_objects_avg_scores
                scores_dict = data["scores"]
            elif "labels" in data:  # From final_output
                scores_dict = {item['label']: item['score'] for item in data['labels']}
            
            if not scores_dict:
                continue

            for label, score in scores_dict.items():
                all_assignments.append({
                    'object_id': object_key,
                    'label': label,
                    'score': score,
                    'bbox': data['bbox']
                })

        # Sort by score, highest first
        all_assignments.sort(key=lambda x: x['score'], reverse=True)

        best_match_per_label = {}
        assigned_objects = set()
        assigned_labels = set()

        for assignment in all_assignments:
            obj_id = assignment['object_id']
            label = assignment['label']

            if obj_id not in assigned_objects and label not in assigned_labels:
                best_match_per_label[label] = {
                    'object_id': obj_id,
                    'score': assignment['score'],
                    'bbox': assignment['bbox']
                }
                assigned_objects.add(obj_id)
                assigned_labels.add(label)
        
        return best_match_per_label

    def _save_highest_similarity_output(self, scores_data: Dict, output_path: str) -> Dict:
        """Computes and saves the highest similarity score for each label across all objects."""
        best_match_per_label = self._disambiguate_assignments(scores_data)
        
        if best_match_per_label:
            highest_similarity_output = {
                label: {
                    "object_id": d["object_id"],
                    "score": round(d["score"], 4),
                    "bbox": d["bbox"]
                }
                for label, d in best_match_per_label.items()
            }
            
            with open(output_path, "w") as f:
                json.dump(highest_similarity_output, f, indent=2)
            logger.info(f"Saved highest similarity per label to {output_path}")
        
        return best_match_per_label

    def run_for_single_image(self, image: np.ndarray, workflow_name: str) -> Dict:
        self._load_models(workflow_name)
        
        # --- Preprocessing ---
        if self.preprocessor:
            logger.info("Preprocessing image...")
            pil_image = Image.fromarray(image)
            upscaled_pil_image = self.preprocessor.preprocess(pil_image)
            image = np.array(upscaled_pil_image)

        # --- Detection ---
        if not self.detector:
            logger.warning("No detector in workflow, skipping image.")
            return {}
        
        logger.info("Detecting objects...")
        detections = self.detector.predict(image=image, classes=self.label_candidates)
        if len(detections.xyxy) == 0:
            logger.info(f"No detections for image.")
            return {}

        logger.info(f"Detected {len(detections.xyxy)} objects in image")
        detections = detections.with_nms(threshold=self.config.run_settings.nms_threshold, class_agnostic=True)

        if len(detections.xyxy) == 0:
            logger.info(f"No detections for image after NMS")
            return {}
        
        logger.info(f"Detected {len(detections.xyxy)} objects in image after NMS")

        # --- Segmentation ---
        if self.segmenter:
            logger.info("Segmenting objects...")
            detections.mask = self.segmenter.segment(
                image=image,
                boxes=detections.xyxy
            )
            if detections.mask is not None:
                logger.info(f"Generated {len(detections.mask)} masks for the detected objects.")

        # --- Similarity ---
        json_output = {}
        if self.similarity_models and detections.mask is not None:
            logger.info("Computing similarity scores for all models...")
            for idx, (mask, box) in enumerate(zip(detections.mask, detections.xyxy)):
                crop = crop_and_mask(image, mask, box)
                
                object_key = f"object_{idx+1}"
                json_output[object_key] = {
                    "bbox": box.tolist(),
                    "similarity": {}
                }
                
                for model_name, model in self.similarity_models.items():
                    scores = model.compute_similarity(image=crop, labels=self.label_candidates)
                    json_output[object_key]["similarity"][model_name] = [
                        {"label": lbl, "score": round(s, 4)} for lbl, s in scores
                    ]
        
        # --- Averaging and Filtering ---
        all_objects_avg_scores = {}
        for object_key, object_data in json_output.items():
            models_scores = object_data.get('similarity', {})
            if not models_scores:
                continue

            avg_scores = {}
            for label in self.label_candidates:
                label_scores = []
                for model_name in self.similarity_models.keys():
                    for score_info in models_scores.get(model_name, []):
                        if score_info['label'] == label:
                            label_scores.append(score_info['score'])
                
                if label_scores:
                    avg_scores[label] = sum(label_scores) / len(label_scores)

            if avg_scores:
                all_objects_avg_scores[object_key] = {
                    "bbox": object_data["bbox"],
                    "scores": avg_scores
                }

        # --- Create Final Output ---
        final_output = {}
        for object_key, data in all_objects_avg_scores.items():
            final_output[object_key] = {
                "bbox": data["bbox"],
                "labels": []
            }
            
            sorted_labels = sorted(data["scores"].items(), key=lambda item: item[1], reverse=True)
            
            for lbl, score in sorted_labels:
                label_info = {
                    "label": lbl,
                    "score": round(score, 4),
                    "models": {}
                }
                
                for model_name in self.similarity_models.keys():
                    if 'similarity' in json_output.get(object_key, {}) and model_name in json_output[object_key]['similarity']:
                        for score_info in json_output[object_key]['similarity'].get(model_name, []):
                            if score_info['label'] == lbl:
                                label_info["models"][model_name] = round(score_info['score'], 4)
                
                final_output[object_key]["labels"].append(label_info)
        
        if getattr(self.config.run_settings, 'save_highest_similarity_only', False):
            best_match_per_label = self._disambiguate_assignments(final_output)
            if best_match_per_label:
                highest_similarity_output = {
                    label: {
                        "object_id": d["object_id"],
                        "score": round(d["score"], 4),
                        "bbox": d["bbox"]
                    }
                    for label, d in best_match_per_label.items()
                }
                return highest_similarity_output

        return final_output
 
    def run(self, workflow_name: str):
        self._load_models(workflow_name)
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.config.output_dir, "masks"), exist_ok=True)
        os.makedirs(os.path.join(self.config.output_dir, "bboxes"), exist_ok=True)

        image_paths = sorted(list(Path(self.config.image_dir).glob("*.jpg")) + \
                       list(Path(self.config.image_dir).glob("*.png")))
        logger.info(f"Found {len(image_paths)} images to process using workflow '{workflow_name}'.")

        # If the video pipeline will run with a preprocessor, upscale all frames first
        video_frames_path = Path(self.config.image_dir)
        if self.preprocessor and getattr(self.config.run_settings, 'run_video_pipeline', False):
            upscaled_frames_dir = Path(self.config.output_dir) / "upscaled_frames_for_video"
            upscaled_frames_dir.mkdir(exist_ok=True)
            logger.info(f"Upscaling all frames for video pipeline and saving to {upscaled_frames_dir}...")
            
            for p in tqdm(image_paths, desc="Upscaling frames for video"):
                img = cv2.imread(str(p))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img)
                upscaled_pil = self.preprocessor.preprocess(pil_img)
                upscaled_pil.save(upscaled_frames_dir / p.name)
            video_frames_path = upscaled_frames_dir
            logger.info("Finished upscaling frames for video pipeline.")

        for i, image_path in enumerate(tqdm(image_paths)):
            if self.config.run_settings.run_on_first_frame_only and i > 0:
                logger.info("Processing only the first frame as per config.")
                break
            logger.info(f"Processing {image_path.name}...")
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # --- Preprocessing ---
            if self.preprocessor:
                logger.info("Preprocessing image...")
                pil_image = Image.fromarray(image)
                upscaled_pil_image = self.preprocessor.preprocess(pil_image)
                image = np.array(upscaled_pil_image)
                
                # Save upscaled image for inspection
                upscaled_path = os.path.join(self.config.output_dir, f"{image_path.stem}_upscaled.png")
                upscaled_pil_image.save(upscaled_path)
                logger.info(f"Saved upscaled image to {upscaled_path}")


            # --- Detection ---
            if not self.detector:
                logger.warning("No detector in workflow, skipping image.")
                continue
            
            logger.info("Detecting objects...")
            detections = self.detector.predict(image=image, classes=self.label_candidates)
            if len(detections.xyxy) == 0:
                logger.info(f"No detections for {image_path.name}")
                continue

            logger.info(f"Detected {len(detections.xyxy)} objects in {image_path.name}")
            print(f"Detected objects: {len(detections.xyxy)}")
            # Apply Non-Maximum Suppression to merge overlapping boxes
            detections = detections.with_nms(threshold=self.config.run_settings.nms_threshold, class_agnostic=True)

            # if len(detections.xyxy) == 0:
            #     logger.info(f"No detections for {image_path.name} after NMS")
            #     continue
            
            logger.info(f"Detected {len(detections.xyxy)} objects in {image_path.name} after NMS")

            # --- Save detection-annotated image ---
            det_annotated_image = image.copy()
            if detections.class_id is not None and detections.confidence is not None:
                print("--- Grounding DINO Detections ---")
                for i, (class_id, confidence) in enumerate(zip(detections.class_id, detections.confidence)):
                    if class_id == -1:
                        label = "None"
                    else:
                        label = self.label_candidates[class_id]
                    print(f"Object {i+1}: Label: {label}, confidence: {confidence:.4f}")
                print("---------------------------------")

            det_labels = [f"object_{i+1}" for i in range(len(detections.xyxy))]
            
            det_annotated_image = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(scene=det_annotated_image, detections=detections)
            det_annotated_image = annotate_with_labels(det_annotated_image, detections.xyxy, det_labels)
            det_annotated_path = os.path.join(self.config.output_dir, f"{image_path.stem}_detected.jpg")
            cv2.imwrite(det_annotated_path, cv2.cvtColor(det_annotated_image, cv2.COLOR_RGB2BGR))
            logger.info(f"Saved detection-annotated image to {det_annotated_path}")

            # --- Segmentation ---
            if self.segmenter:
                logger.info("Segmenting objects...")
                detections.mask = self.segmenter.segment(
                    image=image,
                    boxes=detections.xyxy
                )
                logger.info(f"Generated {len(detections.mask)} masks for the detected objects.")

                # --- Save segmentation-annotated image ---
                seg_annotated_image = image.copy()
                seg_labels = [f"object_{i+1}" for i in range(len(detections.xyxy))]
                seg_annotated_image = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(scene=seg_annotated_image, detections=detections)
                seg_annotated_image = annotate_with_labels(seg_annotated_image, detections.xyxy, seg_labels)
                seg_annotated_path = os.path.join(self.config.output_dir, f"{image_path.stem}_segmented.jpg")
                cv2.imwrite(seg_annotated_path, cv2.cvtColor(seg_annotated_image, cv2.COLOR_RGB2BGR))
                logger.info(f"Saved segmentation-annotated image to {seg_annotated_path}")

            # --- Similarity ---
            json_output = {}
            if self.similarity_models and detections.mask is not None:
                logger.info("Computing similarity scores for all models...")
                for idx, (mask, box) in enumerate(zip(detections.mask, detections.xyxy)):
                    crop = crop_and_mask(image, mask, box)
                    
                    # Save crop for inspection
                    crop_path = os.path.join(self.config.output_dir, f"{image_path.stem}_object_{idx+1}_crop.png")
                    crop.save(crop_path)

                    object_key = f"object_{idx+1}"
                    json_output[object_key] = {
                        "bbox": box.tolist(),
                        "similarity": {}
                    }
                    
                    for model_name, model in self.similarity_models.items():
                        scores = model.compute_similarity(image=crop, labels=self.label_candidates)
                        json_output[object_key]["similarity"][model_name] = [
                            {"label": lbl, "score": round(s, 4)} for lbl, s in scores
                        ]
            
            # --- Averaging and Filtering ---
            all_objects_avg_scores = {}
            for object_key, object_data in json_output.items():
                models_scores = object_data.get('similarity', {})
                if not models_scores:
                    continue

                # Average scores across models
                avg_scores = {}
                for label in self.label_candidates:
                    label_scores = []
                    for model_name in self.similarity_models.keys():
                        for score_info in models_scores.get(model_name, []):
                            if score_info['label'] == label:
                                label_scores.append(score_info['score'])
                    
                    if label_scores:
                        avg_scores[label] = sum(label_scores) / len(label_scores)

                # Store all average scores without filtering by threshold
                if avg_scores:
                    all_objects_avg_scores[object_key] = {
                        "bbox": object_data["bbox"],
                        "scores": avg_scores
                    }

            # --- Create and Save Standard Output ---
            final_output = {}
            for object_key, data in all_objects_avg_scores.items():
                final_output[object_key] = {
                    "bbox": data["bbox"],
                    "labels": []
                }
                
                sorted_labels = sorted(data["scores"].items(), key=lambda item: item[1], reverse=True)
                
                for lbl, score in sorted_labels:
                    label_info = {
                        "label": lbl,
                        "score": round(score, 4),
                        "models": {}
                    }
                    
                    # Add individual model scores
                    for model_name in self.similarity_models.keys():
                        for score_info in json_output[object_key]['similarity'].get(model_name, []):
                            if score_info['label'] == lbl:
                                label_info["models"][model_name] = round(score_info['score'], 4)
                    
                    final_output[object_key]["labels"].append(label_info)
            
            if final_output:
                json_path = os.path.join(self.config.output_dir, f"{image_path.stem}_labels.json")
                with open(json_path, "w") as f:
                    json.dump(final_output, f, indent=2)
                logger.info(f"Saved similarity scores to {json_path}")

            # --- Get highest similarity for conditional video pipeline ---
            best_match_per_label = self._disambiguate_assignments(all_objects_avg_scores)

            # Determine low confidence labels
            low_confidence_labels = set()
            if best_match_per_label:
                for label, data in best_match_per_label.items():
                    if data['score'] < self.config.run_settings.similarity_threshold:
                        low_confidence_labels.add(label)

            # Determine objects for video pipeline
            confident_objects = {}
            if best_match_per_label:
                for label, data in best_match_per_label.items():
                    if data['score'] >= self.config.run_settings.similarity_threshold:
                        if 'object_id' in data:
                            confident_objects[data['object_id']] = label

            obj_ids_for_low_conf = set()
            if best_match_per_label:
                for label in low_confidence_labels:
                    if label in best_match_per_label:
                        obj_ids_for_low_conf.add(best_match_per_label[label]['object_id'])

            all_object_ids = {f"object_{i+1}" for i in range(len(detections.xyxy))}
            candidate_obj_ids_for_missing = all_object_ids - set(confident_objects.keys())
            video_pipeline_obj_ids = obj_ids_for_low_conf.union(candidate_obj_ids_for_missing)

            object_key_to_index = {f"object_{i+1}": i for i in range(len(detections.xyxy))}
            video_pipeline_indices = sorted([object_key_to_index[oid] for oid in video_pipeline_obj_ids if oid in object_key_to_index])
            
            video_masks = detections.mask[video_pipeline_indices] if detections.mask is not None else np.array([])
            video_index_map = {new_idx: old_idx for new_idx, old_idx in enumerate(video_pipeline_indices)}

            # --- Conditional Video Pipeline Execution ---
            run_video_pipeline = getattr(self.config.run_settings, 'run_video_pipeline', False)

            
            missing_labels = set(self.label_candidates) - set(best_match_per_label.keys())
            labels_to_rerun = low_confidence_labels.union(missing_labels)

            if run_video_pipeline and labels_to_rerun:
                if video_masks.any():
                    logger.info(f"Low confidence or missing labels: {labels_to_rerun}. Running video pipeline for {len(video_masks)} masks.")
                    
                    video_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'video_object_detection', 'main_combined.py'))
                    video_config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'video_object_detection', 'config.yaml'))
                    video_mask_path = os.path.abspath(os.path.join(self.config.output_dir, "masks", f"{image_path.stem}_video_input_masks.npy"))
                    video_output_path = os.path.abspath(os.path.join(self.config.output_dir, f"{image_path.stem}_video_results.json"))
                    annotated_video_path = os.path.abspath(os.path.join(self.config.output_dir, f"{image_path.stem}_annotated_video.mp4"))

                    # Save the masks for the video pipeline
                    np.save(video_mask_path, video_masks)

                    cmd = [
                        "python", video_script_path,
                        "--frames_path", os.path.abspath(video_frames_path),
                        "--mask_path", video_mask_path,
                        "--config_path", video_config_path,
                        "--output_path", video_output_path,
                        "--labels", *list(labels_to_rerun),
                        "--video_output_path", annotated_video_path
                    ]
                    
                    video_pipeline_dir = os.path.dirname(video_script_path)
                    subprocess.run(cmd, check=True, cwd=video_pipeline_dir)
                    
                    if os.path.exists(video_output_path):
                        with open(video_output_path, 'r') as f:
                            video_results = json.load(f)
                        
                        logger.info(f"Video pipeline results: {video_results}")

                        # Merge results
                        for obj_idx_str, result_data in video_results.items():
                            obj_idx = int(obj_idx_str)
                            
                            if obj_idx not in video_index_map:
                                logger.warning(f"Index {obj_idx} from video results not in video_index_map.")
                                continue
                            
                            original_obj_idx = video_index_map[obj_idx]
                            object_key = f"object_{original_obj_idx + 1}"

                            # Normalize video score to be comparable with image-based similarity
                            video_score = result_data['score']
                            # Normalize the video score to be in a comparable range (0-1)
                            normalized_score = video_score / 100.0
                            result_data['score'] = normalized_score
                            
                            if object_key in final_output:
                                existing_labels = {l['label']: l['score'] for l in final_output[object_key]['labels']}
                                if result_data['label'] not in existing_labels or result_data['score'] > existing_labels.get(result_data['label'], 0):
                                    final_output[object_key]['labels'] = [l for l in final_output[object_key]['labels'] if l['label'] != result_data['label']]
                                    final_output[object_key]['labels'].append({"label": result_data['label'], "score": round(result_data['score'], 4)})
                                    final_output[object_key]['labels'].sort(key=lambda item: item['score'], reverse=True)
                            else:
                                # This case handles objects identified in the video pipeline but not in the still image analysis
                                if original_obj_idx < len(detections.xyxy):
                                    final_output[object_key] = {
                                        "bbox": detections.xyxy[original_obj_idx].tolist(),
                                        "labels": [{"label": result_data['label'], "score": round(result_data['score'], 4)}]
                                    }
                                else:
                                    logger.warning(f"Object index {original_obj_idx} from video results is out of bounds for detections.")
                else:
                    logger.warning(f"Skipping video pipeline for labels {labels_to_rerun} because no segmentation masks were generated.")

            # --- Create and Save Final Highest Similarity Output ---
            if getattr(self.config.run_settings, 'save_highest_similarity_only', False):
                json_path_highest = os.path.join(self.config.output_dir, f"{image_path.stem}_highest_similarity.json")
                self._save_highest_similarity_output(final_output, json_path_highest)


            # Save annotated image
            annotated_image = image.copy()

            # Add labels to annotated image
            labels = []
            filtered_detections = sv.Detections.empty()
            if final_output:
                # If similarity scores are available, use the best label from the combined results
                filtered_indices = []
                for i in range(len(detections.xyxy)):
                    object_key = f"object_{i+1}"
                    if object_key in final_output:
                        object_data = final_output[object_key]
                        scores = object_data.get("labels", [])
                        if scores:
                            best_score_info = max(scores, key=lambda x: x['score'])
                            labels.append(f"{best_score_info['label']} ({best_score_info['score']:.2f})")
                            filtered_indices.append(i)
                
                if filtered_indices:
                    filtered_detections = sv.Detections(
                        xyxy=detections.xyxy[filtered_indices],
                        mask=detections.mask[filtered_indices] if detections.mask is not None else None,
                        confidence=detections.confidence[filtered_indices] if detections.confidence is not None else None,
                        class_id=detections.class_id[filtered_indices] if detections.class_id is not None else None,
                    )

            else:
                # Otherwise, use the labels directly from the detector
                if detections.class_id is not None:
                    labels = [
                        f"{self.label_candidates[class_id]} {confidence:0.2f}"
                        for class_id, confidence in zip(detections.class_id, detections.confidence)
                    ]
                else:
                    labels = [f"object_{i+1}" for i in range(len(detections.xyxy))]
                filtered_detections = detections

            if filtered_detections.xyxy.any():
                # --- Save Final Masks ---
                if filtered_detections.mask is not None:
                    output_name = image_path.stem
                    final_masks_path = os.path.join(self.config.output_dir, "masks", f"{output_name}_final_masks.npy")
                    np.save(final_masks_path, filtered_detections.mask)
                    logger.info(f"Saved final masks to {final_masks_path}")

                # --- Annotate based on config ---
                annotation_type = self.config.run_settings.annotation_type
                if annotation_type == 'mask' and filtered_detections.mask is not None:
                    annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
                    annotated_image = annotator.annotate(scene=annotated_image, detections=filtered_detections)
                    annotated_image = annotate_with_labels(annotated_image, filtered_detections.xyxy, labels)
                else: # Default to bounding boxes
                    annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
                    annotated_image = annotator.annotate(scene=annotated_image, detections=filtered_detections)
                    annotated_image = annotate_with_labels(annotated_image, filtered_detections.xyxy, labels)

            annotated_path = os.path.join(self.config.output_dir, f"{image_path.stem}_filtered.jpg")
            cv2.imwrite(annotated_path, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            logger.info(f"Saved filtered annotated image to {annotated_path}")

            # --- Generate annotated image with overlay-specific labels ---
            if self.overlay_labels:
                logger.info(f"Generating annotated image for overlay-specific labels: {self.overlay_labels}")
                
                overlay_annotated_image = image.copy()
                overlay_labels = []
                overlay_indices = []

                if final_output:
                    # Create a map from object_id to its index
                    object_key_to_index = {f"object_{i+1}": i for i in range(len(detections.xyxy))}

                    # Disambiguate assignments to get one label per object
                    best_matches = self._disambiguate_assignments(final_output)

                    for label, data in best_matches.items():
                        if label in self.overlay_labels:
                            obj_id = data['object_id']
                            if obj_id in object_key_to_index:
                                index = object_key_to_index[obj_id]
                                score = data['score']
                                
                                overlay_labels.append(f"{label} ({score:.2f})")
                                overlay_indices.append(index)

                if overlay_indices:
                    # Sort by index to keep detections and labels in order
                    if overlay_indices:
                        sorted_pairs = sorted(zip(overlay_indices, overlay_labels))
                        overlay_indices, overlay_labels = zip(*sorted_pairs)
                    
                    overlay_detections = sv.Detections(
                        xyxy=detections.xyxy[list(overlay_indices)],
                        mask=detections.mask[list(overlay_indices)] if detections.mask is not None else None,
                        confidence=detections.confidence[list(overlay_indices)] if detections.confidence is not None else None,
                        class_id=detections.class_id[list(overlay_indices)] if detections.class_id is not None else None,
                    )

                    # --- Annotate based on config ---
                    annotation_type = self.config.run_settings.annotation_type
                    if annotation_type == 'mask' and overlay_detections.mask is not None:
                        annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
                        overlay_annotated_image = annotator.annotate(
                            scene=overlay_annotated_image, detections=overlay_detections
                        )
                        overlay_annotated_image = annotate_with_labels(
                            overlay_annotated_image, overlay_detections.xyxy, list(overlay_labels)
                        )
                    else: # Default to bounding boxes
                        annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
                        overlay_annotated_image = annotator.annotate(
                            scene=overlay_annotated_image, detections=overlay_detections
                        )
                        overlay_annotated_image = annotate_with_labels(
                            overlay_annotated_image, overlay_detections.xyxy, list(overlay_labels)
                        )

                    overlay_annotated_path = os.path.join(self.config.output_dir, f"{image_path.stem}_overlay_annotated.jpg")
                    cv2.imwrite(overlay_annotated_path, cv2.cvtColor(overlay_annotated_image, cv2.COLOR_RGB2BGR))
                    logger.info(f"Saved overlay-annotated image to {overlay_annotated_path}")
                else:
                    logger.info("No objects found for the specified overlay labels.")

            # --- Generate Graph ---
            if getattr(self.config.run_settings, 'generate_graph', False):
                logger.info("Graph generation is enabled. Running graph generation pipeline...")
                
                final_labels_path = os.path.abspath(os.path.join(self.config.output_dir, f"{image_path.stem}_highest_similarity.json"))
                image_for_graph_path = os.path.abspath(annotated_path)

                if os.path.exists(final_labels_path) and os.path.exists(image_for_graph_path):
                    graph_script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'generate-graph', 'spatia-llava', 'main.py'))
                    graph_output_path = os.path.abspath(os.path.join(self.config.output_dir, f"{image_path.stem}_graph.json"))

                    cmd = [
                        "python", graph_script_path,
                        f"data.image_path={image_for_graph_path}",
                        f"data.labels_path={final_labels_path}",
                        f"data.output_path={graph_output_path}"
                    ]
                    
                    graph_pipeline_dir = os.path.dirname(graph_script_path)
                    logger.info(f"Running graph generation with command: {' '.join(cmd)}")
                    subprocess.run(cmd, check=True, cwd=graph_pipeline_dir)
                    logger.info(f"Graph generation complete. Output saved to {graph_output_path}")

                    # --- Save image with segmentation masks of objects in the final graph ---
                    logger.info("Saving image with segmentation masks of objects from the final graph...")
                    with open(final_labels_path, 'r') as f:
                        graph_data = json.load(f)

                    # Extract object_ids and their corresponding labels from the graph data
                    graph_objects = {data['object_id']: label for label, data in graph_data.items()}
                    object_key_to_index = {f"object_{i+1}": i for i in range(len(detections.xyxy))}

                    graph_indices = []
                    graph_labels = []

                    # Sort objects by their index to maintain order
                    sorted_graph_objects = sorted(graph_objects.items(), key=lambda item: object_key_to_index.get(item[0], float('inf')))

                    for obj_id, label in sorted_graph_objects:
                        if obj_id in object_key_to_index:
                            idx = object_key_to_index[obj_id]
                            graph_indices.append(idx)
                            graph_labels.append(label)
                    
                    if graph_indices and detections.mask is not None and max(graph_indices) < len(detections.mask):
                        # Create a new Detections object for the graph objects
                        graph_detections = sv.Detections(
                            xyxy=detections.xyxy[graph_indices],
                            mask=detections.mask[graph_indices]
                        )

                        # Create annotated image
                        graph_annotated_image = image.copy()
                        graph_annotated_image = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(
                            scene=graph_annotated_image,
                            detections=graph_detections
                        )
                        graph_annotated_image = annotate_with_labels(
                            image=graph_annotated_image,
                            boxes=graph_detections.xyxy,
                            labels=graph_labels
                        )

                        # Save the image
                        graph_image_path = os.path.join(self.config.output_dir, f"{image_path.stem}_graph_objects_mask.jpg")
                        cv2.imwrite(graph_image_path, cv2.cvtColor(graph_annotated_image, cv2.COLOR_RGB2BGR))
                        logger.info(f"Saved image with graph object masks to {graph_image_path}")
                    else:
                        logger.warning("Could not generate image with graph object masks. No valid masks or indices found for graph objects.")
                else:
                    logger.warning(f"Skipping graph generation for {image_path.name}. Missing required files.")
                    logger.warning(f"Looked for: labels='{final_labels_path}', image='{image_for_graph_path}'")
            else:
                # --- Save image with segmentation masks of objects in the final graph ---
                logger.info("Saving image with segmentation masks of objects from the final graph...")
                final_labels_path = os.path.abspath(os.path.join(self.config.output_dir, f"{image_path.stem}_highest_similarity.json"))
                with open(final_labels_path, 'r') as f:
                    graph_data = json.load(f)

                # Extract object_ids and their corresponding labels from the graph data
                graph_objects = {data['object_id']: label for label, data in graph_data.items()}
                object_key_to_index = {f"object_{i+1}": i for i in range(len(detections.xyxy))}

                graph_indices = []
                graph_labels = []

                # Sort objects by their index to maintain order
                sorted_graph_objects = sorted(graph_objects.items(), key=lambda item: object_key_to_index.get(item[0], float('inf')))

                for obj_id, label in sorted_graph_objects:
                    if obj_id in object_key_to_index:
                        idx = object_key_to_index[obj_id]
                        graph_indices.append(idx)
                        graph_labels.append(label)
                
                if graph_indices and detections.mask is not None and max(graph_indices) < len(detections.mask):
                    # Create a new Detections object for the graph objects
                    graph_detections = sv.Detections(
                        xyxy=detections.xyxy[graph_indices],
                        mask=detections.mask[graph_indices]
                    )

                    # Create annotated image
                    graph_annotated_image = image.copy()
                    graph_annotated_image = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(
                        scene=graph_annotated_image,
                        detections=graph_detections
                    )
                    graph_annotated_image = annotate_with_labels(
                        image=graph_annotated_image,
                        boxes=graph_detections.xyxy,
                        labels=graph_labels
                    )

                    # Save the image
                    graph_image_path = os.path.join(self.config.output_dir, f"{image_path.stem}_graph_objects_mask.jpg")
                    cv2.imwrite(graph_image_path, cv2.cvtColor(graph_annotated_image, cv2.COLOR_RGB2BGR))
                    logger.info(f"Saved image with graph object masks to {graph_image_path}")
                else:
                    logger.warning("Could not generate image with graph object masks. No valid masks or indices found for graph objects.")

        logger.info("All images processed.")

    def detection_and_segmentation_pipeline(self, workflow_name: str):
        """
        Runs a pipeline that performs detection and segmentation, and saves the outputs
        in a specific format.
        - Upscaled frames in 'output/frames'
        - Cropped object images in 'output/objects/{episode_name}'
        - Masks as .npy in 'output/masks' for the first frame of each episode
        - Bounding boxes as .npy in 'output/bboxes' for the first frame of each episode
        """
        self._load_models(workflow_name)

        output_dir = Path(self.config.output_dir)
        frames_dir = output_dir / "frames"
        masks_dir = output_dir / "masks"
        bboxes_dir = output_dir / "bboxes"
        objects_dir = output_dir / "objects"

        frames_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        bboxes_dir.mkdir(parents=True, exist_ok=True)
        objects_dir.mkdir(parents=True, exist_ok=True)

        if not self.detector or not self.segmenter:
            logger.error("This pipeline requires a detector and a segmenter in the workflow.")
            return

        image_paths = list(Path(self.config.image_dir).rglob("*.jpg")) + \
                      list(Path(self.config.image_dir).rglob("*.png"))

        def sort_key(path):
            # Extracts numbers from the path for natural sorting of episodes and frames
            episode_name = path.parent.name
            frame_stem = path.stem
            
            episode_key = [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', episode_name)]
            frame_key = [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', frame_stem)]
            
            return episode_key, frame_key

        image_paths.sort(key=sort_key)
        logger.info(f"Found {len(image_paths)} images for detection and segmentation.")

        processed_episodes = set()
        for i, image_path in enumerate(tqdm(image_paths, desc="Detection and Segmentation")):
            if self.config.run_settings.run_on_first_frame_only and i > 0:
                logger.info("Processing only the first frame as per config.")
                break
            logger.info(f"Processing {image_path.name}...")
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            processed_image = image
            pil_image_to_save = Image.fromarray(image)

            if self.preprocessor:
                logger.info("Preprocessing image...")
                pil_image = Image.fromarray(image)
                upscaled_pil_image = self.preprocessor.preprocess(pil_image)
                processed_image = np.array(upscaled_pil_image)
                pil_image_to_save = upscaled_pil_image

            # --- Save Frame ---
            frame_name = f"{i:03d}"
            frame_path = frames_dir / f"{frame_name}.png"
            pil_image_to_save.save(frame_path)
            logger.info(f"Saved frame to {frame_path}")

            episode_name = image_path.parent.name
            if episode_name in processed_episodes:
                logger.info(f"Skipping detection/segmentation for {image_path.name} (episode {episode_name} already processed).")
                continue

            # --- Detection & Segmentation for first frame of episode ---
            logger.info(f"Running detection/segmentation for first frame of {episode_name}...")
            
            # --- Detection ---
            logger.info("Detecting objects...")
            detections = self.detector.predict(image=processed_image, classes=self.label_candidates)
            if len(detections.xyxy) == 0:
                logger.warning(f"No detections for {image_path.name}")
                continue

            detections = detections.with_nms(threshold=self.config.run_settings.nms_threshold, class_agnostic=True)
            if len(detections.xyxy) == 0:
                logger.warning(f"No detections for {image_path.name} after NMS")
                continue
            logger.info(f"Detected {len(detections.xyxy)} objects in {image_path.name} after NMS")

            # --- Segmentation ---
            logger.info("Segmenting objects...")
            detections.mask = self.segmenter.segment(
                image=processed_image,
                boxes=detections.xyxy
            )
            if detections.mask is None or len(detections.mask) == 0:
                logger.warning(f"Segmentation failed for {image_path.name}")
                continue
            logger.info(f"Generated {len(detections.mask)} masks.")

            # --- Save cropped objects and JSON data ---
            episode_objects_dir = objects_dir / episode_name
            episode_objects_dir.mkdir(parents=True, exist_ok=True)
            
            output_data = []
            for idx, (mask, box) in enumerate(zip(detections.mask, detections.xyxy)):
                # Save cropped image
                crop = crop_and_mask(processed_image, mask, box)
                crop_path = episode_objects_dir / f"object_{idx+1}.png"
                crop.save(crop_path)

                # Add data to list for JSON output
                output_data.append({
                    "object_id": idx + 1,
                    "bbox": box.tolist()
                })
            logger.info(f"Saved {len(detections.mask)} cropped objects to {episode_objects_dir}")

            # Save JSON file
            output_name = episode_name
            json_path = masks_dir.parent / f"{output_name}_bbox_data.json"
            with open(json_path, "w") as f:
                json.dump(output_data, f, indent=2)
            logger.info(f"Saved bounding box data to {json_path}")

            # --- Save Masks ---
            masks_path = masks_dir / f"{output_name}_masks.npy"
            np.save(masks_path, detections.mask)
            logger.info(f"Saved masks to {masks_path}")

            processed_episodes.add(episode_name)

        logger.info("Detection and segmentation pipeline finished.")







if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the object detection pipeline for a specific episode.")
    parser.add_argument("--episode", type=str, help="Episode number to process (e.g., '00001'). Overrides the config file setting.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to the config file.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.episode:
        config.episode_number = args.episode
        logger.info(f"Overriding episode number with command-line argument: {config.episode_number}")

    pipeline = Pipeline(config)
    
    workflow = config.run_settings.workflow
    pipeline_to_run = config.run_settings.pipeline

    if pipeline_to_run == "full":
        pipeline.run(workflow)
    elif pipeline_to_run == "detection_and_segmentation":
        pipeline.detection_and_segmentation_pipeline(workflow)
    else:
        logger.error(f"Unknown pipeline: {pipeline_to_run}")