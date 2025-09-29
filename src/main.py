# frame_service.py
import io
import os
import json
import sys
import subprocess
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import cv2
from PIL import Image
import logging

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

import supervision as sv
from omegaconf import OmegaConf

# --- repo imports ---
from src.core.config_loader import load_config, Config
from src.core.utils import crop_and_mask, annotate_with_labels
from src.core.pipeline import Pipeline  # uses cfg.run_settings.workflow

# --- tracker import ---
pipeline_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pipeline_dir))
from src.video_tracking.video_tracker_frame_by_frame import VideoTrackerStateful

# --- speedups / device ---
import torch
import time
try:
    import orjson as _jsonlib
    _json_dumps = lambda obj: _jsonlib.dumps(obj).decode("utf-8")
    _json_loads = _jsonlib.loads
except Exception:
    import json as _jsonlib
    _json_dumps = _jsonlib.dumps
    _json_loads = _jsonlib.loads

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_INFERENCE_KW = dict()  # keep in one place in case you want to tweak
SAVE_DEBUG_IMAGES = False  # keep False for max speed; set True if you want artifacts on disk

# Reuse annotators rather than re-creating each call
BOX_ANNOTATOR = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
MASK_ANNOTATOR = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
# ==== FAST GEMINI SINGLETON (no file I/O) ====
try:
    import google.generativeai as genai
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False

GEMINI_MODEL = None
USE_NATURAL_PREFIX = True   # set True for plain-language hints (better zero-shot for many VLMs)

def _ensure_gemini_model():
    """Lazy init a single Gemini model instance."""
    global GEMINI_MODEL
    if GEMINI_MODEL is not None:
        return GEMINI_MODEL
    if not _HAS_GEMINI:
        print("Gemini not installed")
        return None
    # api_key = os.environ.get("GEMINI_API_KEY", None)
    # try:
    #     api_key = api_key or getattr(getattr(CFG, "credentials", object()), "gemini_api_key", None)
    # except Exception:
    #     print("No Gemini API key found in config")
    #     pass
    # if not api_key:
    #     print("No Gemini API key found in env or config")
    #     return None
    genai.configure(api_key="AIzaSyB46Y3XNvQFeYiEwB-2UA9-uylWeZV2N78")
    GEMINI_MODEL = genai.GenerativeModel("models/gemini-1.5-flash")
    return GEMINI_MODEL

def _safe_json_parse(text: str):
    try:
        return json.loads(text)
    except Exception:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except Exception:
                return None
        return None

def _unknown_prefix():
    if USE_NATURAL_PREFIX:
        return (
            "Spatial hints:\n"
            "- Bowl relative to robot: unknown.\n"
            "- Bowl relative to plate: unknown.\n"
            "- Move towards: unknown.\n"
        )
    return "Look at the image carefully. The plate and the bowl are highlighed in bounding boxes. You have to put the bowl on the plate. Here are the spatial hints: BOWL_ROBOT=unknown; BOWL_PLATE=unknown; MOVE=unknown; [/SPATIAL]\n"

def _build_prefix(br: str, bp: str, mv: str):
    br = (br or "unknown").lower()
    bp = (bp or "unknown").lower()
    mv = (mv or "unknown").lower()
    if USE_NATURAL_PREFIX:
        return (
            f" The bowl is {br} of the robot."
            f" The bowl is {bp} of the plate."
            f" To keep the bowl on plate, move towards {mv}."
        )
    return f"Look at the image carefully. The plate and the bowl are highlighed in bounding boxes. You have to put the bowl on the plate. Here are the spatial hints: [SPATIAL] BOWL_ROBOT={br}; BOWL_PLATE={bp}; MOVE={mv}; [/SPATIAL]\n"

def generate_spatial_prefix_from_annotated_image(pil_img: Image.Image) -> str:
    """
    DIRECTLY uses your already-annotated image (in-memory PIL Image).
    Returns a tiny InSpire-style prefix string.
    """
    # print("GENERATING PREFIXXESSSSSSSSSSSSSSSSS")
    gem = _ensure_gemini_model()
    if gem is None:
        return _unknown_prefix()

    prompt = (
        "You are given an image where the ROBOT, BOWL, and PLATE are already annotated/highlighted.\n"
        "Task: The robot must pick up the bowl and place it on the plate.\n\n"
        "Answer ONLY in valid minified JSON, no explanation:\n"
        "{\n"
        '  "bowl_vs_robot_direction": "<left|right|front|back|unknown>",\n'
        '  "bowl_vs_plate_direction": "<left|right|front|back|on|unknown>",\n'
        '  "recommended_move_direction": "<left|right|front|back|none|unknown>"\n'
        "}\n"
    )
    try:
        resp = gem.generate_content([prompt, pil_img])
        # print("resp from gemini:", resp)
        text = (getattr(resp, "text", "") or "").strip()
        # print("Gemini raw text:", text)
        parsed = _safe_json_parse(text)
        # print("Gemini parsed:", parsed)
        if not isinstance(parsed, dict):
            return _unknown_prefix()
        br = parsed.get("bowl_vs_robot_direction", "unknown")
        bp = parsed.get("bowl_vs_plate_direction", "unknown")
        mv = parsed.get("recommended_move_direction", "unknown")
        return _build_prefix(br, bp, mv)
    except Exception as e:
        # print("FFFFFAAAAAAAAAAAIIIIIIIIIILLLLLLLLLLLL")
        logging.getLogger(__name__).error(f"Gemini prefix error: {e}")
        return _unknown_prefix()




# ----------------- Globals -----------------
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
CFG: Config = load_config(str(CONFIG_PATH))

PIPE = Pipeline(CFG)
WF = getattr(getattr(CFG, "run_settings", object()), "workflow", None)
if WF and WF != "tracking_only":
    PIPE._load_models(WF)

# Keep session state (including trackers) in memory
SESSION_STATE: Dict[str, Dict[str, Any]] = {}


# --- Pre-load models and configs to optimize ---

# Tracker config
def _absolute_checkpoints(cfg_yaml):
    """Make checkpoint paths absolute."""
    cfg_dir = Path(__file__).resolve().parent / "video_tracking"
    for k, v in cfg_yaml.checkpoints.items():
        if isinstance(v, str) and not os.path.isabs(v):
            cfg_yaml.checkpoints[k] = str((cfg_dir / v).resolve())

VIDEO_CFG_PATH = Path(__file__).resolve().parent / "video_tracking" / "config.yaml"
VIDEO_CFG = OmegaConf.load(VIDEO_CFG_PATH)
_absolute_checkpoints(VIDEO_CFG)


# NLP Models for label extraction
SPACY_NLP = None
FLAN_TOKENIZER = None
FLAN_MODEL = None

def load_nlp_models(cfg: Config):
    """Load NLP models based on config settings to avoid reloading on each request."""
    global SPACY_NLP, FLAN_TOKENIZER, FLAN_MODEL
    source = getattr(getattr(cfg, "label_extraction", object()), "source", "combined")

    if source in ("spacy", "combined"):
        import spacy
        print("Loading spaCy model...")
        try:
            SPACY_NLP = spacy.load("en_core_web_trf")
        except OSError:
            print("`en_core_web_trf` not found. Downloading...")
            from spacy.cli import download
            download("en_core_web_trf")
            SPACY_NLP = spacy.load("en_core_web_trf")
        except Exception:
            print("Falling back to `en_core_web_sm`.")
            try:
                SPACY_NLP = spacy.load("en_core_web_sm")
            except OSError:
                print("`en_core_web_sm` not found. Downloading...")
                from spacy.cli import download
                download("en_core_web_sm")
                SPACY_NLP = spacy.load("en_core_web_sm")
        print("spaCy model loaded.")

    if source in ("flan", "combined"):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        print("Loading FLAN-T5 model...")
        model_name = "google/flan-t5-base"
        FLAN_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        FLAN_MODEL = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("FLAN-T5 model loaded.")

load_nlp_models(CFG)


# ----------------- Helpers -----------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def save_npy(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), arr)
    return str(path)


def extract_labels_from_prompt(prompt: str, cfg: Config) -> List[str]:
    """Extract labels from natural-language prompt using pre-loaded spaCy and/or FLAN models."""
    custom = getattr(getattr(cfg, "run_settings", object()), "labels", []) or []
    mode = getattr(getattr(cfg, "label_extraction", object()), "mode", "append")
    source = getattr(getattr(cfg, "label_extraction", object()), "source", "combined")

    final_labels = set(custom) if (mode == "append" and custom) else set()
    if mode == "replace" and custom:
        return list(dict.fromkeys(custom))

    spacy_labels, flan_labels = set(), set()
    if source in ("spacy", "combined"):
        if SPACY_NLP:
            doc = SPACY_NLP(prompt)
            spacy_labels = {chunk.text.strip() for chunk in doc.noun_chunks if chunk.text.strip()}
        else:
            print("Warning: spaCy model not loaded, but source is 'spacy' or 'combined'.")

    if source in ("flan", "combined"):
        if FLAN_TOKENIZER and FLAN_MODEL:
            q = f"List all objects mentioned in this instruction: {prompt}"
            inputs = FLAN_TOKENIZER(q, return_tensors="pt")
            out = FLAN_MODEL.generate(**inputs, max_new_tokens=48)
            text = FLAN_TOKENIZER.decode(out[0], skip_special_tokens=True)
            flan_labels = {s.strip() for s in text.split(",") if s.strip()}
        else:
            print("Warning: FLAN-T5 model not loaded, but source is 'flan' or 'combined'.")

    extracted = (
        spacy_labels if source == "spacy"
        else flan_labels if source == "flan"
        else (spacy_labels | flan_labels)
    )

    final_labels |= extracted
    return list(dict.fromkeys([s for s in final_labels if s]))


# def build_relations_text(graph_json, prompt) -> Optional[str]:
#     """Convert graph JSON into a concise relations string."""
#     output = "In the image the robot, bowl and plate are shown in the bounding boxes."
#     for d in graph_json:
#         if isinstance(d, dict):
#             output += f" {d.get('predicate', '')}"
    
#     output += " Now, pick up the bowl and place it on the plate."
#     print(f"------------- Relations Text: {output}")
#     return output


# ----------------- FIRST FRAME -----------------
def first_frame_api(image: Image.Image, prompt: str, episode_num) -> Dict[str, str]:
    # --- use global PIPE instead of reloading ---
    session_id = str(episode_num)
    SESSION_STATE[session_id] = {}

    out_dir = Path("/home/a50047777/LIBERO/openvla/experiments/robot/libero/spatial_episode_outputs") / f"episode_{episode_num}"
    # --- Conditional saving for debugging ---
    if SAVE_DEBUG_IMAGES:
        ensure_dir(out_dir)
        masks_dir = out_dir / "masks"
        bboxes_dir = out_dir / "bboxes"
        ensure_dir(masks_dir)
        ensure_dir(bboxes_dir)

        # --- Save initial prompt immediately for debugging ---
        prompt_path = out_dir / "first_frame_prompt.txt"
        with open(prompt_path, "w") as f:
            f.write(prompt)
        image.save(out_dir / "first_frame_original.jpg")  # save original image

    img_np = pil_to_np(image)

    # --- Initialize session state with defaults ---
    SESSION_STATE[session_id]["initial_masks"] = np.zeros((0, *img_np.shape[:2]), dtype=bool)
    SESSION_STATE[session_id]["ordered_labels"] = []
    SESSION_STATE[session_id]["first_frame_image"] = img_np.copy()
    SESSION_STATE[session_id]["image_shape"] = {"h": img_np.shape[0], "w": img_np.shape[1]}

    # --- extract labels from prompt ---
    labels = extract_labels_from_prompt(prompt, CFG)
    if labels:
        PIPE.label_candidates = labels
    # print(f"Extracted labels from prompt: {labels}")

    # --- Preprocess / Upscale ---
    if PIPE.preprocessor:
        pil_img = Image.fromarray(img_np)
        upscaled = PIPE.preprocessor.preprocess(pil_img)
        img_np = np.array(upscaled)
    if SAVE_DEBUG_IMAGES:
        Image.fromarray(img_np).save(out_dir / "first_frame_upscaled.jpg")

    # --- Detect ---
    annotated_path = out_dir / "first_frame_annotated.jpg"
    detections = PIPE.detector.predict(image=img_np, classes=PIPE.label_candidates)
    detections = detections.with_nms(
        threshold=CFG.run_settings.nms_threshold, class_agnostic=True
    )

    if len(detections.xyxy) == 0:
        # This is a terminal state. If not saving, still save final annotated image.
        ensure_dir(out_dir)
        cv2.imwrite(str(annotated_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        # No need to set session state here, it's already defaulted to empty.
        if SAVE_DEBUG_IMAGES:
            labels_json_path = out_dir / "first_frame_highest_similarity.json"
            with open(labels_json_path, "w") as f:
                json.dump({}, f)
            masks_path = out_dir / "masks" / "first_frame_masks.npy"
            save_npy(masks_path, np.zeros((0, *img_np.shape[:2]), dtype=bool))
        return {"annotated_image_path": str(annotated_path), "output_prompt": prompt}

    detections.xyxy = np.atleast_2d(detections.xyxy)
    if detections.confidence is not None:
        detections.confidence = np.atleast_1d(detections.confidence)
    if detections.class_id is not None:
        detections.class_id = np.atleast_1d(detections.class_id)

    # print(f"Detected {len(detections.xyxy)} objects.")
    det_annotated_image = BOX_ANNOTATOR.annotate(
        scene=img_np.copy(), detections=detections
    )
    det_annotated_image = annotate_with_labels(
        det_annotated_image, detections.xyxy, [f"object_{i+1}" for i in range(len(detections.xyxy))]
    )
    if SAVE_DEBUG_IMAGES:
        ensure_dir(out_dir)
        cv2.imwrite(str(annotated_path), cv2.cvtColor(det_annotated_image, cv2.COLOR_RGB2BGR))

    # --- Segment ---
    if PIPE.segmenter:
        detections.mask = PIPE.segmenter.segment(image=img_np, boxes=detections.xyxy)
        seg_annotated_image = MASK_ANNOTATOR.annotate(
            scene=img_np.copy(), detections=detections
        )
        seg_annotated_image = annotate_with_labels(
            seg_annotated_image, detections.xyxy, [f"object_{i+1}" for i in range(len(detections.xyxy))]
        )
        if SAVE_DEBUG_IMAGES:
            ensure_dir(out_dir)
            cv2.imwrite(str(out_dir / "first_frame_segmented.jpg"), cv2.cvtColor(seg_annotated_image, cv2.COLOR_RGB2BGR))

    # --- Similarity ---
    final_output: Dict[str, Any] = {}
    json_output: Dict[str, Any] = {}

    if PIPE.similarity_models and detections.mask is not None:
        masks = detections.mask
        boxes = detections.xyxy
        if isinstance(masks, np.ndarray) and masks.ndim == 2:
            masks = [masks]
        if isinstance(boxes, np.ndarray) and boxes.ndim == 1:
            boxes = [boxes]

        for idx, (mask, box) in enumerate(zip(masks, boxes)):
            crop = crop_and_mask(img_np, mask, box)
            key = f"object_{idx+1}"
            json_output[key] = {"bbox": box.tolist(), "similarity": {}}
            for model_name, model in PIPE.similarity_models.items():
                result = model.compute_similarity(image=crop, labels=PIPE.label_candidates)
                # normalize result into list[{"label","score"}]
                if isinstance(result, list) and len(result) == 1 and isinstance(result[0], (list, np.ndarray)):
                    result = result[0]
                if isinstance(result, dict):
                    scores = [{"label": lbl, "score": float(round(score, 4))}
                              for lbl, score in result.items()]
                elif isinstance(result, tuple) and len(result) == 2:
                    labels_list, scores_list = result
                    scores = [{"label": lbl, "score": float(round(s, 4))}
                              for lbl, s in zip(labels_list, scores_list)]
                elif isinstance(result, list) and all(isinstance(x, (float, int, np.number)) for x in result):
                    scores = [{"label": lbl, "score": float(round(s, 4))}
                              for lbl, s in zip(PIPE.label_candidates, result)]
                elif isinstance(result, list) and all(isinstance(x, dict) for x in result):
                    scores = result
                elif isinstance(result, list) and all(isinstance(x, (tuple, list)) and len(x) == 2 for x in result):
                    # Handles list of (label, score) pairs
                    scores = [{"label": str(lbl), "score": float(round(score, 4))} for lbl, score in result]
                else:
                    raise TypeError(f"Unexpected similarity output format: {result}")
                json_output[key]["similarity"][model_name] = scores

        # average across models
        all_avg = {}
        for key, obj in json_output.items():
            avg = {}
            for lbl in PIPE.label_candidates:
                vals = []
                for m in PIPE.similarity_models.keys():
                    for s in obj["similarity"].get(m, []):
                        if s["label"] == lbl:
                            vals.append(s["score"])
                if vals:
                    avg[lbl] = sum(vals) / len(vals)
            if avg:
                all_avg[key] = {"bbox": obj["bbox"], "scores": avg}

        for key, data in all_avg.items():
            sorted_labels = sorted(data["scores"].items(), key=lambda x: x[1], reverse=True)
            final_output[key] = {
                "bbox": data["bbox"],
                "labels": [{"label": lbl, "score": float(round(score, 4))} for lbl, score in sorted_labels],
            }
        # print(final_output)

    # --- Save bboxes always ---
    if SAVE_DEBUG_IMAGES:
        ensure_dir(out_dir / "bboxes")
        bboxes_path = out_dir / "bboxes" / "first_frame_bboxes.npy"
        np.save(str(bboxes_path), np.asarray(detections.xyxy))

    # Shape is already saved in SESSION_STATE


    # --- highest similarity json ---
    if final_output and SAVE_DEBUG_IMAGES:
        ensure_dir(out_dir)
        labels_json_path = out_dir / "first_frame_highest_similarity.json"
        best_map = PIPE._disambiguate_assignments(final_output)
        best_json = {
            lbl: {"object_id": v["object_id"], "score": float(round(v["score"], 4)), "bbox": v["bbox"]}
            for lbl, v in best_map.items()
        }
        with open(labels_json_path, "w") as f:
            json.dump(best_json, f, indent=2)

    # --- Overlay (this is what we SAVE for tracking) ---
    overlay_annotated_path = None
    if PIPE.overlay_labels:
        overlay_labels_draw, overlay_indices = [], []
        if final_output:
            obj_map = {f"object_{i+1}": i for i in range(len(detections.xyxy))}
            best_matches = PIPE._disambiguate_assignments(final_output)
            for label, data in best_matches.items():
                if label in PIPE.overlay_labels:
                    idx = obj_map.get(data["object_id"])
                    if idx is not None:
                        overlay_labels_draw.append(f"{label} ({data['score']:.2f})")
                        overlay_indices.append(idx)

        if overlay_indices:
            overlay_indices, overlay_labels_draw = zip(*sorted(zip(overlay_indices, overlay_labels_draw)))
            overlay_indices = list(overlay_indices)
            overlay_labels_draw = list(overlay_labels_draw)

            # --- SAVE the ordered labels for next_frame (in memory) ---
            ordered_labels = [label.split(" (")[0] for label in overlay_labels_draw]
            SESSION_STATE[session_id]["ordered_labels"] = ordered_labels
            if SAVE_DEBUG_IMAGES:
                ensure_dir(out_dir)
                ordered_labels_path = out_dir / "first_frame_ordered_labels.json"
                with open(ordered_labels_path, "w") as f:
                    json.dump(ordered_labels, f)

            overlay_xyxy = np.atleast_2d(detections.xyxy[overlay_indices])
            overlay_mask = None
            if detections.mask is not None:
                overlay_mask = np.stack([detections.mask[i] for i in overlay_indices], axis=0)

            overlay_detections = sv.Detections(
                xyxy=overlay_xyxy,
                mask=overlay_mask,
                confidence=detections.confidence[overlay_indices] if detections.confidence is not None else None,
                class_id=detections.class_id[overlay_indices] if detections.class_id is not None else None,
            )

            # --- SAVE overlay masks for tracking (in memory) ---
            if overlay_mask is not None:
                SESSION_STATE[session_id]["initial_masks"] = overlay_mask
                if SAVE_DEBUG_IMAGES:
                    ensure_dir(out_dir / "masks")
                    overlay_masks_path = out_dir / "masks" / "first_frame_masks.npy"
                    save_npy(overlay_masks_path, overlay_mask)

            # annotate overlay
            annot_type = getattr(CFG.run_settings, "annotation_type", "box")
            overlay_annotated_image = img_np.copy()
            if annot_type == "mask" and overlay_detections.mask is not None:
                overlay_annotated_image = MASK_ANNOTATOR.annotate(scene=overlay_annotated_image, detections=overlay_detections)
            else:
                overlay_annotated_image = BOX_ANNOTATOR.annotate(scene=overlay_annotated_image, detections=overlay_detections)

            overlay_annotated_image = annotate_with_labels(overlay_annotated_image, overlay_detections.xyxy, overlay_labels_draw)
            overlay_annotated_path = out_dir / "first_frame_overlay_annotated.jpg"
            ensure_dir(out_dir)
            cv2.imwrite(str(overlay_annotated_path), cv2.cvtColor(overlay_annotated_image, cv2.COLOR_RGB2BGR))

    # --- Graph Generation ---
    # graph_json_path = out_dir / "first_frame_graph.json"
    # annotated_image_for_graph = overlay_annotated_path if overlay_annotated_path else annotated_path

    # labels_json_for_graph = None
       
    # overlay_labels_data = {
    #     lbl: data for lbl, data in best_json.items() if lbl in PIPE.overlay_labels
    # }

    # if overlay_labels_data:
    #     overlay_labels_json_path = out_dir / "first_frame_overlay_labels.json"
    #     with open(overlay_labels_json_path, "w") as f:
    #         json.dump(overlay_labels_data, f, indent=2)
    #     labels_json_for_graph = overlay_labels_json_path

    
    # if labels_json_for_graph and labels_json_for_graph.exists():
    #     graph_script_path = (
    #         Path(__file__).resolve().parent / ".." / "generate-graph" / "spatia-llava" / "main.py"
    #     ).resolve()
    #     cmd = [
    #         "python",
    #         str(graph_script_path),
    #         f"data.image_path={str(annotated_image_for_graph)}",
    #         f"data.labels_path={str(labels_json_for_graph)}",
    #         f"data.output_path={str(graph_json_path)}",
    #         f"filter_relationships.enabled=False",  # Disable filtering for now
    #     ]
    #     try:
    #         subprocess.run(cmd, check=True, cwd=str(graph_script_path.parent))
    #     except (subprocess.CalledProcessError, FileNotFoundError) as e:
    #         print(f"Graph generation failed: {e}")
    #         graph_json_path = None
    # else:
    #     graph_json_path = None

    # # --- Compose output prompt: original prompt + relations from graph ---
    # # output_prompt = prompt
    # # if graph_json_path and graph_json_path.exists():
    # #     try:
    # with open(graph_json_path, "r") as f:
    #     graph_data = json.load(f)
    # print("---------Graph Data---------", graph_data)
    # output_prompt = build_relations_text(graph_data, prompt)
    # if rel_text:
    #     output_prompt = rel_text + prompt
        # except (json.JSONDecodeError, FileNotFoundError) as e:
        #     print(f"Error reading graph json for first_frame: {e}")

    annotated_pil = Image.fromarray(overlay_annotated_image)
    prefix = generate_spatial_prefix_from_annotated_image(annotated_pil)
    if annot_type == 'bbox':
        con = "Look at the image carefully. The plate and the bowl are highlighted in bounding boxes. You have to put the bowl on the plate. Here are the spatial hints: "
    else:
        con = "Look at the image carefully. The plate and the bowl are shown in colorful masks. You have to put the bowl on the plate. Here are the spatial hints: "
    output_prompt = con + prefix + ' Now, ' + prompt

    # output_prompt = "Hints: You (robot), plate and bowl are shown in bounding boxes in the image. The plate is in front of you and behind the bowl. Now, " + prompt
    return {
        "annotated_image_path": str(overlay_annotated_path if overlay_annotated_path else annotated_path),
        "output_prompt": output_prompt,
    }




# ----------------- NEXT FRAME -----------------
# def next_frame_api(image: Image.Image, prompt: str, session_id: str = "default", step_idx: int = 0) -> Dict[str, str]:
    # --- Load models on first call ---
    # if not PIPE.models_loaded:
    #     PIPE._load_models("tracking_only")

    # out_dir = Path("/home/a50047777/LIBERO/openvla/experiments/robot/libero/spatial_episode_outputs") / f"episode_{session_id}"
    # ensure_dir(out_dir)
    # annotated_dir = out_dir / "annotated_frames"
    # ensure_dir(annotated_dir)

    # img_np = pil_to_np(image)

    # # Always run preprocessing
    # if PIPE.preprocessor:
    #     img_np = np.array(PIPE.preprocessor.preprocess(Image.fromarray(img_np)))

    # # --- On skipped steps, just save upscaled image and return original prompt ---
    # interval = getattr(CFG.run_settings, "next_frame_interval", 1)
    # if interval > 1 and (step_idx - 10) % interval != 0:
    #     annotated_path = annotated_dir / f"next_frame_annotated_{step_idx:05d}.jpg"
    #     cv2.imwrite(str(annotated_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    #     return {"annotated_image_path": str(annotated_path), "output_prompt": prompt}

    # # --- FULL PROCESSING LOGIC FOR INTERVAL FRAMES ---
    # masks_path = out_dir / "masks" / "first_frame_masks.npy"
    # if not (masks_path.exists()):
    #     raise RuntimeError("Missing masks from first_frame_api")

    # initial_masks = np.load(str(masks_path), allow_pickle=True)
    # if initial_masks.ndim == 2:
    #     initial_masks = initial_masks[None, ...]
    # initial_masks = initial_masks.astype(bool)

    # # --- LOAD the ordered labels saved from first_frame ---
    # ordered_labels_path = out_dir / "first_frame_ordered_labels.json"
    # if ordered_labels_path.exists():
    #     with open(ordered_labels_path, "r") as f:
    #         overlay_labels = json.load(f)
    # else:
    #     # Fallback for older runs; might be incorrect order
    #     print("Warning: `first_frame_ordered_labels.json` not found. Using labels from config.")
    #     overlay_labels = PIPE.overlay_labels or []

    # if initial_masks.size == 0 or not overlay_labels:
    #     annotated_path = out_dir / "annotated_frames" / f"next_frame_annotated_{step_idx:05d}.jpg"
    #     cv2.imwrite(str(annotated_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    #     return {"annotated_image_path": str(annotated_path), "output_prompt": prompt}

    # def _load_first_frame_img():
    #     path = out_dir / "first_frame_upscaled.jpg"
    #     if not path.exists():
    #         path = out_dir / "first_frame_original.jpg"
    #     return pil_to_np(Image.open(path))

    # # --- Tracker reused from memory instead of pickled ---
    # if session_id not in TRACKERS:
    #     tracker = VideoTrackerStateful(VIDEO_CFG)
    #     tracker.initialize(_load_first_frame_img(), initial_masks)
    #     TRACKERS[session_id] = tracker
    #     tracked_masks = initial_masks
    # else:
    #     tracker = TRACKERS[session_id]
    #     tracked_label_mask = tracker.track_frame(img_np)
    #     max_id = int(tracked_label_mask.max())
    #     tracked_masks = np.array([tracked_label_mask == i for i in range(1, max_id + 1)], dtype=bool) if max_id > 0 else np.zeros((0, img_np.shape[0], img_np.shape[1]), dtype=bool)

    # bboxes = []
    # for mask in tracked_masks:
    #     ys, xs = np.where(mask)
    #     bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 0, 0])
    # bboxes = np.array(bboxes, dtype=int)

    # detections = sv.Detections(xyxy=bboxes, mask=tracked_masks)

    # annotation_type = getattr(CFG.run_settings, "annotation_type", "box")
    # if annotation_type == "mask" and detections.mask is not None:
    #     annotator = MASK_ANNOTATOR
    # else:
    #     annotator = BOX_ANNOTATOR

    # annotated = annotator.annotate(scene=img_np.copy(), detections=detections)
    # annotated = annotate_with_labels(annotated, bboxes, overlay_labels[:len(bboxes)])

    # annotated_path = out_dir / "annotated_frames" / f"next_frame_annotated_{step_idx:05d}.jpg"
    # cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    # # --- Create labels json for graph generation ---
    # # overlay_labels_data = {
    # #     label: {"bbox": bbox.tolist()}
    # #     for label, bbox in zip(overlay_labels, bboxes)
    # # }
    
    # # labels_json_for_graph_path = None
    # # if overlay_labels_data:
    # #     labels_json_for_graph_path = out_dir / f"next_frame_overlay_labels_{step_idx:05d}.json"
    # #     with open(labels_json_for_graph_path, "w") as f:
    # #         json.dump(overlay_labels_data, f, indent=2)

    # # # --- Graph Generation ---
    # # graph_json_path = out_dir / f"next_frame_graph_{step_idx:05d}.json"
    # # if labels_json_for_graph_path and labels_json_for_graph_path.exists():
    # #     graph_script_path = (
    # #         Path(__file__).resolve().parent / ".." / "generate-graph" / "spatia-llava" / "main.py"
    # #     ).resolve()
    # #     cmd = [
    # #         "python",
    # #         str(graph_script_path),
    # #         f"data.image_path={str(annotated_path)}",
    # #         f"data.labels_path={str(labels_json_for_graph_path)}",
    # #         f"data.output_path={str(graph_json_path)}",
    # #         f"filter_relationships.enabled=False",
    # #     ]
    # #     try:
    # #         subprocess.run(cmd, check=True, cwd=str(graph_script_path.parent))
    # #     except (subprocess.CalledProcessError, FileNotFoundError) as e:
    # #         print(f"Graph generation failed for next_frame: {e}")
    # #         graph_json_path = None
    # # else:
    # #     graph_json_path = None


    # # # --- Compose output prompt ---
    # output_prompt = prompt
    # # if graph_json_path and graph_json_path.exists():
    # #     try:
    # #         with open(graph_json_path, "r") as f:
    # #             graph_data = json.load(f)
    # #         rel_text = build_relations_text(graph_data)
    # #         if rel_text:
    # #             output_prompt = rel_text + prompt
    # #     except (json.JSONDecodeError, FileNotFoundError) as e:
    # #         print(f"Error reading graph json for next_frame: {e}")

    # return {"annotated_image_path": str(annotated_path), "output_prompt": output_prompt}


def next_frame_api(image: Image.Image, prompt: str, session_id: str = "default", step_idx: int = 0) -> Dict[str, str]:
    # --- Load models on first call ---
    if not PIPE.models_loaded:
        PIPE._load_models("tracking_only")

    out_dir = Path("/home/a50047777/LIBERO/openvla/experiments/robot/libero/spatial_episode_outputs") / f"episode_{session_id}"
    ensure_dir(out_dir)

    # Save here (matches your request: "annotated next frames")
    annotated_dir = out_dir / "annotated next frames"
    ensure_dir(annotated_dir)

    img_np = pil_to_np(image)
    # img_np = cv2.resize(img_np, (img_shape[0], img_shape[1]), interpolation=cv2.INTER_LINEAR)

    # Always run preprocessing (keeps geometry consistent with first_frame)
    if PIPE.preprocessor:
        img_np = np.array(PIPE.preprocessor.preprocess(Image.fromarray(img_np)))

    # --- Enforce same resolution as first_frame ---
    if session_id in SESSION_STATE and "image_shape" in SESSION_STATE[session_id]:
        shape = SESSION_STATE[session_id]["image_shape"]
        target_h, target_w = shape["h"], shape["w"]
        if img_np.shape[0] != target_h or img_np.shape[1] != target_w:
            print(f"[DEBUG] Resizing next_frame from {img_np.shape[:2]} to {(target_h, target_w)}")
            img_np = cv2.resize(img_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


    # --- On skipped steps, just save the current (unannotated) frame and return original prompt ---
    interval = getattr(CFG.run_settings, "next_frame_interval", 1)
    if interval > 1 and (step_idx - 10) % interval != 0:
        raw_path = annotated_dir / f"next_frame_{step_idx:05d}.jpg"
        cv2.imwrite(str(raw_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        return {"annotated_image_path": str(raw_path), "output_prompt": prompt}

    start = time.time()

    # --- FULL PROCESSING LOGIC FOR INTERVAL FRAMES ---
    if session_id not in SESSION_STATE or "initial_masks" not in SESSION_STATE[session_id]:
        raise RuntimeError(f"Missing initial_masks from first_frame_api for session {session_id}")

    initial_masks = SESSION_STATE[session_id]["initial_masks"]
    if initial_masks.ndim == 2:
        initial_masks = initial_masks[None, ...]
    initial_masks = initial_masks.astype(bool)

    # --- LOAD the ordered labels saved from first_frame (overlay order) ---
    if session_id in SESSION_STATE and "ordered_labels" in SESSION_STATE[session_id]:
        overlay_labels = SESSION_STATE[session_id]["ordered_labels"]
    else:
        print("Warning: `first_frame_ordered_labels.json` not found. Using labels from config.")
        overlay_labels = getattr(PIPE, "overlay_labels", []) or []

    # If nothing to draw, still save a frame (unique filename; no overwrite)
    if initial_masks.size == 0 or not overlay_labels:
        fallback_path = annotated_dir / f"next_frame_{step_idx:05d}.jpg"
        cv2.imwrite(str(fallback_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        return {"annotated_image_path": str(fallback_path), "output_prompt": prompt}

    # Helper: load the first-frame image used for tracker init
    def _load_first_frame_img():
        if session_id in SESSION_STATE and "first_frame_image" in SESSION_STATE[session_id]:
            return SESSION_STATE[session_id]["first_frame_image"]
        raise RuntimeError(f"Missing first_frame_image for session {session_id}")

    # --- Tracker reused from memory ---
    if "tracker" not in SESSION_STATE.get(session_id, {}):
        tracker = VideoTrackerStateful(VIDEO_CFG)
        tracker.initialize(_load_first_frame_img(), initial_masks)  # IDs correspond to overlay order
        SESSION_STATE[session_id]["tracker"] = tracker
        tracked_masks = initial_masks
    else:
        tracker = SESSION_STATE[session_id]["tracker"]
        tracked_label_mask = tracker.track_frame(img_np)
        max_id = int(tracked_label_mask.max())
        if max_id > 0:
            # Keep instance order 1..N so it aligns with overlay_labels order
            tracked_masks = np.array([tracked_label_mask == i for i in range(1, max_id + 1)], dtype=bool)
        else:
            tracked_masks = np.zeros((0, img_np.shape[0], img_np.shape[1]), dtype=bool)

    # --- Compute bboxes ONLY to position text (no boxes/masks drawn) ---
    bboxes = []
    for mask in tracked_masks:
        ys, xs = np.where(mask)
        if len(xs):
            bboxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        else:
            bboxes.append([0, 0, 0, 0])
    bboxes = np.array(bboxes, dtype=int) if len(bboxes) else np.zeros((0, 4), dtype=int)

    # --- Create detections object from tracked masks and bboxes ---
    detections = sv.Detections(xyxy=bboxes, mask=tracked_masks)

    # --- Annotate image with boxes or masks based on config ---
    annotation_type = getattr(CFG.run_settings, "annotation_type", "box")
    annotated_img = img_np.copy()
    if annotation_type == "mask" and detections.mask is not None:
        annotated_img = MASK_ANNOTATOR.annotate(scene=annotated_img, detections=detections)
    else:
        annotated_img = BOX_ANNOTATOR.annotate(scene=annotated_img, detections=detections)

    # --- Add labels to the annotated image ---
    labels_to_draw = overlay_labels[: len(bboxes)]
    annotated_img = annotate_with_labels(annotated_img, bboxes, labels_to_draw)

    # --- Save annotated frame ---
    annotated_path = annotated_dir / f"next_frame_annotated_{step_idx:05d}.jpg"
    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
    
    end = time.time()
    print(f"First frame processing time: {end - start:.5f} seconds")



    # # ------ Graph Generation -----
    # valid_pairs = []
    # for lbl, bb in zip(labels_to_draw, bboxes):
    #     x1, y1, x2, y2 = map(int, bb.tolist())
    #     if x2 > x1 and y2 > y1:
    #         valid_pairs.append((lbl, [x1, y1, x2, y2]))

    # labels_json_for_graph_path = None
    # if valid_pairs:
    #     overlay_labels_data = {lbl: {"bbox": bbox} for lbl, bbox in valid_pairs}
    #     labels_json_for_graph_path = out_dir / f"next_frame_overlay_labels_{step_idx:05d}.json"
    #     with open(labels_json_for_graph_path, "w") as f:
    #         json.dump(overlay_labels_data, f, indent=2)

    # # Run the Spatia-LLAVA graph generator
    # graph_json_path = out_dir / f"next_frame_graph_{step_idx:05d}.json"
    # if labels_json_for_graph_path and labels_json_for_graph_path.exists():
    #     graph_script_path = (
    #         Path(__file__).resolve().parent / ".." / "generate-graph" / "spatia-llava" / "main.py"
    #     ).resolve()
    #     cmd = [
    #         "python",
    #         str(graph_script_path),
    #         f"data.image_path={str(annotated_path)}",
    #         f"data.labels_path={str(labels_json_for_graph_path)}",
    #         f"data.output_path={str(graph_json_path)}",
    #         "filter_relationships.enabled=False",  # mirror first_frame_api
    #     ]
    #     try:
    #         subprocess.run(cmd, check=True, cwd=str(graph_script_path.parent))
    #     except (subprocess.CalledProcessError, FileNotFoundError) as e:
    #         print(f"Graph generation failed for next_frame: {e}")
    #         graph_json_path = None
    # else:
    #     graph_json_path = None

    # # Compose output prompt from graph (same pattern as first_frame_api)
    # output_prompt = prompt
    # if graph_json_path and Path(graph_json_path).exists():
    #     try:
    #         with open(graph_json_path, "r") as f:
    #             graph_data = json.load(f)
    #         print("---------Graph Data (next_frame)---------", graph_data)
    #         rel_text = build_relations_text(graph_data, prompt)
    #         if rel_text:
    #             output_prompt = rel_text  # your build_relations_text already appends the instruction
    #     except (json.JSONDecodeError, FileNotFoundError) as e:
    #         print(f"Error reading graph json for next_frame: {e}")

    # # ===========================================================================
    
    annotated_pil = Image.fromarray(annotated_img)
    prefix = generate_spatial_prefix_from_annotated_image(annotated_pil)
    # con = "Look at the image carefully. The plate and the bowl are highlighted in bounding boxes. You have to put the bowl on the plate. Here are the spatial hints: "
    if annotation_type == 'bbox':
        con = "Look at the image carefully. The plate and the bowl are highlighted in bounding boxes. You have to put the bowl on the plate. Here are the spatial hints: "
    else:
        con = "Look at the image carefully. The plate and the bowl are shown in colorful masks. You have to put the bowl on the plate. Here are the spatial hints: "
    output_prompt = con + prefix + prompt
    output_prompt = con + prefix + prompt

    # output_prompt = "Hints: You (robot), plate and bowl are shown in bounding boxes in the image. The plate is in front of you and behind the bowl. Now, " + prompt


    return {"annotated_image_path": str(annotated_path), "output_prompt": output_prompt}

def name_to_random_color(name):
    h, s, v = (hash(name) * 17) % 256, 255, 255
    return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0][0].tolist()


def draw_bboxes(img, bboxes):
    for name, bbox in bboxes.items():
        show_name = name
        # show_name = f'{name}; {str(bbox)}'

        cv2.rectangle(
            img,
            (int(bbox[0]), int(bbox[1])),
            (int(bbox[2]), int(bbox[3])),
            name_to_random_color(name),
            3,
        )
        cv2.putText(
            img,
            show_name,
            (int(bbox[0]), int(bbox[1] + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )



# ----------------- FastAPI -----------------
app = FastAPI(title="Frame Service", version="2.0")

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/first_frame")
def first_frame_endpoint(prompt: str = Form(...), episode_idx: int = Form(...), image_file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image_file.file.read())).convert("RGB")
        return first_frame_api(img, prompt, episode_idx)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"first_frame failed: {e}")

@app.post("/next_frame")
def next_frame_endpoint(
    prompt: str = Form(...),
    episode_idx: int = Form(...),
    step_idx: int = Form(...),
    image_file: UploadFile = File(...),
):
    try:
        img = Image.open(io.BytesIO(image_file.file.read())).convert("RGB")
        return next_frame_api(img, prompt, str(episode_idx), step_idx)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"next_frame failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("frame_service:app", host="0.0.0.0", port=8001, reload=True)

