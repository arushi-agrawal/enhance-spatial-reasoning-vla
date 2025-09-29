# Spatial Graph Generation Service

A FastAPI-based service for object detection, segmentation, and spatial relationship analysis in images and videos. This service combines multiple state-of-the-art computer vision models to detect objects, segment them, and generate spatial relationship graphs.

## Features

- **Object Detection**: Uses GroundingDINO for open-vocabulary object detection
- **Image Segmentation**: SAM (Segment Anything Model) for precise object segmentation
- **Similarity Analysis**: CLIP and BLIP models for object-label similarity matching
- **Video Tracking**: Frame-by-frame object tracking using Track-Anything
- **Spatial Analysis**: Gemini-powered spatial relationship generation
- **FastAPI Service**: RESTful API for easy integration

## Project Structure

```
spatial-graph-generation/
├── src/
│   ├── main.py                 # FastAPI service entry point
│   ├── core/
│   │   ├── config_loader.py    # Configuration management
│   │   ├── utils.py           # Utility functions
│   │   └── pipeline.py        # Main processing pipeline
│   ├── components/
│   │   ├── detectors/         # Object detection models
│   │   ├── segmenters/        # Image segmentation models
│   │   ├── similarity/        # Similarity matching models
│   │   └── preprocessors/     # Image preprocessing
│   └── video_tracking/        # Video object tracking
├── config/
│   └── config.yaml           # Main configuration file
├── weights/                  # Model weights and checkpoints
├── data/                     # Input/output data directories
├── scripts/                  # Utility scripts
└── docs/                     # Documentation
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd spatial-graph-generation
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download spaCy model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

5. **Download model weights**:
   - Place GroundingDINO weights in `weights/groundingDINO/weights/`
   - Place SAM weights in `weights/groundingDINO/weights/`
   - Place RealESRGAN weights in `scripts/RealESRGAN/weights/`

## Configuration

Edit `config/config.yaml` to configure:

- **Device**: Set to `cuda` for GPU acceleration or `cpu` for CPU-only
- **Models**: Configure detector, segmenter, and similarity model paths
- **Labels**: Define custom object labels or use automatic extraction
- **Workflows**: Set up processing pipelines

## Usage

### Start the Service

```bash
python src/main.py
```

The service will start on `http://localhost:8001`

### API Endpoints

#### Health Check
```bash
curl http://localhost:8001/health
```

#### Process First Frame
```bash
curl -X POST "http://localhost:8001/first_frame" \
  -F "prompt=Pick up the bowl and place it on the plate" \
  -F "episode_idx=1" \
  -F "image_file=@path/to/image.jpg"
```

#### Process Next Frame
```bash
curl -X POST "http://localhost:8001/next_frame" \
  -F "prompt=Continue the task" \
  -F "episode_idx=1" \
  -F "step_idx=10" \
  -F "image_file=@path/to/image.jpg"
```

### Response Format

The API returns JSON responses with:

```json
{
  "annotated_image_path": "/path/to/annotated/image.jpg",
  "output_prompt": "Enhanced prompt with spatial hints"
}
```

## Key Components

### Object Detection
- **GroundingDINO**: Open-vocabulary object detection
- **MDETR**: Multimodal detection with transformers
- **DETIC**: Open-vocabulary detection

### Segmentation
- **SAM**: Segment Anything Model for precise segmentation
- **Mask generation**: High-quality object masks

### Similarity Matching
- **CLIP**: Vision-language similarity
- **BLIP**: Bootstrapping language-image pre-training

### Video Tracking
- **Track-Anything**: Frame-by-frame object tracking
- **Stateful tracking**: Maintains object identity across frames

### Spatial Analysis
- **Gemini Integration**: AI-powered spatial relationship analysis
- **Natural language hints**: Generates spatial guidance

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/
flake8 src/
```

### Adding New Models

1. Create a new model class in the appropriate component directory
2. Inherit from the base class (e.g., `Detector`, `Segmenter`)
3. Implement the required methods
4. Add configuration options to `config.yaml`
5. Update the pipeline to use the new model

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **Model not found**: Check weight file paths in config
3. **Import errors**: Ensure all dependencies are installed
4. **API errors**: Check input image format and size

### Performance Tips

- Use GPU acceleration when available
- Pre-load models for faster inference
- Adjust NMS threshold for better detection quality
- Use appropriate image preprocessing

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]

## Citation

If you use this project in your research, please cite:

```bibtex
[Add citation information here]
```

