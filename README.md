# QueueQuant — Intelligent Queue Management with OpenVINO

This project implements intelligent queue management using YOLOv8, OpenVINO, and quantization with optional accuracy control. The code was developed as part of a research paper accepted at IJAIES (Indonesian Journal of Electrical Engineering and Computer Science) Q3.

## What is included
- YOLOv8 model conversion to OpenVINO IR
- INT8 quantization with and without accuracy control
- Model benchmarking and inference for queue monitoring
- Scripts for data preparation, conversion, and optimization

## Suggested repository name
- `QueueQuant`
- `QueueQuantAI`
- `QuantizedQueue`

## Requirements
- Python 3.8+
- OpenVINO runtime and tools
- ultralytics, torchvision, torch, openvino, scikit-learn, pycocotools

## Setup
```bash
cd Intelligent_Queue_Management/openvino_notebooks/recipes/intelligent_queue_management
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Download dataset
The COCO dataset is not included in this repository due to size. Use the download helper:

```bash
bash download_data.sh
```

Or manually download:
- `http://images.cocodataset.org/zips/val2017.zip`
- `https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels-segments.zip`
- `https://raw.githubusercontent.com/ultralytics/ultralytics/ed25db94268fe0e65030f0ddc55e6180e39ffe81/ultralytics/cfg/datasets/coco.yaml`

## Running conversion and quantization
```bash
python convert_and_optimize.py --model_name yolov8m --model_dir model --data_dir data --quantize True
python convert_and_optimize_with_accuracy_control_v2.py --model_name yolov8m --model_dir model --data_dir data --device CPU
```

## Running inference
```bash
python app.py --stream sample_video.mp4 --model_path model/yolov8m_openvino_int8_model/yolov8m.xml --zones_config_file zones.json --customers_limit 3
```

## Notes
- The project focuses on quantization and accuracy control, which was the core contribution of the accepted paper.
- The dataset files are intentionally excluded from the GitHub repository. Keep `data/` out of version control and use the download script instead.
