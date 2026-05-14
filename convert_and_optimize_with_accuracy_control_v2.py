import argparse
import zipfile as zf
from pathlib import Path
from typing import Dict
import subprocess

import nncf
import numpy as np
from openvino import runtime as ov
from torch.utils.data import DataLoader
from torchvision import datasets
from ultralytics import YOLO
from ultralytics.data import augment
from sklearn.metrics import average_precision_score
import torch

import utils

DATA_URL = "http://images.cocodataset.org/zips/val2017.zip"
LABELS_URL = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels-segments.zip"
CFG_URL = "https://raw.githubusercontent.com/ultralytics/ultralytics/ed25db94268fe0e65030f0ddc55e6180e39ffe81/ultralytics/cfg/datasets/coco.yaml"

def convert(det_model_name: str, model_dir: Path) -> Path:
    """Convert YOLO model to OpenVINO format"""
    model_path = model_dir / f"{det_model_name}.pt"
    det_model = YOLO(model_path)
    output_path = det_model.export(format="openvino", dynamic=False, half=False)  # Keep FP32
    return Path(output_path) / f"{det_model_name}.xml"

def prepare_datasets(data_dir: Path):
    """Prepare calibration and validation datasets"""
    if not (data_dir / "coco/labels").exists():
        utils.download_file(DATA_URL, directory=data_dir, show_progress=True)
        utils.download_file(LABELS_URL, directory=data_dir, show_progress=True)
        utils.download_file(CFG_URL, directory=data_dir, show_progress=True)
        
        with zf.ZipFile(data_dir / 'coco2017labels-segments.zip', "r") as zip_ref:
            zip_ref.extractall(data_dir)
        with zf.ZipFile(data_dir / 'val2017.zip', "r") as zip_ref:
            zip_ref.extractall(data_dir / 'coco/images')

    # Create COCO dataset
    coco_dataset = datasets.CocoDetection(
        data_dir / "coco/images/val2017",
        data_dir / "coco/annotations/instances_val2017.json",
        transform=augment.Compose([
            lambda x: np.array(x),
            augment.ClassifyLetterBox(),
            augment.ToTensor()
        ])
    )

    # Split into calibration and validation sets
    total_size = len(coco_dataset)
    cal_size = int(0.7 * total_size)
    val_size = total_size - cal_size
    
    cal_dataset, val_dataset = torch.utils.data.random_split(
        coco_dataset, [cal_size, val_size]
    )

    cal_loader = DataLoader(cal_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    return cal_loader, val_loader

def transform_fn(data_item: Dict):
    """Transform function for NNCF dataset"""
    images, _ = data_item
    return images

def validate(model: ov.CompiledModel, validation_loader: DataLoader) -> float:
    """
    Validation function for accuracy control
    Returns mAP (mean Average Precision) score for person detection
    """
    predictions = []
    references = []
    
    output = model.outputs[0]
    
    for images, target in validation_loader:
        # Get model predictions
        pred = model(images)[output]
        
        # Extract confidence scores and class predictions for person class (class 0)
        conf_scores = pred[..., 4]
        class_scores = pred[..., 5]  # Person class is 0 in YOLO format
        person_scores = conf_scores * (class_scores > 0.5)
        
        # Get the maximum person detection score for the image
        max_person_score = np.max(person_scores)
        predictions.append(max_person_score)
        
        # Process COCO format annotations
        # In COCO, person class_id is 1 (not 0)
        has_person = 0
        if isinstance(target, list):
            for t in target:
                if isinstance(t, dict) and 'annotations' in t:
                    for ann in t['annotations']:
                        if ann.get('category_id') == 1:  # Person class in COCO
                            has_person = 1
                            break
                elif isinstance(t, tuple) and len(t) > 0:
                    if any(ann['category_id'] == 1 for ann in t[1]):
                        has_person = 1
                        break
        
        references.append(has_person)
    
    # Convert to numpy arrays
    predictions = np.array(predictions)
    references = np.array(references)
    
    # Calculate mAP
    try:
        return average_precision_score(references, predictions)
    except ValueError as e:
        print(f"Warning: Error calculating mAP: {e}")
        print(f"Predictions shape: {predictions.shape}, References shape: {references.shape}")
        print(f"Unique predictions: {np.unique(predictions)}")
        print(f"Unique references: {np.unique(references)}")
        # Return a default score if calculation fails
        return 0.0

def quantize_with_accuracy_control(model_path: Path, data_dir: Path) -> Path:
    """
    Quantize model with accuracy control
    """
    output_dir = model_path.parent / "yolov8m_int8_ac"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / model_path.name
    bin_path = output_path.with_suffix('.bin')

    # Read model
    core = ov.Core()
    model = core.read_model(model_path)

    # Prepare datasets
    cal_loader, val_loader = prepare_datasets(data_dir)
    
    calibration_dataset = nncf.Dataset(cal_loader, transform_fn)
    validation_dataset = nncf.Dataset(val_loader, transform_fn)

    # Define ignored scope
    ignored_scope = nncf.IgnoredScope(
        types=["Multiply", "Subtract", "Sigmoid"],
        names=[
            "__module.model.22.dfl.conv/aten::_convolution/Convolution",
            "__module.model.22/aten::add/Add",
            "__module.model.22/aten::add/Add_1"
        ]
    )

    # Quantize with accuracy control
    quantized_model = nncf.quantize_with_accuracy_control(
        model=model,
        calibration_dataset=calibration_dataset,
        validation_dataset=validation_dataset,
        validation_fn=validate,
        max_drop=0.01,  # Maximum allowed accuracy drop
        drop_type=nncf.DropType.ABSOLUTE,
        preset=nncf.QuantizationPreset.MIXED,
        ignored_scope=ignored_scope
    )

    # Serialize the model "as-is" without any additional compression
    ov.serialize(
        model=quantized_model,
        xml_path=str(output_path),
        bin_path=str(bin_path)
        # Using default "UNSPECIFIED" version which will use the latest or model version
    )
    
    return output_path

def main(args):
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    
    # Convert to OpenVINO
    model_path = convert(args.model_name, model_dir)
    
    # Quantize with accuracy control
    quantized_model_path = quantize_with_accuracy_control(model_path, data_dir)
    
    # Run benchmarks
    print("\nBenchmarking FP32 model:")
    subprocess.run(["benchmark_app", "-m", str(model_path), "-d", args.device, "-hint", "latency", "-t", "30"])
    
    print("\nBenchmarking INT8 model with accuracy control:")
    subprocess.run(["benchmark_app", "-m", str(quantized_model_path), "-d", args.device, "-hint", "latency", "-t", "30"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="yolov8m",
                      help="Model version to be converted")
    parser.add_argument("--model_dir", type=str, default="model",
                      help="Directory to place the model in")
    parser.add_argument("--data_dir", type=str, default="data",
                      help="Directory to place data in")
    parser.add_argument("--device", type=str, default="CPU",
                      help="Device to run benchmark on (e.g., CPU, GPU)")

    args = parser.parse_args()
    main(args) 