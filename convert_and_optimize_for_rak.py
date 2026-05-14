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
    try:
        print(f"Converting {det_model_name} to OpenVINO format...")
        model_path = model_dir / f"{det_model_name}.pt"
        det_model = YOLO(model_path)
        output_path = det_model.export(format="openvino", dynamic=False, half=False)  # Keep FP32
        print("Conversion completed successfully!")
        return Path(output_path) / f"{det_model_name}.xml"
    except Exception as e:
        print(f"Error during model conversion: {e}")
        raise

def prepare_datasets(data_dir: Path):
    """Prepare calibration and validation datasets"""
    try:
        print("Preparing datasets...")
        if not (data_dir / "coco/labels").exists():
            print("Downloading dataset files...")
            utils.download_file(DATA_URL, directory=data_dir, show_progress=True)
            utils.download_file(LABELS_URL, directory=data_dir, show_progress=True)
            utils.download_file(CFG_URL, directory=data_dir, show_progress=True)
            
            print("Extracting dataset files...")
            with zf.ZipFile(data_dir / 'coco2017labels-segments.zip', "r") as zip_ref:
                zip_ref.extractall(data_dir)
            with zf.ZipFile(data_dir / 'val2017.zip', "r") as zip_ref:
                zip_ref.extractall(data_dir / 'coco/images')

        print("Creating COCO dataset...")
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
        
        print(f"Splitting dataset: {cal_size} calibration samples, {val_size} validation samples")
        cal_dataset, val_dataset = torch.utils.data.random_split(
            coco_dataset, [cal_size, val_size]
        )

        cal_loader = DataLoader(cal_dataset, batch_size=1, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

        print("Dataset preparation completed!")
        return cal_loader, val_loader
    except Exception as e:
        print(f"Error during dataset preparation: {e}")
        raise

def transform_fn(data_item: Dict):
    """Transform function for NNCF dataset"""
    try:
        images, _ = data_item
        return images
    except Exception as e:
        print(f"Error in transform function: {e}")
        raise

def validate(model: ov.CompiledModel, validation_loader: DataLoader) -> float:
    """
    Validation function for accuracy control
    Returns mAP (mean Average Precision) score for person detection
    """
    try:
        print("Starting validation...")
        predictions = []
        references = []
        
        output = model.outputs[0]
        max_batches = len(validation_loader)  # Get total number of batches
        
        for batch_idx, (images, target) in enumerate(validation_loader):
            try:
                if batch_idx % 100 == 0:
                    print(f"Processing batch {batch_idx}/{max_batches}...")
                
                if batch_idx > max_batches:  # Safety check
                    print("Warning: Exceeded expected number of batches, breaking loop")
                    break
                    
                # Convert images to the correct format
                if isinstance(images, torch.Tensor):
                    images = images.numpy()
                
                # Get model predictions
                try:
                    pred = model(images)[output]
                except Exception as e:
                    print(f"Error during model inference: {e}")
                    continue
                
                # Extract confidence scores and class predictions for person class (class 0)
                try:
                    conf_scores = pred[..., 4]
                    class_scores = pred[..., 5]  # Person class is 0 in YOLO format
                    person_scores = conf_scores * (class_scores > 0.5)
                    max_person_score = float(np.max(person_scores))  # Convert to float
                    predictions.append(max_person_score)
                except Exception as e:
                    print(f"Error processing predictions: {e}")
                    continue
                
                # Process COCO format annotations
                try:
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
                except Exception as e:
                    print(f"Error processing annotations: {e}")
                    continue
                
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                continue
        
        if not predictions or not references:
            print("No valid predictions or references collected")
            return 0.0
            
        # Convert to numpy arrays
        predictions = np.array(predictions, dtype=np.float32)
        references = np.array(references, dtype=np.int32)
        
        print(f"Collected {len(predictions)} predictions and {len(references)} references")
        print("Computing mAP score...")
        
        # Calculate mAP
        try:
            if len(np.unique(references)) < 2:
                print("Warning: Only one class present in references")
                return 0.0
                
            score = average_precision_score(references, predictions)
            print(f"Calculated mAP score: {score}")
            return float(score)  # Ensure we return a float
        except ValueError as e:
            print(f"Warning: Error calculating mAP: {e}")
            print(f"Predictions shape: {predictions.shape}, References shape: {references.shape}")
            print(f"Unique predictions: {np.unique(predictions)}")
            print(f"Unique references: {np.unique(references)}")
            return 0.0
            
    except Exception as e:
        print(f"Validation function failed with error: {e}")
        return 0.0

def quantize_with_accuracy_control(model_path: Path, data_dir: Path, device: str) -> Path:
    """
    Quantize model with accuracy control
    """
    try:
        print("Starting quantization with accuracy control...")
        
        output_dir = model_path.parent / "yolov8m_int8_ac"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / model_path.name
        bin_path = output_path.with_suffix('.bin')

        print("Reading model...")
        core = ov.Core()
        model = core.read_model(model_path)

        # Configure GPU-specific settings if using GPU
        if device.upper() == "GPU":
            print("Configuring GPU-specific settings...")
            core.set_property("GPU", {"PERFORMANCE_HINT": "LATENCY"})
            core.set_property("GPU", {"CACHE_SIZE": "1"})  # Limit cache size
            
        print("Preparing datasets...")
        cal_loader, val_loader = prepare_datasets(data_dir)
        
        # Clear GPU memory before dataset creation
        cleanup_memory()
        
        calibration_dataset = nncf.Dataset(cal_loader, transform_fn)
        validation_dataset = nncf.Dataset(val_loader, transform_fn)

        print("Setting up ignored scope...")
        ignored_scope = nncf.IgnoredScope(
            types=["Multiply", "Subtract", "Sigmoid"],
            names=[
                "__module.model.22.dfl.conv/aten::_convolution/Convolution",
                "__module.model.22/aten::add/Add",
                "__module.model.22/aten::add/Add_1"
            ]
        )

        print("Starting quantization process...")
        try:
            quantized_model = nncf.quantize_with_accuracy_control(
                model=model,
                calibration_dataset=calibration_dataset,
                validation_dataset=validation_dataset,
                validation_fn=validate,
                max_drop=0.01,  # Maximum allowed accuracy drop
                drop_type=nncf.DropType.ABSOLUTE,
                preset=nncf.QuantizationPreset.PERFORMANCE,
                ignored_scope=ignored_scope
            )
        except Exception as e:
            print(f"Quantization failed, falling back to CPU: {e}")
            if device.upper() == "GPU":
                print("Retrying quantization on CPU...")
                return quantize_with_accuracy_control(model_path, data_dir, "CPU")
            raise

        print("Serializing model...")
        ov.serialize(
            model=quantized_model,
            xml_path=str(output_path),
            bin_path=str(bin_path)
        )
        
        print("Quantization completed successfully!")
        return output_path
        
    except Exception as e:
        print(f"Quantization failed with error: {e}")
        if device.upper() == "GPU":
            print("Attempting to fall back to CPU...")
            return quantize_with_accuracy_control(model_path, data_dir, "CPU")
        raise

def cleanup_memory():
    """Clean up memory after processing"""
    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Memory cleaned up")
    except Exception as e:
        print(f"Warning: Memory cleanup failed: {e}")

def main(args):
    try:
        print("\nStarting model optimization process...")
        print(f"Model name: {args.model_name}")
        print(f"Device: {args.device}")
        
        cleanup_memory()
        
        model_dir = Path(args.model_dir)
        data_dir = Path(args.data_dir)
        
        # Convert to OpenVINO
        print("\nStep 1: Converting to OpenVINO format")
        model_path = convert(args.model_name, model_dir)
        cleanup_memory()
        
        # Quantize with accuracy control
        print("\nStep 2: Quantizing with accuracy control")
        quantized_model_path = quantize_with_accuracy_control(model_path, data_dir, args.device)
        cleanup_memory()
        
        # Run benchmarks
        print("\nStep 3: Running benchmarks")
        print("\nBenchmarking FP32 model:")
        subprocess.run(["benchmark_app", "-m", str(model_path), "-d", args.device, "-hint", "latency", "-t", "30"])
        
        print("\nBenchmarking INT8 model with accuracy control:")
        subprocess.run(["benchmark_app", "-m", str(quantized_model_path), "-d", args.device, "-hint", "latency", "-t", "30"])
        
        print("\nOptimization process completed successfully!")
        
    except Exception as e:
        print(f"\nError in main process: {e}")
        raise
    finally:
        cleanup_memory()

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