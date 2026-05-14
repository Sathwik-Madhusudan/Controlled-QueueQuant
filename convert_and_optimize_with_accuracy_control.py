import argparse
import zipfile as zf
from pathlib import Path
from typing import Dict, Tuple
import subprocess
from functools import partial
import logging

import nncf
import numpy as np
from openvino import runtime as ov
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from ultralytics import YOLO
from ultralytics.data import augment
import torch
import supervision as sv
from ultralytics.utils import ops

import utils

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_URL = "http://images.cocodataset.org/zips/val2017.zip"
LABELS_URL = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels-segments.zip"
CFG_URL = "https://raw.githubusercontent.com/ultralytics/ultralytics/ed25db94268fe0e65030f0ddc55e6180e39ffe81/ultralytics/cfg/datasets/coco.yaml"

def convert(det_model_name: str, model_dir: Path) -> Path:
    """Convert YOLO model to OpenVINO format"""
    model_path = model_dir / f"{det_model_name}.pt"
    det_model = YOLO(model_path)
    output_path = det_model.export(format="openvino", dynamic=False, half=False)
    return Path(output_path) / f"{det_model_name}.xml"

def postprocess(pred_boxes: np.ndarray, input_size: Tuple[int, int], orig_img, min_conf_threshold=0.25, nms_iou_threshold=0.75) -> sv.Detections:
    """
    YOLOv8 model postprocessing function.
    """
    nms_kwargs = {"agnostic": False, "max_det": 100}
    pred = ops.non_max_suppression(torch.from_numpy(pred_boxes), min_conf_threshold, nms_iou_threshold, nc=80, **nms_kwargs)[0]

    if not len(pred):
        return sv.Detections.empty()

    pred[:, :4] = ops.scale_boxes(input_size, pred[:, :4], orig_img.shape).round()
    pred = np.array(pred)
    return sv.Detections(pred[:, :4], confidence=pred[:, 4], class_id=pred[:, 5])

def validate(model: ov.Model, data_loader: DataLoader) -> float:
    """Simple validation function that returns detection confidence as accuracy metric"""
    if isinstance(model, ov.CompiledModel):
        compiled_model = model
    else:
        core = ov.Core()
        compiled_model = core.compile_model(model, device_name="CPU")
    
    output_layer = compiled_model.output(0)
    total_confidence = 0.0
    num_batches = 0
    max_batches = 10
    
    logger.info("Starting validation...")
    for batch in data_loader:
        if num_batches >= max_batches:
            break
            
        images, _ = batch
        logger.info(f"Processing batch {num_batches + 1}/{max_batches}")
        
        results = compiled_model(images)[output_layer]
        detections = postprocess(
            pred_boxes=results,
            input_size=images.shape[2:],
            orig_img=images[0].numpy().transpose(1, 2, 0)
        )
        
        if len(detections):
            total_confidence += float(detections.confidence.mean())
        num_batches += 1
    
    final_score = total_confidence / num_batches if num_batches > 0 else 0.0
    logger.info(f"Validation complete. Score: {final_score}")
    return final_score

def prepare_datasets(data_dir: Path) -> Tuple[DataLoader, DataLoader]:
    """Prepare calibration and validation datasets"""
    if not (data_dir / "coco/labels").exists():
        utils.download_file(DATA_URL, directory=data_dir, show_progress=True)
        utils.download_file(LABELS_URL, directory=data_dir, show_progress=True)
        utils.download_file(CFG_URL, directory=data_dir, show_progress=True)

        with zf.ZipFile(data_dir / 'coco2017labels-segments.zip', "r") as zip_ref:
            zip_ref.extractall(data_dir)
        with zf.ZipFile(data_dir / 'val2017.zip', "r") as zip_ref:
            zip_ref.extractall(data_dir / 'coco/images')

    # Create dataset
    coco_dataset = datasets.CocoDetection(
        data_dir / "coco/images/val2017",
        data_dir / "coco/annotations/instances_val2017.json",
        transform=augment.Compose([
            lambda x: np.array(x),
            augment.ClassifyLetterBox(),
            augment.ToTensor()
        ])
    )

    # Split dataset into calibration (80%) and validation (20%)
    dataset_size = len(coco_dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(0.8 * dataset_size))
    
    calibration_indices = indices[:split]
    validation_indices = indices[split:]
    
    calibration_dataset = Subset(coco_dataset, calibration_indices)
    validation_dataset = Subset(coco_dataset, validation_indices)

    return (
        DataLoader(calibration_dataset, batch_size=1, shuffle=True),
        DataLoader(validation_dataset, batch_size=1, shuffle=False)
    )

def prepare_data(model: YOLO, data_dir: Path) -> torch.utils.data.DataLoader:
    """Prepare validation dataset using COCO"""
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.cfg import get_cfg
    
    # Setup validation configuration
    args = get_cfg(cfg=DEFAULT_CFG)
    args.data = "coco128.yaml"  # Using coco128 for validation
    args.batch_size = 1
    
    # Prepare validator
    validator = model.Validator(args=args)
    validator.data = check_det_dataset(args.data)
    
    # Get dataloader
    data_loader = validator.get_dataloader(str(data_dir), batch_size=1)
    
    return data_loader, validator

def optimize_with_accuracy_control(det_model_name: str, model_dir: Path, data_dir: Path) -> Path:
    """Convert and optimize model with accuracy control"""
    # First convert model to OpenVINO
    model_path = convert(det_model_name, model_dir)
    
    # Read the model
    core = ov.Core()
    ov_model = core.read_model(model_path)
    
    # Prepare datasets with 80-20 split
    calibration_loader, validation_loader = prepare_datasets(data_dir)
    
    def transform_fn(data_item: Dict):
        """
        Quantization transform function. Extracts and preprocess input data from dataloader item for quantization.
        Parameters:
           data_item: Dict with data item produced by DataLoader during iteration
        Returns:
            Input data for quantization
        """
        return data_item[0]
    
    # Create calibration and validation datasets
    calibration_dataset = nncf.Dataset(calibration_loader, transform_fn)
    validation_dataset = nncf.Dataset(validation_loader, transform_fn)
    
    # Configure validation function
    validation_fn = lambda model, _: validate(model, validation_loader)
    
    logger.info("Starting quantization with accuracy control...")
    try:
        quantized_model = nncf.quantize_with_accuracy_control(
            ov_model,
            calibration_dataset=calibration_dataset,
            validation_dataset=validation_dataset,
            validation_fn=validation_fn,
            max_drop=0.1,
            preset=nncf.QuantizationPreset.MIXED,
            ignored_scope=nncf.IgnoredScope(
                types=["Multiply", "Subtract", "Sigmoid"],
                names=[
                    "__module.model.22.dfl.conv/aten::_convolution/Convolution",
                    "__module.model.22/aten::add/Add",
                    "__module.model.22/aten::add/Add_1"
                ]
            )
        )
        
        # Save quantized model
        quantized_model_path = model_path.with_name(model_path.stem + "_quantized_ac" + model_path.suffix)
        ov.save_model(quantized_model, str(quantized_model_path))
        logger.info(f"Quantized model saved to: {quantized_model_path}")
        
        return quantized_model_path
        
    except Exception as e:
        logger.error(f"Error during quantization: {str(e)}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="yolov8m", help="Model version to be converted")
    parser.add_argument("--model_dir", type=str, default="model", help="Directory containing the model")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory for datasets")
    parser.add_argument("--device", type=str, default="CPU", help="Device to run benchmark on")
    
    args = parser.parse_args()
    
    try:
        # Convert and optimize model
        optimized_model_path = optimize_with_accuracy_control(
            args.model_name,
            Path(args.model_dir),
            Path(args.data_dir)
        )
        
        # Benchmark both models
        original_model_path = str(optimized_model_path).replace("_quantized_ac", "")
        logger.info("\nBenchmarking original model:")
        subprocess.run(["benchmark_app", "-m", original_model_path, "-d", args.device, "-hint", "latency", "-t", "30"])
        
        logger.info("\nBenchmarking quantized model:")
        subprocess.run(["benchmark_app", "-m", str(optimized_model_path), "-d", args.device, "-hint", "latency", "-t", "30"])
        
    except Exception as e:
        logger.error(f"Error during optimization process: {str(e)}")
        raise 