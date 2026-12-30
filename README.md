# QueueQuant

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![YOLOv8](https://img.shields.io/badge/YOLOv8-101F48?style=flat-square&logo=ultralytics&logoColor=white) ![OpenVINO](https://img.shields.io/badge/OpenVINO-0068B5?style=flat-square&logo=intel&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

QueueQuant uses YOLOv8 and OpenVINO to count people in supermarket checkout queues. The video demo highlights each checkout and displays an alert when its rolling average exceeds a configurable limit.

The repository includes three model exports, notebooks for conversion and inference, and a comparison of standard INT8 quantization and INT8 quantization with accuracy control.

[Read the paper](https://doi.org/10.11591/ijeecs.v40.i3.pp1567-1575) · [Run the demo](#run-the-demo) · [Explore the notebooks](docs/)

## Published inference benchmarks

In the [published study](https://ijeecs.iaescore.com/index.php/IJEECS/article/view/43579), standard INT8 delivered **3.1–3.8× the CPU throughput** of the FP32 baseline. INT8 with accuracy control delivered **3.2–3.4×**. Each ratio compares models on the same dataset split.

| Model | CPU throughput (frames/s) | GPU throughput (frames/s) |
|---|---:|---:|
| FP32 baseline | 2.89–3.13 | 24.91–27.34 |
| INT8 | 9.81–11.08 | 46.79–47.37 |
| INT8 with accuracy control | 9.73–10.12 | 43.82–48.50 |

The ranges cover four dataset splits in [Table 1 of the paper, p. 1572](ijaies_oneapi_paper.pdf#page=6). They measure inference throughput alone. Decoding the video, counting people and drawing overlays take additional time. Table 1 does not report detection accuracy.

## How the alert works

```mermaid
flowchart LR
    A[Video frame] --> B[YOLOv8 with OpenVINO]
    B --> C[Keep person detections]
    C --> D[Count people in each zone]
    D --> E[Average recent counts]
    E --> F{Over the limit?}
    F -->|Yes| G[Flag the checkout]
    F -->|No| H[Keep counting]
```

The [demo](app.py) checks three checkout zones defined in [zones.json](zones.json). Each zone has its own rolling average over the last 300 processed frames, or all frames so far if fewer than 300 are available. With the default limit of three, the alert appears when the integer average reaches four.

## Run the demo

Start with Python 3.10 on a desktop with a graphical display and [Git LFS](https://git-lfs.com/). The repository includes the OpenVINO models, so you can try the video without downloading COCO or training a model.

```bash
git clone https://github.com/Sathwik-Madhusudan/Controlled-QueueQuant.git
cd Controlled-QueueQuant
git lfs install --local
git lfs pull --include="sample_video.mp4"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check that `sample_video.mp4` is about 54 MB. A tiny text file is an LFS pointer. If you already cloned the repository before installing Git LFS, run the two `git lfs` commands above from the repository root.

```bash
python app.py --stream sample_video.mp4 \
  --model_path model/yolov8m_openvino_int8_model/yolov8m.xml \
  --zones_config_file zones.json --customers_limit 3
```

The OpenCV window shows the checkout boundaries, detected people, alerts and inference time. Press **q** or **Esc** to exit. For different footage, change `--stream` and update the polygon coordinates in `zones.json` to match the new camera view.

## Compare the models

Each directory under [model/](model/) contains a `yolov8m.xml` graph and its matching `yolov8m.bin` weights. Keep the pair together. The demo uses OpenVINO’s `AUTO` device selection. To compare the bundled exports on one device, use the [OpenVINO benchmark tool](https://docs.openvino.ai/2024/learn-openvino/openvino-samples/benchmark-tool.html):

```bash
for model in model/*/yolov8m.xml; do
  echo "$model"
  benchmark_app -m "$model" -d CPU -hint latency -t 30 -b 1
done
```

The folders contain the original OpenVINO export, the standard INT8 export and the accuracy-controlled export (`yolov8m_int8_ac`). The original export contains FP16 constants, so benchmarking it locally does not reproduce the paper’s FP32 baseline exactly.

<details>
<summary>Conversion, calibration and validation notes</summary>

- [Conversion notebook](docs/convert-and-optimize-the-model.ipynb) · [Queue monitoring notebook](docs/run-the-application.ipynb). The demo builds on the intelligent queue management example from [OpenVINO Notebooks](https://github.com/openvinotoolkit/openvino_notebooks).
- [Standard quantization](convert_and_optimize.py) exposes `optimize()` for conversion and calibration. The script’s command-line execution block is disabled. [main.py](main.py) calls the function before starting the demo.
- The [download helper](download_data.sh) fetches the image and label archives and configuration. The conversion loaders expect the validation images in `data/coco/images/val2017/` and the COCO instances file at `data/coco/annotations/instances_val2017.json`. Supply the [COCO 2017 validation annotations](https://cocodataset.org/#download) separately. The helper alone does not create that JSON file.
- The [accuracy-control experiment](convert_and_optimize_with_accuracy_control_v2.py) uses a 70/30 calibration and validation split. Its validation function computes image-level average precision and expects a different annotation structure from the loader’s standard output. Check the ground-truth labels and use a detection evaluator before drawing conclusions about accuracy retention.

</details>

## Publication

[Optimizing YOLOv8: OpenVINO standard quantization vs accuracy-controlled for edge deployment](https://doi.org/10.11591/ijeecs.v40.i3.pp1567-1575). *Indonesian Journal of Electrical Engineering and Computer Science (IJEECS)*, 40(3), 1567–1575, December 2025.
