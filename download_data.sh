#!/bin/bash
set -e
mkdir -p data
cd data
if [ ! -f val2017.zip ]; then
  curl -L -o val2017.zip http://images.cocodataset.org/zips/val2017.zip
fi
if [ ! -f coco2017labels-segments.zip ]; then
  curl -L -o coco2017labels-segments.zip https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels-segments.zip
fi
if [ ! -f coco.yaml ]; then
  curl -L -o coco.yaml https://raw.githubusercontent.com/ultralytics/ultralytics/ed25db94268fe0e65030f0ddc55e6180e39ffe81/ultralytics/cfg/datasets/coco.yaml
fi
printf "Downloaded dataset files to %s/data
" "$(pwd)"
