# Inference Example

After training Stage 1 and Stage 2 YOLO11n models:

```bash
python examples/inference_example.py examples/sample_poster.jpg --stage1 research/layout_ocr/runs/stage1_yolo11n/weights/best.onnx --stage2 research/layout_ocr/runs/stage2_yolo11n/weights/best.onnx --out output.json
```

The `sample_poster.jpg` is a synthetic placeholder. Replace it with a real Alfamart/Alfamidi/Indomaret poster for meaningful results.
