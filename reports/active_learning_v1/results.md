# Active learning: which frames are worth labelling?

Budget: 150 degraded frames, 15 epochs fine-tuning YOLO11n, scored on the held-out test half.

| Strategy | Seed | Labelled | mAP50-95 degraded | mAP50-95 clean |
|---|---|---|---|---|
| pretrained (no fine-tuning) | - | 0 | 0.285 | 0.512 |
| none | 0 | 0 | 0.224 | 0.435 |
| random | 0 | 150 | 0.209 | 0.360 |
| random | 1 | 150 | 0.211 | 0.371 |
| risk | 0 | 150 | 0.184 | 0.317 |
