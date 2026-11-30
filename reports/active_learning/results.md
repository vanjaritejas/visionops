# Active learning: which frames are worth labelling?

Budget: 150 degraded frames, 10 epochs fine-tuning YOLO11n (lr 0.0002, first 10 layers frozen), scored on the held-out test half.

| Strategy | Seed | Labelled | mAP50-95 degraded | mAP50-95 clean |
|---|---|---|---|---|
| pretrained (no fine-tuning) | - | 0 | 0.285 | 0.512 |
| none | 0 | 0 | 0.252 | 0.449 |
| random | 0 | 150 | 0.213 | 0.403 |
| random | 1 | 150 | 0.212 | 0.402 |
| risk | 0 | 150 | 0.202 | 0.378 |
