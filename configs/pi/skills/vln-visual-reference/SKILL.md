---
name: vln-visual-reference
description: 核验导航点在最新图像中是否落在可见、可行走的地面。
---

# 核验视觉落点

- 首次移动前调用 `vln_observe`。之后用 `vln_move` 返回的终态图重新选点。
- 坐标为整张图内 0–1000 的整数 `[x,y]`，原点在左上。接近物体时选物体前方可见、可走且有同帧有效深度的地面。
- 不确定时在工作区内生成带十字的副本，检查后再使用该坐标。下例以一组观察中的前视图为例，路径按实际返回替换。

```bash
python3 .pi/skills/vln-visual-reference/scripts/visualize_point.py \
  observation/observation-001/front.jpg --point 530 720 \
  --output keyframes/front-point.jpg
```

- 单视角只传 `instruction` 和 `point`。三、四视角同时传落点所在的 `view`。
- 指令提供参考图路径时，先读取图片辨认目标，再根据当前观察写出具体地标与动作。纯文字移动只传 `instruction`。
