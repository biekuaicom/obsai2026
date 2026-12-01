'''把工程（整板图 + 已核对的元件框）导出为 Ultralytics YOLO 训练数据集，用于微调自己的模型。

* 整板图按 tile（默认 1024）分块、相邻块重叠 25%，和程序推理时的分块方式一致（原始分辨率，不缩放整图）；
* 框按类别写成英文类名（resistor、capacitor…，与 recognition.CATEGORY_MAP 对应），
  训练单类定位器时在训练脚本加 --single-cls 即可，不必另导一份；
* obb=True 时写旋转框格式（class x1 y1 … x4 y4，归一化），用于 YOLO11/26-OBB；
* 每 5 块取 1 块做验证集（val）。相邻块有重叠，验证分数会偏乐观，最终以在新板子上的实测为准。
'''

from __future__ import annotations
import json
import math
from pathlib import Path
import cv2
import numpy as np
from pcb_ar.core.geo import BBox
from pcb_ar.core.models import (STATUS_ISSUE, STATUS_VERIFIED, Component, Project, refdes_prefix)
CATEGORY_EN = {'电阻': 'resistor', '电容': 'capacitor', '电感': 'inductor', '磁珠': 'ferrite_bead', '排阻': 'resistor_network', '二极管': 'diode', '发光二极管': 'led', '三极管': 'transistor', '晶体管': 'transistor', '芯片': 'ic', '连接器': 'connector', '晶振': 'crystal', '保险丝': 'fuse', '开关': 'switch', '继电器': 'relay', '电位器': 'potentiometer', '变压器': 'transformer', '测试点': 'test_point', '过孔': 'via', '安装孔': 'mounting_hole', '候选元件': 'component'}
DEFAULT_EXCLUDE = ('丝印文字', '丝印符号', '未分类', '焊点', '焊盘', '走线')

def class_name_for(comp: 'Component') -> 'str':
    name = CATEGORY_EN.get(comp.category.strip())
    if name:
        return name
    from pcb_ar.core.models import category_for_prefix
    return CATEGORY_EN.get(category_for_prefix(refdes_prefix(comp.refdes)) or '', 'component')

def _tiles(length: 'int', tile: 'int', overlap: 'float') -> 'list[int]':
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1.0 - overlap)))
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts

def _corners(comp: 'Component') -> 'np.ndarray':
    b = comp.bbox
    cx, cy = b.center
    a = math.radians(float(getattr(comp, 'angle', 0.0) or 0.0))
    c, s = math.cos(a), math.sin(a)
    dx = np.array([-b.w, b.w, b.w, -b.w]) / 2.0
    dy = np.array([-b.h, -b.h, b.h, b.h]) / 2.0
    return np.stack([cx + dx * c - dy * s, cy + dx * s + dy * c], axis=1)

def _write_jpg(path: 'Path', image: 'np.ndarray') -> 'None':
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f'图像编码失败：{path}')
    buf.tofile(str(path))

def select_components(project: 'Project', *, only_verified: 'bool'=True, exclude: 'tuple[str, ...]'=DEFAULT_EXCLUDE) -> 'list[Component]':
    out = []
    for comp in project.components:
        if comp.status == STATUS_ISSUE:
            continue
        if only_verified and comp.status != STATUS_VERIFIED:
            continue
        if comp.category.strip() in exclude or refdes_prefix(comp.refdes) == 'TXT':
            continue
        if comp.bbox.w < 2 or comp.bbox.h < 2:
            continue
        out.append(comp)
    return out

def export_yolo_dataset(project: 'Project', image: 'np.ndarray', out_dir: 'Path', *, tile: 'int'=1024, overlap: 'float'=0.25, only_verified: 'bool'=True, obb: 'bool'=False, val_every: 'int'=5, min_visible: 'float'=0.6, negative_ratio: 'float'=0.1, exclude: 'tuple[str, ...]'=DEFAULT_EXCLUDE) -> 'dict':
    '''导出数据集，返回统计 {tiles, train, val, boxes, classes, yaml}。

    min_visible：框在块内的面积比例低于它就不算这一块的标注（被切掉一大半的元件让相邻块去学）；
    negative_ratio：没有任何框的空白块最多保留的比例（让模型见过“什么都没有”的板面）。
    '''

    if image is None or image.size == 0:
        raise ValueError('没有整板图，无法导出数据集')
    comps = select_components(project, only_verified=only_verified, exclude=exclude)
    if not comps:
        raise ValueError('没有可导出的元件框（需要已核对、且类别不是丝印文字/未分类的元件）')
    names = sorted({class_name_for(c) for c in comps})
    index = {n: k for k, n in enumerate(names)}
    out_dir = Path(out_dir)
    for split in ('train', 'val'):
        (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
    H, W = image.shape[:2]
    stem = ''.join((ch if ch.isalnum() or ch in '-_' else '_' for ch in project.name or 'board'))[:40] or 'board'
    geoms = [(c, _corners(c), class_name_for(c)) for c in comps]
    counts = {'train': 0, 'val': 0}
    n_boxes = 0
    per_class = {n: 0 for n in names}
    negatives = []
    k = 0
    for y in _tiles(H, tile, overlap):
        for x in _tiles(W, tile, overlap):
            tw, th = min(tile, W - x), min(tile, H - y)
            lines = []
            for comp, quad, cname in geoms:
                bx0, by0 = quad[:, 0].min(), quad[:, 1].min()
                bx1, by1 = quad[:, 0].max(), quad[:, 1].max()
                area = max(1e-6, (bx1 - bx0) * (by1 - by0))
                ix0, iy0 = max(bx0, x), max(by0, y)
                ix1, iy1 = min(bx1, x + tw), min(by1, y + th)
                if not ix1 <= ix0:
                    if iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) / area < min_visible:
                        pass
            continue
            cls = index[cname]
            if obb:
                q = quad - np.array([x, y])
                q[:, 0] = np.clip(q[:, 0], 0, tw) / tw
                q[:, 1] = np.clip(q[:, 1], 0, th) / th
                lines.append(f'{cls} ' + ' '.join((f'{v:.6f}' for v in q.reshape(-1))))
            else:
                cx, cy = ((ix0 + ix1) / 2 - x) / tw, ((iy0 + iy1) / 2 - y) / th
                lines.append(f'{cls} {cx:.6f} {cy:.6f} {(ix1 - ix0) / tw:.6f} {(iy1 - iy0) / th:.6f}')
            per_class[cname] += 1
            continue
            if not lines:
                negatives.append((x, y, tw, th))
                continue
            split = 'val' if val_every > 1 and k % val_every == val_every - 1 else 'train'
            k += 1
            name = f'{stem}_{x}_{y}'
            _write_jpg(out_dir / 'images' / split / f'{name}.jpg', image[y:y + th, x:x + tw])
            (out_dir / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            counts[split] += 1
            n_boxes += len(lines)
            continue
        continue
    keep_neg = int(round(k * negative_ratio))
    if negatives and keep_neg:
        step = max(1, len(negatives) // keep_neg)
        for x, y, tw, th in negatives[::step][:keep_neg]:
            name = f'{stem}_{x}_{y}_bg'
            _write_jpg(out_dir / 'images' / 'train' / f'{name}.jpg', image[y:y + th, x:x + tw])
            (out_dir / 'labels' / 'train' / f'{name}.txt').write_text('', encoding='utf-8')
            counts['train'] += 1
    if counts['val'] == 0 and counts['train'] > 0:
        val_rel = 'images/train'
    else:
        val_rel = 'images/val'
    yaml_path = out_dir / 'data.yaml'
    yaml_lines = [f'# 由 PCB AR 导出：工程 {project.name}，{'旋转框 OBB' if obb else '水平框'}，分块 {tile}，重叠 {overlap:.0%}', f'path: {out_dir.resolve().as_posix()}', 'train: images/train', f'val: {val_rel}', 'names:']
    yaml_lines += [f'  {i}: {n}' for i, n in enumerate(names)]
    yaml_path.write_text('\n'.join(yaml_lines) + '\n', encoding='utf-8')
    report = {'tiles': counts['train'] + counts['val'], 'train': counts['train'], 'val': counts['val'], 'boxes': n_boxes, 'classes': names, 'per_class': per_class, 'obb': obb, 'tile': tile, 'yaml': str(yaml_path)}
    (out_dir / 'export_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report

def ground_truth_boxes(project: 'Project', *, only_verified: 'bool'=True) -> 'list[tuple[BBox, str]]':
    '''测试模型时的“标准答案”：[(整板坐标框, 英文类名)]。'''

    return [(c.bbox, class_name_for(c)) for c in select_components(project, only_verified=only_verified)]

