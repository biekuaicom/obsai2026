'''工程数据模型：元件、参数、基准点与工程。'''

from __future__ import annotations
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable
from pcb_ar.core.geo import BBox
SCHEMA_VERSION = 1
CORE_SLOT_COUNT = 3
STATUS_PENDING = 'pending'
STATUS_VERIFIED = 'verified'
STATUS_ISSUE = 'issue'
STATUSES = STATUS_PENDING, STATUS_VERIFIED, STATUS_ISSUE
STATUS_LABELS = {STATUS_PENDING: '待核对', STATUS_VERIFIED: '已核对', STATUS_ISSUE: '异常'}
STATUS_COLORS = {STATUS_PENDING: '#F5A524', STATUS_VERIFIED: '#2DD4A7', STATUS_ISSUE: '#FF5C7A'}
DEFAULT_CORE_NAMES = ('参数', '封装', '备注')

def now_iso() -> 'str':
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def normalize_status(value: 'Any') -> 'str':
    text = str(value or '').strip().lower()
    if text in STATUSES:
        return text
    reverse = {label: key for key, label in STATUS_LABELS.items()}
    return reverse.get(str(value or '').strip(), STATUS_PENDING)

def _clean_text(value: 'Any', default: 'str'='') -> 'str':
    if value is None:
        return default
    return str(value).strip()

def _natural_key(text: 'str') -> 'list':
    return [int(part) if part.isdigit() else part.lower() for part in re.split('(\\d+)', text or '')]

CODE_ORIGINS = ('auto', 'manual', 'silk')
_AUTO_CODE_RE = re.compile('^(X|TXT)\\d+$', re.IGNORECASE)

def _guess_code_origin(refdes: 'str', source: 'str') -> 'str':
    '''旧工程没有 code_origin：X1/TXT1 这种和 AI/自动检测给的位号算自动编号，其余算人工。'''

    if _AUTO_CODE_RE.match(refdes or '') or source in ('ai', 'ocr', 'auto'):
        return 'auto'
    return 'manual'

@dataclass
class Param:
    name: 'str'
    value: 'str' = ''
    def __post_init__(self) -> 'None':
        self.name = _clean_text(self.name)
        self.value = _clean_text(self.value)

    def to_dict(self) -> 'dict[str, str]':
        return {'name': self.name, 'value': self.value}

    @classmethod
    def from_dict(cls, raw: 'Any') -> "'Param'":
        if isinstance(raw, Param):
            return cls(raw.name, raw.value)
        if isinstance(raw, dict):
            return cls(_clean_text(raw.get('name')), _clean_text(raw.get('value')))
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            return cls(_clean_text(raw[0]), _clean_text(raw[1]))
        return cls('', _clean_text(raw))


def _probe_rects_from_raw(raw: 'dict[str, Any]') -> 'list':
    '''红框：新格式 probe_rects（最多 2 个）；兼容旧版单个 probe_rect。'''

    rects = raw.get('probe_rects')
    if rects is None:
        single = raw.get('probe_rect')
        rects = [single] if single else []
    return [r for r in list(rects or []) if r][:2]

@dataclass
class Component:
    refdes: 'str'
    bbox: 'BBox'
    category: 'str' = '未分类'
    core: 'list[Param]' = field(default_factory=list)
    extended: 'dict[str, str]' = field(default_factory=dict)
    status: 'str' = STATUS_PENDING
    notes: 'str' = ''
    source: 'str' = 'manual'
    angle: 'float' = 0.0
    id: 'str' = ''
    updated_at: 'str' = ''
    code_origin: 'str' = ''
    probe_rects: 'list[BBox]' = field(default_factory=list)
    def __post_init__(self) -> 'None':
        self.refdes = _clean_text(self.refdes, '未命名')
        self.probe_rects = [BBox.from_sequence(r) for r in list(self.probe_rects or [])[:2]]
        origin = _clean_text(self.code_origin).lower()
        if origin not in CODE_ORIGINS:
            origin = _guess_code_origin(self.refdes, _clean_text(self.source, 'manual'))
        self.code_origin = origin
        self.category = _clean_text(self.category, '未分类') or '未分类'
        self.bbox = BBox.from_sequence(self.bbox)
        self.core = [Param.from_dict(p) for p in list(self.core)[:CORE_SLOT_COUNT]]
        while len(self.core) < CORE_SLOT_COUNT:
            idx = len(self.core)
            self.core.append(Param(DEFAULT_CORE_NAMES[idx], ''))
        self.extended = {_clean_text(k): _clean_text(v) for k, v in dict(self.extended or {}).items() if _clean_text(k)}
        self.status = normalize_status(self.status)
        self.notes = _clean_text(self.notes)
        self.source = _clean_text(self.source, 'manual') or 'manual'
        self.id = self.id or f'cmp-{uuid.uuid4().hex[:10]}'
        self.updated_at = self.updated_at or now_iso()

    @property
    def status_label(self) -> 'str':
        return STATUS_LABELS[self.status]

    @property
    def status_color(self) -> 'str':
        return STATUS_COLORS[self.status]

    @property
    def primary_value(self) -> 'str':
        for param in self.core:
            if not param.value:
                continue
            return param.value
        return self.category

    def inline_lines(self, limit: 'int'=CORE_SLOT_COUNT) -> 'list[tuple[str, str]]':
        lines = []
        for index, param in enumerate(self.core[:limit]):
            if param.value or param.name:
                name = param.name or f'参数{index + 1}'
                lines.append((name, param.value))
        return lines

    def display_lines(self, limit: 'int'=CORE_SLOT_COUNT) -> 'list[tuple[str, str]]':
        '''气泡里显示的行：“封装”没填时换成“类型”（电阻、电容、三极管、芯片…）。'''

        lines = self.inline_lines(limit)
        for index, (name, value) in enumerate(lines):
            if name != '封装':
                continue
            if value:
                continue
            lines[index] = '类型', self.category
            break
        return lines

    def core_values(self) -> 'list[str]':
        return [param.value for param in self.core[:CORE_SLOT_COUNT]]

    def set_core_values(self, values: 'Iterable[str]') -> 'None':
        values_list = list(values)[:CORE_SLOT_COUNT]
        for index in range(CORE_SLOT_COUNT):
            if index < len(values_list):
                self.core[index].value = _clean_text(values_list[index])
        self.touch()

    def set_status(self, status: 'str') -> 'None':
        self.status = normalize_status(status)
        self.touch()

    def touch(self) -> 'None':
        self.updated_at = now_iso()

    def to_dict(self) -> 'dict[str, Any]':
        return {'id': self.id, 'refdes': self.refdes, 'category': self.category, 'bbox': self.bbox.as_list(), 'angle': round(float(self.angle), 3), 'core': [p.to_dict() for p in self.core], 'extended': dict(self.extended), 'status': self.status, 'notes': self.notes, 'source': self.source, 'code_origin': self.code_origin, 'probe_rects': [r.as_list() for r in self.probe_rects], 'updated_at': self.updated_at}

    @classmethod
    def from_dict(cls, raw: 'dict[str, Any]') -> "'Component'":
        raw = dict(raw or {})
        bbox_raw = raw.get('bbox')
        if bbox_raw is None:
            bbox_raw = raw.get('base_pixel_box')
        if bbox_raw is None:
            bbox_raw = [0, 0, 1, 1]
        core_raw = raw.get('core', raw.get('core_params', []))
        if isinstance(core_raw, dict):
            names = list(DEFAULT_CORE_NAMES)
            core = [Param(name, _clean_text(value)) for name, value in zip(names, list(core_raw.values())[:CORE_SLOT_COUNT])]
        else:
            core = [Param.from_dict(item) for item in list(core_raw or [])[:CORE_SLOT_COUNT]]
        extended = raw.get('extended', raw.get('extended_params', {}))
        return cls(refdes=_clean_text(raw.get('refdes') or raw.get('name') or '未命名', '未命名'), bbox=BBox.from_sequence(bbox_raw), category=_clean_text(raw.get('category'), '未分类'), core=core, extended={str(k): _clean_text(v) for k, v in dict(extended or {}).items()}, status=normalize_status(raw.get('status', STATUS_PENDING)), notes=_clean_text(raw.get('notes') or raw.get('sop_note')), source=_clean_text(raw.get('source'), 'manual'), angle=float(raw.get('angle', 0.0) or 0.0), id=_clean_text(raw.get('id')), updated_at=_clean_text(raw.get('updated_at')), code_origin=_clean_text(raw.get('code_origin')), probe_rects=_probe_rects_from_raw(raw))


@dataclass
class Fiducial:
    name: 'str'
    x: 'float'
    y: 'float'
    kind: 'str' = 'fiducial'
    radius: 'float' = 12.0
    def to_dict(self) -> 'dict[str, Any]':
        return {'name': self.name, 'x': round(float(self.x), 3), 'y': round(float(self.y), 3), 'kind': self.kind, 'radius': round(float(self.radius), 3)}

    @classmethod
    def from_dict(cls, raw: 'dict[str, Any]') -> "'Fiducial'":
        return cls(name=_clean_text(raw.get('name'), 'FID'), x=float(raw.get('x', 0.0)), y=float(raw.get('y', 0.0)), kind=_clean_text(raw.get('kind'), 'fiducial'), radius=float(raw.get('radius', 12.0)))


@dataclass
class Project:
    name: 'str' = '未命名工程'
    global_image: 'str' = 'assets/global_board.png'
    width: 'int' = 0
    height: 'int' = 0
    mm_per_px: 'float' = 0.0
    components: 'list[Component]' = field(default_factory=list)
    fiducials: 'list[Fiducial]' = field(default_factory=list)
    notes: 'str' = ''
    demo: 'bool' = False
    sparse_map: 'str' = ''
    structural_map: 'str' = ''
    map_mode: 'str' = 'full'
    schema_version: 'int' = SCHEMA_VERSION
    created_at: 'str' = field(default_factory=now_iso)
    updated_at: 'str' = field(default_factory=now_iso)
    extra: 'dict[str, Any]' = field(default_factory=dict)
    def __post_init__(self) -> 'None':
        self.name = _clean_text(self.name, '未命名工程') or '未命名工程'
        self.components = [c if isinstance(c, Component) else Component.from_dict(c) for c in self.components]
        self.fiducials = [f if isinstance(f, Fiducial) else Fiducial.from_dict(f) for f in self.fiducials]
        self.width = int(self.width)
        self.height = int(self.height)
        self.mm_per_px = float(self.mm_per_px or 0.0)
        self.sparse_map = _clean_text(self.sparse_map)
        self.structural_map = _clean_text(self.structural_map)
        self.map_mode = _clean_text(self.map_mode, 'full') or 'full'
        if self.map_mode not in ('full', 'sparse', 'hybrid'):
            self.map_mode = 'full'
        self._dedupe()

    def _dedupe(self) -> 'None':
        seen_ids = set()
        seen_refs = set()
        for comp in self.components:
            if not comp.id or comp.id in seen_ids:
                comp.id = f'cmp-{uuid.uuid4().hex[:10]}'
            seen_ids.add(comp.id)
            if not comp.refdes:
                comp.refdes = 'C1'
            base = comp.refdes.strip()
            candidate = base
            suffix = 2
            while candidate.lower() in seen_refs:
                candidate = f'{base}_{suffix}'
                suffix += 1
            comp.refdes = candidate
            seen_refs.add(candidate.lower())

    @property
    def image_size(self) -> 'tuple[int, int]':
        return self.width, self.height

    @property
    def count(self) -> 'int':
        return len(self.components)

    def find_by_id(self, component_id: 'str') -> 'Component | None':
        return next((c for c in self.components if c.id == component_id), None)

    def find_by_refdes(self, refdes: 'str') -> 'Component | None':
        target = refdes.strip().lower()
        return next((c for c in self.components if c.refdes.strip().lower() == target), None)

    def status_counts(self) -> 'dict[str, int]':
        counts = {status: 0 for status in STATUSES}
        for comp in self.components:
            counts[comp.status] = counts.get(comp.status, 0) + 1
        return counts

    def add_component(self, component: 'Component') -> 'Component':
        if not component.refdes or component.refdes == '未命名':
            component.refdes = self.next_refdes(_prefix_for_category(component.category))
        if any((c.refdes.lower() == component.refdes.lower() for c in self.components)):
            component.refdes = self.unique_refdes(component.refdes)
        if any((c.id == component.id for c in self.components)):
            component.id = f'cmp-{uuid.uuid4().hex[:10]}'
        self.components.append(component)
        self.touch()
        return component

    def remove_component(self, component_id: 'str') -> 'bool':
        before = len(self.components)
        self.components = [c for c in self.components if c.id != component_id]
        if len(self.components) != before:
            self.touch()
            return True
        return False

    def unique_refdes(self, preferred: 'str') -> 'str':
        base = _clean_text(preferred, 'C1') or 'C1'
        if not any((c.refdes.lower() == base.lower() for c in self.components)):
            return base
        match = re.match('^(.*?)(\\d+)$', base)
        prefix, number = (match.group(1), int(match.group(2))) if match else (base, 1)
        while True:
            candidate = f'{prefix}{number}'
            if not any((c.refdes.lower() == candidate.lower() for c in self.components)):
                return candidate
            number += 1

    def check_refdes(self, refdes: 'str', component_id: 'str'='') -> 'str':
        '''检查位号能否使用：返回错误说明，可用时返回空串。比较时不分大小写。'''

        text = _clean_text(refdes)
        if not text:
            return '位号不能为空。'
        if len(text) > 32:
            return '位号太长（最多 32 个字符）。'
        if any((ch.isspace() for ch in text)):
            return '位号里不能有空格。'
        other = self.find_by_refdes(text)
        if other is not None and other.id != component_id:
            return f'位号 {text} 已被另一个元件使用，位号必须唯一。'
        return ''

    def rename_component(self, component_id: 'str', refdes: 'str', *, origin: 'str'='manual') -> 'str':
        '''改位号（保证唯一）。成功返回空串，否则返回错误说明。'''

        comp = self.find_by_id(component_id)
        if comp is None:
            return '找不到该元件。'
        error = self.check_refdes(refdes, component_id)
        if error:
            return error
        text = _clean_text(refdes)
        if text != comp.refdes:
            comp.refdes = text
            comp.code_origin = origin if origin in CODE_ORIGINS else 'manual'
            comp.touch()
            self.touch()
        return ''

    def search(self, query: 'str', limit: 'int'=50) -> 'list[Component]':
        '''按位号查找：完全相同的排最前，其次是位号开头相同，再其次是位号/参数/备注里包含。'''

        q = _clean_text(query).lower()
        if not q:
            return []
        exact, starts, contains = [], [], []
        for comp in self.components:
            ref = comp.refdes.lower()
            if ref == q:
                exact.append(comp)
            elif ref.startswith(q):
                starts.append(comp)
            else:
                hay = ' '.join([ref, comp.category, *(p.value for p in comp.core), comp.notes]).lower()
                if q not in hay:
                    continue
                contains.append(comp)
        key = lambda c: _natural_key(c.refdes)
        return (exact + sorted(starts, key=key) + sorted(contains, key=key))[:limit]

    def next_refdes(self, prefix: 'str'='X') -> 'str':
        '''同前缀最小的空号：已有 R1、R2 就给 R3；删掉了 R1 则先把 R1 再用上，不浪费编号。'''

        prefix = _clean_text(prefix, 'X') or 'X'
        used = set()
        pattern = re.compile(f'^{re.escape(prefix)}(\\d+)$', re.IGNORECASE)
        for comp in self.components:
            match = pattern.match(comp.refdes)
            if match:
                used.add(int(match.group(1)))
        number = 1
        while number in used:
            number += 1
        return f'{prefix}{number}'

    def code_for_category(self, category: 'str', component_id: 'str'='', current: 'str'='') -> 'str':
        '''改类型时用的位号：当前位号已经是这个类别的前缀就保留，否则给该类别的下一个空号。'''

        prefix = _prefix_for_category(category)
        if current and refdes_prefix(current) == prefix and not self.check_refdes(current, component_id):
            return current
        return self.next_refdes(prefix)

    def touch(self) -> 'None':
        self.updated_at = now_iso()

    def to_dict(self) -> 'dict[str, Any]':
        return {'schema_version': SCHEMA_VERSION, 'name': self.name, 'global_image': self.global_image, 'width': self.width, 'height': self.height, 'mm_per_px': self.mm_per_px, 'demo': self.demo, 'sparse_map': self.sparse_map, 'structural_map': self.structural_map, 'map_mode': self.map_mode, 'components': [c.to_dict() for c in self.components], 'fiducials': [f.to_dict() for f in self.fiducials], 'notes': self.notes, 'created_at': self.created_at, 'updated_at': self.updated_at, 'extra': dict(self.extra)}

    @classmethod
    def from_dict(cls, raw: 'dict[str, Any]') -> "'Project'":
        raw = dict(raw or {})
        schema = int(raw.get('schema_version', SCHEMA_VERSION) or SCHEMA_VERSION)
        if schema > SCHEMA_VERSION:
            raise ValueError(f'工程版本 {schema} 高于当前程序支持的 {SCHEMA_VERSION}')
        return cls(name=_clean_text(raw.get('name'), '未命名工程'), global_image=_clean_text(raw.get('global_image'), 'assets/global_board.png'), width=int(raw.get('width', 0) or 0), height=int(raw.get('height', 0) or 0), mm_per_px=float(raw.get('mm_per_px', 0.0) or 0.0), components=[Component.from_dict(c) for c in raw.get('components', [])], fiducials=[Fiducial.from_dict(f) for f in raw.get('fiducials', [])], notes=_clean_text(raw.get('notes')), demo=bool(raw.get('demo', False)), sparse_map=_clean_text(raw.get('sparse_map')), structural_map=_clean_text(raw.get('structural_map')), map_mode=_clean_text(raw.get('map_mode'), 'full'), schema_version=schema, created_at=_clean_text(raw.get('created_at'), now_iso()), updated_at=_clean_text(raw.get('updated_at'), now_iso()), extra=dict(raw.get('extra', {}) or {}))


PREFIX_CATEGORY: 'dict[str, str]' = {'R': '电阻', 'RN': '排阻', 'RV': '电位器', 'C': '电容', 'L': '电感', 'FB': '磁珠', 'D': '二极管', 'LED': '二极管', 'ZD': '二极管', 'Q': '三极管', 'U': '芯片', 'IC': '芯片', 'J': '连接器', 'CN': '连接器', 'Y': '晶振', 'F': '保险丝', 'SW': '开关', 'K': '继电器', 'T': '变压器', 'BT': '电池', 'TP': '测试点', 'JP': '跳线', 'H': '安装孔', 'TXT': '丝印文字', 'X': '候选元件'}
TYPE_CHOICES: 'tuple[str, ...]' = ('电阻', '电容', '三极管', '芯片', '二极管', '电感', '磁珠', '排阻', '连接器', '晶振', '开关', '保险丝', '继电器', '测试点', '过孔', '安装孔', '丝印文字', '丝印符号', '候选元件', '未分类')
_CATEGORY_PREFIX_RULES: 'tuple[tuple[tuple[str, ...], str], ...]' = ((('丝印', '文字', 'text', 'label'), 'TXT'), (('候选', '未分类', 'candidate', 'component'), 'X'), (('排阻', 'resistor network', 'resistor_network'), 'RN'), (('电位器', 'potentiometer'), 'RV'), (('电阻', 'resistor'), 'R'), (('电容', 'capacitor'), 'C'), (('磁珠', 'ferrite'), 'FB'), (('电感', 'inductor'), 'L'), (('二极管', 'diode', 'led', '发光'), 'D'), (('晶体管', '三极管', 'mos', 'transistor'), 'Q'), (('晶振', 'crystal', 'oscillator'), 'Y'), (('芯片', '集成', 'mcu', 'integrated'), 'U'), (('连接', '接口', '插座', 'connector', 'header'), 'J'), (('保险', 'fuse'), 'F'), (('开关', '按键', 'switch', 'button'), 'SW'), (('继电器', 'relay'), 'K'), (('变压器', 'transformer'), 'T'), (('电池', 'battery'), 'BT'), (('测试点', 'test point', 'test_point'), 'TP'), (('跳线', 'jumper'), 'JP'), (('安装孔', 'mounting'), 'H'))
_REFDES_PREFIX_RE = re.compile('^([A-Za-z]+)\\s*\\d')

def _prefix_for_category(category: 'str') -> 'str':
    text = (category or '').strip().lower()
    if not text:
        return 'X'
    if text.upper() in PREFIX_CATEGORY:
        return text.upper()
    for words, prefix in _CATEGORY_PREFIX_RULES:
        if not any((word in text for word in words)):
            continue
        return prefix
    if text == 'ic' or text.startswith('ic'):
        return 'U'
    return 'X'

def prefix_for_category(category: 'str') -> 'str':
    '''类别 -> 位号前缀（电阻 R、电容 C、芯片 U…；认不出的是 X）。'''

    return _prefix_for_category(category)

def category_for_prefix(prefix: 'str') -> 'str':
    return PREFIX_CATEGORY.get((prefix or '').strip().upper(), '')

def refdes_prefix(refdes: 'str') -> 'str':
    '''位号的字母前缀：R12 -> R，TXT3 -> TXT，LED1 -> LED；没有数字时返回空串。'''

    match = _REFDES_PREFIX_RE.match((refdes or '').strip())
    if match:
        return match.group(1).upper()
    return ''

def renumber_by_category(project: "'Project'", *, include_verified: 'bool'=False, include_manual: 'bool'=False) -> 'list[tuple[str, str]]':
    '''按类别给自动位号重新编码：电阻 R1、R2…，电容 C1、C2…（从左上到右下逐行排序）。

    默认只动“程序编号 + 未核对”的元件；人工改过的位号、读自丝印的位号和已核对的元件保持不变，
    新编号会跳过它们占用的号码，所以整个工程里位号始终唯一。返回 [(旧位号, 新位号)]。
    '''

    targets = []
    for comp in project.components:
        if comp.status == STATUS_VERIFIED and not include_verified:
            continue
        if not comp.code_origin != 'auto' or include_manual:
            targets.append(comp)
    if not targets:
        return []
    old = {c.id: c.refdes for c in targets}
    for comp in targets:
        comp.refdes = f'__tmp_{comp.id}'
    heights = sorted((c.bbox.h for c in targets))
    row = max(8.0, float(heights[len(heights) // 2]) * 1.5)
    targets.sort(key=(lambda c: (int(c.bbox.center[1] // row), c.bbox.center[0])))
    changes = []
    for comp in targets:
        comp.refdes = project.next_refdes(_prefix_for_category(comp.category))
        if comp.refdes != old[comp.id]:
            changes.append((old[comp.id], comp.refdes))
            comp.touch()
    project.touch()
    return changes

def new_component(refdes: 'str', bbox: 'BBox', category: 'str'='未分类', value: 'str'='', package: 'str'='', note: 'str'='', source: 'str'='manual', code_origin: 'str'='') -> 'Component':
    comp = Component(code_origin=code_origin, refdes=refdes, bbox=bbox, category=category, core=[Param('参数', value), Param('封装', package), Param('备注', note)], source=source)
    return comp

