"""表笔检测：松开/清提示的状态机测试（不依赖 GUI、OpenCV）。"""
from __future__ import annotations

import ast
import dataclasses
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'


def _load_decide():
    """从源码抽出 ProbeConfig / ProbeHit / ProbeDetector._decide，避免导入 cv2。"""
    source = (SRC / 'pcb_ar' / 'core' / 'probe_detector.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    wanted = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in {'ProbeConfig', 'ProbeHit'}:
            wanted.append(node)
        if isinstance(node, ast.ClassDef) and node.name == 'ProbeDetector':
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '_decide':
                    wanted.append(item)
    if len(wanted) != 3:
        raise RuntimeError(f'expected ProbeConfig, ProbeHit, _decide; got { [type(n).__name__ for n in wanted] }')
    module = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {'annotations': None}
    # dataclass decorator must exist
    ns['dataclass'] = dataclasses.dataclass
    exec(compile(module, 'probe_detector.py', 'exec'), ns, ns)

    class FakeDetector:
        def __init__(self, config=None):
            self.config = config or ns['ProbeConfig']()
            self._cand_key = None
            self._cand_since = 0.0
            self._cand_frames = 0
            self._latched = None
            self._last_hit_t = -1e9
            self._miss = 0
            self._last_cand_t = None

        def decide(self, cand, t):
            return ns['_decide'](self, cand, t)

    return ns['ProbeConfig'], ns['ProbeHit'], FakeDetector


ProbeConfig, ProbeHit, FakeDetector = _load_decide()


def should_clear_hit_display(*, candidate, hit) -> bool:
    """界面规则：当前帧没有候选、也没有新命中 → 立刻清掉“表笔：…”。"""
    return hit is None and candidate is None


def should_clear_stale_hit(*, has_hit_text: bool, now: float, last_seen_t: float, grace_s: float) -> bool:
    """后台线程繁忙跳过检测时，命中提示按墙上时钟过期。"""
    return bool(has_hit_text) and (now - last_seen_t) >= grace_s


class ProbeDecideTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ProbeConfig()
        self.cfg.dwell_s = 0.15
        self.cfg.min_dwell_frames = 3
        self.cfg.repeat_s = 0.4
        self.cfg.release_grace_s = 0.3
        self.det = FakeDetector(self.cfg)
        self.cand = ('R12', 'lr')

    def _dwell(self, start: float = 1.0):
        # 3 frames spanning >= dwell_s (0.15)
        times = [start, start + 0.08, start + 0.16]
        hit = None
        for t in times:
            hit = self.det.decide(self.cand, t)
        return hit, times[-1]

    def test_needs_dwell_and_frames_before_hit(self):
        self.assertIsNone(self.det.decide(self.cand, 1.00))
        self.assertIsNone(self.det.decide(self.cand, 1.06))
        hit = self.det.decide(self.cand, 1.16)
        self.assertIsNotNone(hit)
        self.assertFalse(hit.repeat)
        self.assertEqual(hit.component_id, 'R12')
        self.assertEqual(hit.axis, 'lr')
        self.assertEqual(self.det._latched, self.cand)

    def test_latched_repeat_only_after_repeat_s(self):
        hit, t = self._dwell(1.0)
        self.assertIsNotNone(hit)
        self.assertIsNone(self.det.decide(self.cand, t + 0.1))
        again = self.det.decide(self.cand, t + 0.45)
        self.assertIsNotNone(again)
        self.assertTrue(again.repeat)

    def test_brief_miss_within_grace_keeps_latch(self):
        self._dwell(1.0)
        self.assertIsNone(self.det.decide(None, 1.20))
        # last cand was at 1.16
        self.assertIsNotNone(self.det._latched)
        self.assertIsNone(self.det.decide(None, 1.16 + 0.20))
        self.assertIsNotNone(self.det._latched)

    def test_wall_clock_release_on_single_late_miss(self):
        """旧逻辑要数满 2 个检测帧才松开；一帧迟到 0.5 秒也应松开。"""
        self._dwell(1.0)
        self.assertIsNotNone(self.det._latched)
        # 只来一帧 no-cand，但距离上次看到笔尖已经超过 0.3 s
        self.assertIsNone(self.det.decide(None, 1.16 + 0.50))
        self.assertIsNone(self.det._latched)
        self.assertEqual(self.det._miss, 0)

    def test_two_fast_misses_do_not_unlatch_before_grace(self):
        """两帧很快到达（例如 50 ms）不应因旧的 release_grace_frames=2 提前松开。"""
        self._dwell(1.0)
        self.assertIsNone(self.det.decide(None, 1.16 + 0.05))
        self.assertIsNone(self.det.decide(None, 1.16 + 0.10))
        self.assertIsNotNone(self.det._latched)
        self.assertIsNone(self.det.decide(None, 1.16 + 0.30))
        self.assertIsNone(self.det._latched)

    def test_same_component_can_report_again_after_release_and_dwell(self):
        self._dwell(1.0)
        self.det.decide(None, 1.16 + 0.35)
        self.assertIsNone(self.det._latched)
        self.assertIsNone(self.det.decide(self.cand, 2.00))
        self.assertIsNone(self.det.decide(self.cand, 2.06))
        hit = self.det.decide(self.cand, 2.16)
        self.assertIsNotNone(hit)
        self.assertFalse(hit.repeat)

    def test_other_component_unlatches_immediately(self):
        self._dwell(1.0)
        other = ('C3', 'lr')
        self.assertIsNone(self.det.decide(other, 1.30))
        self.assertIsNone(self.det._latched)
        self.assertEqual(self.det._cand_key, other)


class ProbeUiClearTests(unittest.TestCase):
    def test_no_tip_clears_immediately(self):
        self.assertTrue(should_clear_hit_display(candidate=None, hit=None))

    def test_keeps_display_while_candidate_present(self):
        self.assertFalse(should_clear_hit_display(candidate=('R12', 'lr'), hit=None))

    def test_keeps_display_on_new_hit(self):
        self.assertFalse(should_clear_hit_display(candidate=('R12', 'lr'), hit=object()))

    def test_stale_status_clears_on_wall_clock_even_if_worker_busy(self):
        self.assertFalse(should_clear_stale_hit(has_hit_text=True, now=1.2, last_seen_t=1.0, grace_s=0.3))
        self.assertTrue(should_clear_stale_hit(has_hit_text=True, now=1.31, last_seen_t=1.0, grace_s=0.3))
        self.assertFalse(should_clear_stale_hit(has_hit_text=False, now=2.0, last_seen_t=1.0, grace_s=0.3))


if __name__ == '__main__':
    unittest.main()
