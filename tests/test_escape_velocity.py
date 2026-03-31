"""
临床路径逃逸速度预警器 - 逃逸速度计算引擎测试

测试逃逸速度计算、动态阈值和告警分级功能。
"""

import pytest
from datetime import datetime, timedelta
from typing import List
from unittest.mock import MagicMock

from src.models import DeviationRecord, EscapeVelocityResult, AlertLevel
from src.escape_velocity import EscapeVelocityEngine
from src.config import DetectionConfig, AlertThreshold, TimeWindow
from src.survival_analysis import KaplanMeierAnalyzer


def create_test_records() -> List[DeviationRecord]:
    """创建测试用偏差记录"""
    base_time = datetime(2026, 1, 1)
    records = []

    # 节点 NODE001 + 心内科：10 条记录（速率 = 10/30 = 0.333）
    for i in range(10):
        event_time = base_time + timedelta(days=i + 1)
        record = DeviationRecord(
            patient_id=f"P{i}",
            path_id="PATH001",
            node_id="NODE001",
            department="心内科",
            doctor_id="DOC001",
            event_time=event_time,
            deviation_type="minor",
        )
        records.append(record)

    # 节点 NODE002 + 呼吸科：60 条记录（速率 = 60/30 = 2.0，超过阈值）
    for i in range(60):
        event_time = base_time + timedelta(days=i % 30 + 1)
        record = DeviationRecord(
            patient_id=f"P{i + 100}",
            path_id="PATH001",
            node_id="NODE002",
            department="呼吸科",
            doctor_id="DOC002",
            event_time=event_time,
            deviation_type="moderate",
        )
        records.append(record)

    # 节点 NODE003 + 内分泌科：5 条记录（速率 = 5/30 = 0.167）
    for i in range(5):
        event_time = base_time + timedelta(days=i * 3 + 1)
        record = DeviationRecord(
            patient_id=f"P{i + 200}",
            path_id="PATH002",
            node_id="NODE003",
            department="内分泌科",
            doctor_id="DOC003",
            event_time=event_time,
            deviation_type="severe",
        )
        records.append(record)

    return records


class TestEscapeVelocityEngineInit:
    """测试 EscapeVelocityEngine 初始化"""

    def test_default_config(self):
        """测试默认配置初始化"""
        engine = EscapeVelocityEngine()
        assert engine.config is not None
        assert isinstance(engine.config, DetectionConfig)

    def test_custom_config(self):
        """测试自定义配置初始化"""
        config = DetectionConfig.default()
        engine = EscapeVelocityEngine(config=config)
        assert engine.config == config

    def test_initial_results_empty(self):
        """测试初始状态结果为空"""
        engine = EscapeVelocityEngine()
        assert engine.results == {}
        assert engine.records == []


class TestComputeVelocity:
    """测试 compute_velocity 方法"""

    def test_empty_records(self):
        """测试空记录列表"""
        engine = EscapeVelocityEngine()
        velocity = engine.compute_velocity([], "NODE001", "心内科")
        assert velocity == 0.0

    def test_no_matching_records(self):
        """测试无匹配记录"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        velocity = engine.compute_velocity(records, "NONEXISTENT", "未知科室")
        assert velocity == 0.0

    def test_velocity_calculation(self):
        """测试速率计算"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        # 心内科 NODE001：10 条记录 / 30 天 = 0.333
        velocity = engine.compute_velocity(records, "NODE001", "心内科")
        assert abs(velocity - 10 / 30) < 0.001

    def test_velocity_high_rate(self):
        """测试高速率节点"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        # 呼吸科 NODE002：60 条记录 / 30 天 = 2.0
        velocity = engine.compute_velocity(records, "NODE002", "呼吸科")
        assert abs(velocity - 60 / 30) < 0.001

    def test_velocity_custom_window(self):
        """测试自定义时间窗口"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        # 15 天窗口
        velocity = engine.compute_velocity(
            records, "NODE001", "心内科", time_window_days=15
        )
        assert abs(velocity - 10 / 15) < 0.001

    def test_velocity_zero_window(self):
        """测试零窗口（边界情况）"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        # 如果窗口为 0，速率应为无穷大，但我们保护为 0
        velocity = engine.compute_velocity(
            records, "NODE001", "心内科", time_window_days=0
        )
        # 避免除零，返回 0
        assert velocity == 0.0


class TestGetDynamicThreshold:
    """测试 get_dynamic_threshold 方法"""

    def test_no_km_analyzer(self):
        """测试无 Kaplan-Meier 分析器时使用固定阈值"""
        engine = EscapeVelocityEngine()
        threshold = engine.get_dynamic_threshold("NODE001", "心内科")
        assert threshold == engine.config.alert_threshold.escape_velocity

    def test_with_km_analyzer(self):
        """测试使用 Kaplan-Meier 分析器计算动态阈值"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        # 先运行 KM 分析
        km_analyzer = KaplanMeierAnalyzer(engine.config)
        km_analyzer.fit(records, group_by_node=True, group_by_dept=True)

        threshold = engine.get_dynamic_threshold(
            node_id="NODE001", dept="心内科", km_analyzer=km_analyzer
        )
        # 动态阈值应该大于等于基础阈值
        assert threshold >= engine.config.alert_threshold.escape_velocity

    def test_none_median_survival(self):
        """测试无法计算中位存活时间时使用固定阈值"""
        engine = EscapeVelocityEngine()
        mock_km = MagicMock()
        mock_km.get_median_survival_time.return_value = None

        threshold = engine.get_dynamic_threshold(
            node_id="NODE001", dept="心内科", km_analyzer=mock_km
        )
        assert threshold == engine.config.alert_threshold.escape_velocity


class TestIsEscaped:
    """测试 is_escaped 方法"""

    def test_below_threshold(self):
        """测试速率低于阈值（未逃逸）"""
        engine = EscapeVelocityEngine()
        is_escaped = engine.is_escaped(0.1, threshold=0.5)
        assert is_escaped is False

    def test_above_threshold(self):
        """测试速率高于阈值（逃逸）"""
        engine = EscapeVelocityEngine()
        is_escaped = engine.is_escaped(0.6, threshold=0.5)
        assert is_escaped is True

    def test_equal_to_threshold(self):
        """测试速率等于阈值（边界情况）"""
        engine = EscapeVelocityEngine()
        is_escaped = engine.is_escaped(0.5, threshold=0.5)
        assert is_escaped is False  # 大于才逃逸

    def test_auto_threshold_with_km(self):
        """测试自动获取阈值"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        km_analyzer = KaplanMeierAnalyzer(engine.config)
        km_analyzer.fit(records, group_by_node=True, group_by_dept=True)

        # 先运行 analyze，它会使用 km_analyzer 计算动态阈值
        results = engine.analyze(records, km_analyzer=km_analyzer)

        # 验证结果存在
        result = engine.get_velocity("NODE001", "心内科")
        assert result is not None
        # 验证 NODE001 心内科速率约 0.333
        assert abs(result.velocity - 10 / 30) < 0.01


class TestClassifyAlertLevel:
    """测试 classify_alert_level 方法"""

    def test_green_level(self):
        """测试绿色正常级别"""
        engine = EscapeVelocityEngine()
        level = engine.classify_alert_level(0.3, threshold=0.5)
        assert level == AlertLevel.GREEN.value

    def test_yellow_level(self):
        """测试黄色预警级别"""
        engine = EscapeVelocityEngine()
        # 阈值 0.5，黄色区间 0.5 < v <= 0.75
        level = engine.classify_alert_level(0.6, threshold=0.5)
        assert level == AlertLevel.YELLOW.value

    def test_orange_level(self):
        """测试橙色预警级别"""
        engine = EscapeVelocityEngine()
        # 阈值 0.5，橙色区间 0.75 < v <= 1.0
        level = engine.classify_alert_level(0.9, threshold=0.5)
        assert level == AlertLevel.ORANGE.value

    def test_red_level(self):
        """测试红色预警级别"""
        engine = EscapeVelocityEngine()
        # 阈值 0.5，红色区间 v > 1.0
        level = engine.classify_alert_level(1.5, threshold=0.5)
        assert level == AlertLevel.RED.value

    def test_boundary_yellow_orange(self):
        """测试黄色/橙色边界"""
        engine = EscapeVelocityEngine()
        # orange_threshold = 1.5，ratio = 0.75/0.5 = 1.5，当 ratio == orange_threshold 时为橙色
        level = engine.classify_alert_level(0.75, threshold=0.5)
        assert level == AlertLevel.ORANGE.value

    def test_boundary_green_yellow(self):
        """测试绿色/黄色边界"""
        engine = EscapeVelocityEngine()
        # yellow_threshold = 1.0，ratio = 0.5/0.5 = 1.0，当 ratio == yellow_threshold 时为黄色
        level = engine.classify_alert_level(0.5, threshold=0.5)
        assert level == AlertLevel.YELLOW.value

    def test_boundary_orange_red(self):
        """测试橙色/红色边界"""
        engine = EscapeVelocityEngine()
        # red_threshold = 2.0
        level = engine.classify_alert_level(1.0, threshold=0.5)
        assert level == AlertLevel.ORANGE.value


class TestAnalyze:
    """测试 analyze 方法"""

    def test_empty_records(self):
        """测试空记录列表"""
        engine = EscapeVelocityEngine()
        results = engine.analyze([])
        assert results == {}

    def test_basic_analysis(self):
        """测试基本分析功能"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        results = engine.analyze(records)

        assert len(results) > 0
        assert all(isinstance(r, EscapeVelocityResult) for r in results.values())

    def test_analysis_with_km(self):
        """测试带 Kaplan-Meier 分析的分析"""
        records = create_test_records()
        engine = EscapeVelocityEngine()

        km_analyzer = KaplanMeierAnalyzer(engine.config)
        km_analyzer.fit(records, group_by_node=True, group_by_dept=True)

        results = engine.analyze(records, km_analyzer=km_analyzer)

        assert len(results) > 0
        for key, result in results.items():
            assert result.velocity >= 0
            assert result.threshold >= 0
            assert result.alert_level in [l.value for l in AlertLevel]

    def test_analysis_by_node_only(self):
        """测试仅按节点分组分析"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        results = engine.analyze(
            records, group_by_node=True, group_by_dept=False
        )
        assert len(results) > 0

    def test_analysis_by_dept_only(self):
        """测试仅按科室分组分析"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        results = engine.analyze(
            records, group_by_node=False, group_by_dept=True
        )
        assert len(results) > 0

    def test_global_analysis(self):
        """测试全局分析"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        results = engine.analyze(
            records, group_by_node=False, group_by_dept=False
        )
        assert "GLOBAL" in results
        assert results["GLOBAL"].velocity > 0

    def test_high_risk_node_detected(self):
        """测试高风险节点检测"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        results = engine.analyze(records)

        # 呼吸科 NODE002 速率 2.0，应该触发告警
        node002_result = engine.get_velocity("NODE002", "呼吸科")
        if node002_result:
            assert node002_result.velocity >= 1.0


class TestGetVelocity:
    """测试 get_velocity 方法"""

    def test_get_existing_velocity(self):
        """测试获取已存在的节点"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        result = engine.get_velocity("NODE001", "心内科")
        assert result is not None
        assert result.node_id == "NODE001"
        assert result.dept == "心内科"

    def test_get_nonexistent_velocity(self):
        """测试获取不存在的节点"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        result = engine.get_velocity("NONEXISTENT", "未知科室")
        assert result is None


class TestGetEscapedNodes:
    """测试 get_escaped_nodes 方法"""

    def test_get_escaped_nodes(self):
        """测试获取已逃逸节点"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        escaped = engine.get_escaped_nodes()
        assert isinstance(escaped, list)
        assert all(r.is_escaped for r in escaped)


class TestGetAlertsByLevel:
    """测试 get_alerts_by_level 方法"""

    def test_get_alerts_by_level(self):
        """测试按告警级别过滤"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        red_alerts = engine.get_alerts_by_level("red")
        assert all(r.alert_level == "red" for r in red_alerts)

        yellow_alerts = engine.get_alerts_by_level("yellow")
        assert all(r.alert_level == "yellow" for r in yellow_alerts)


class TestGetHighRiskDepartments:
    """测试 get_high_risk_departments 方法"""

    def test_high_risk_ranking(self):
        """测试高危科室排名"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        rankings = engine.get_high_risk_departments()
        assert isinstance(rankings, list)
        assert all(isinstance(d, str) and isinstance(v, float) for d, v in rankings)

        # 应该按速率降序排列
        if len(rankings) >= 2:
            assert rankings[0][1] >= rankings[1][1]


class TestToDict:
    """测试 to_dict 方法"""

    def test_to_dict_structure(self):
        """测试导出字典结构"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        d = engine.to_dict()

        assert "results" in d
        assert "summary" in d
        assert "total_nodes" in d["summary"]
        assert "escaped_nodes" in d["summary"]
        assert "alert_level_counts" in d["summary"]

    def test_to_dict_serialization(self):
        """测试字典序列化"""
        records = create_test_records()
        engine = EscapeVelocityEngine()
        engine.analyze(records)

        d = engine.to_dict()

        # 验证结果可以序列化
        import json
        json_str = json.dumps(d)
        assert json_str is not None


class TestEscapeVelocityResultValidation:
    """测试 EscapeVelocityResult 数据验证"""

    def test_result_negative_velocity(self):
        """测试负速率验证"""
        with pytest.raises(ValueError):
            EscapeVelocityResult(
                node_id="NODE001",
                dept="心内科",
                velocity=-0.1,
                threshold=0.5,
                alert_level="green",
                is_escaped=False,
            )

    def test_result_negative_threshold(self):
        """测试负阈值验证"""
        with pytest.raises(ValueError):
            EscapeVelocityResult(
                node_id="NODE001",
                dept="心内科",
                velocity=0.1,
                threshold=-0.5,
                alert_level="green",
                is_escaped=False,
            )

    def test_result_invalid_alert_level(self):
        """测试无效告警级别"""
        with pytest.raises(ValueError):
            EscapeVelocityResult(
                node_id="NODE001",
                dept="心内科",
                velocity=0.1,
                threshold=0.5,
                alert_level="invalid",
                is_escaped=False,
            )

    def test_result_empty_node_id(self):
        """测试空节点 ID"""
        with pytest.raises(ValueError):
            EscapeVelocityResult(
                node_id="",
                dept="心内科",
                velocity=0.1,
                threshold=0.5,
                alert_level="green",
                is_escaped=False,
            )

    def test_result_to_dict(self):
        """测试结果转换为字典"""
        result = EscapeVelocityResult(
            node_id="NODE001",
            dept="心内科",
            velocity=0.333,
            threshold=0.5,
            alert_level="green",
            is_escaped=False,
        )

        d = result.to_dict()
        assert d["node_id"] == "NODE001"
        assert d["dept"] == "心内科"
        assert abs(d["velocity"] - 0.333) < 0.001
        assert d["alert_level"] == "green"
        assert d["is_escaped"] is False
