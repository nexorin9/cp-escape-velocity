"""
临床路径逃逸速度预警器 - 告警事件生成模块测试

测试告警事件生成、过滤、聚合和摘要统计功能。
"""

import pytest
from datetime import datetime
from typing import List

from src.models import AlertEvent, EscapeVelocityResult, AlertLevel
from src.alert_generator import AlertGenerator, AlertSummary


def create_test_velocity_results() -> dict:
    """创建测试用逃逸速度计算结果"""
    results = {}

    # 心内科 NODE001：正常
    results["NODE001_心内科"] = EscapeVelocityResult(
        node_id="NODE001",
        dept="心内科",
        velocity=0.3,
        threshold=1.0,
        alert_level=AlertLevel.GREEN.value,
        is_escaped=False,
    )

    # 呼吸科 NODE002：黄色预警
    results["NODE002_呼吸科"] = EscapeVelocityResult(
        node_id="NODE002",
        dept="呼吸科",
        velocity=1.2,
        threshold=1.0,
        alert_level=AlertLevel.YELLOW.value,
        is_escaped=True,
    )

    # 呼吸科 NODE003：橙色预警
    results["NODE003_呼吸科"] = EscapeVelocityResult(
        node_id="NODE003",
        dept="呼吸科",
        velocity=1.8,
        threshold=1.0,
        alert_level=AlertLevel.ORANGE.value,
        is_escaped=True,
    )

    # 内分泌科 NODE004：红色预警
    results["NODE004_内分泌科"] = EscapeVelocityResult(
        node_id="NODE004",
        dept="内分泌科",
        velocity=2.5,
        threshold=1.0,
        alert_level=AlertLevel.RED.value,
        is_escaped=True,
    )

    # 急诊科 NODE005：红色预警
    results["NODE005_急诊科"] = EscapeVelocityResult(
        node_id="NODE005",
        dept="急诊科",
        velocity=3.0,
        threshold=1.0,
        alert_level=AlertLevel.RED.value,
        is_escaped=True,
    )

    return results


class TestAlertGenerator:
    """测试 AlertGenerator 类"""

    def test_generate_with_escaped_only(self):
        """测试 generate() 默认只包含逃逸告警"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        alerts = generator.generate(results)

        # 应该只包含非绿色的告警（4个：yellow, orange, red, red）
        assert len(alerts) == 4
        # 验证没有绿色告警
        assert all(a.level != AlertLevel.GREEN.value for a in alerts)

    def test_generate_include_escaped_only_false(self):
        """测试 generate() 包含未逃逸的非绿色告警"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        # Note: AlertEvent 不支持 green 级别，所以只有 yellow/orange/red 会生成
        # results 中没有未逃逸的非绿色告警（绿色会被跳过）
        alerts = generator.generate(results, include_escaped_only=False)

        # 应该只包含已逃逸的告警（因为没有未逃逸的非绿色告警）
        # 4 个告警（NODE002_呼吸科, NODE003_呼吸科, NODE004_内分泌科, NODE005_急诊科）都是 is_escaped=True
        assert len(alerts) == 4

    def test_generate_message_for_escaped(self):
        """测试逃逸告警消息生成"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        alerts = generator.generate(results)

        # 找到红色告警
        red_alerts = [a for a in alerts if a.level == AlertLevel.RED.value]
        assert len(red_alerts) == 2

        for alert in red_alerts:
            assert "逃逸" in alert.message
            # AlertEvent 包含 velocity，消息中应包含速度信息
            assert str(alert.velocity) in alert.message

    def test_filter_by_level(self):
        """测试按告警级别过滤"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        yellow_alerts = generator.filter_by_level(AlertLevel.YELLOW.value)
        assert len(yellow_alerts) == 1
        assert yellow_alerts[0].level == AlertLevel.YELLOW.value

        red_alerts = generator.filter_by_level(AlertLevel.RED.value)
        assert len(red_alerts) == 2
        assert all(a.level == AlertLevel.RED.value for a in red_alerts)

    def test_filter_by_department(self):
        """测试按科室过滤"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        respiratory_alerts = generator.filter_by_department("呼吸科")
        assert len(respiratory_alerts) == 2
        assert all(a.dept == "呼吸科" for a in respiratory_alerts)

    def test_filter_by_node(self):
        """测试按节点过滤"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        node_alerts = generator.filter_by_node("NODE002")
        assert len(node_alerts) == 1
        assert node_alerts[0].node_id == "NODE002"

    def test_aggregate_by_department(self):
        """测试按科室聚合"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        aggregated = generator.aggregate_by_department()

        assert "呼吸科" in aggregated
        assert len(aggregated["呼吸科"]) == 2
        assert "内分泌科" in aggregated
        assert len(aggregated["内分泌科"]) == 1
        assert "急诊科" in aggregated
        assert len(aggregated["急诊科"]) == 1

    def test_aggregate_by_node(self):
        """测试按节点聚合"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        aggregated = generator.aggregate_by_node()

        assert "NODE002" in aggregated
        assert len(aggregated["NODE002"]) == 1
        assert "NODE003" in aggregated
        assert len(aggregated["NODE003"]) == 1

    def test_get_summary(self):
        """测试告警摘要统计"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        summary = generator.get_summary()

        assert summary.total_alerts == 4
        assert summary.by_level["yellow"] == 1
        assert summary.by_level["orange"] == 1
        assert summary.by_level["red"] == 2
        assert summary.by_level.get("green", 0) == 0

    def test_get_summary_high_risk_departments(self):
        """测试高危科室排名"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        summary = generator.get_summary()

        # 呼吸科有 2 个告警，排名第一
        assert summary.high_risk_departments[0] == ("呼吸科", 2)
        # 内分泌科和急诊科各有 1 个
        assert summary.high_risk_departments[1][1] == 1

    def test_get_summary_critical_alerts(self):
        """测试红色告警列表"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        summary = generator.get_summary()

        assert len(summary.critical_alerts) == 2
        assert all(a.level == AlertLevel.RED.value for a in summary.critical_alerts)

    def test_get_high_risk_departments_top_n(self):
        """测试获取前 N 名高危科室"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        top3 = generator.get_high_risk_departments(top_n=3)
        assert len(top3) == 3

        top1 = generator.get_high_risk_departments(top_n=1)
        assert len(top1) == 1
        assert top1[0] == ("呼吸科", 2)

    def test_get_alerts_by_level_summary(self):
        """测试按级别分组告警"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        by_level = generator.get_alerts_by_level_summary()

        assert len(by_level["yellow"]) == 1
        assert len(by_level["orange"]) == 1
        assert len(by_level["red"]) == 2

    def test_to_dict(self):
        """测试导出为字典"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        output = generator.to_dict()

        assert "alerts" in output
        assert "summary" in output
        assert len(output["alerts"]) == 4
        assert output["summary"]["total_alerts"] == 4

    def test_get_all_alerts(self):
        """测试获取所有告警"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        alerts = generator.get_all_alerts()
        assert len(alerts) == 4

    def test_get_total_count(self):
        """测试获取告警总数"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        count = generator.get_total_count()
        assert count == 4

    def test_empty_results(self):
        """测试空结果"""
        generator = AlertGenerator()
        alerts = generator.generate({})

        assert len(alerts) == 0
        summary = generator.get_summary()
        assert summary.total_alerts == 0

    def test_results_stored(self):
        """测试结果存储"""
        results = create_test_velocity_results()
        generator = AlertGenerator()
        generator.generate(results)

        assert generator.results is results
        assert len(generator.results) == 5


class TestAlertEventCreate:
    """测试 AlertEvent.create() 工厂方法"""

    def test_create_with_valid_data(self):
        """测试创建有效告警"""
        alert = AlertEvent.create(
            dept="心内科",
            node_id="NODE001",
            velocity=1.5,
            level="yellow",
            message="测试告警",
        )

        assert alert.alert_id is not None
        assert len(alert.alert_id) == 8
        assert alert.dept == "心内科"
        assert alert.node_id == "NODE001"
        assert alert.velocity == 1.5
        assert alert.level == "yellow"
        assert alert.message == "测试告警"
        assert alert.timestamp is not None

    def test_create_unique_ids(self):
        """测试每次创建生成唯一 ID"""
        alert1 = AlertEvent.create(
            dept="心内科",
            node_id="NODE001",
            velocity=1.0,
            level="yellow",
            message="告警1",
        )
        alert2 = AlertEvent.create(
            dept="心内科",
            node_id="NODE001",
            velocity=2.0,
            level="red",
            message="告警2",
        )

        assert alert1.alert_id != alert2.alert_id


class TestAlertSummary:
    """测试 AlertSummary 数据类"""

    def test_alert_summary_to_dict(self):
        """测试摘要转换为字典"""
        summary = AlertSummary(
            total_alerts=5,
            by_level={"yellow": 2, "red": 3},
            by_department={"心内科": 3, "呼吸科": 2},
            high_risk_departments=[("心内科", 3), ("呼吸科", 2)],
            critical_alerts=[],
        )

        result = summary.to_dict()

        assert result["total_alerts"] == 5
        assert result["by_level"]["yellow"] == 2
        assert result["by_level"]["red"] == 3
        assert result["high_risk_departments"] == [("心内科", 3), ("呼吸科", 2)]


class TestAlertGeneratorEdgeCases:
    """测试边界情况"""

    def test_all_green_alerts_filtered(self):
        """测试所有绿色告警被过滤"""
        results = {
            "NODE001_心内科": EscapeVelocityResult(
                node_id="NODE001",
                dept="心内科",
                velocity=0.3,
                threshold=1.0,
                alert_level=AlertLevel.GREEN.value,
                is_escaped=False,
            ),
            "NODE002_呼吸科": EscapeVelocityResult(
                node_id="NODE002",
                dept="呼吸科",
                velocity=0.5,
                threshold=1.0,
                alert_level=AlertLevel.GREEN.value,
                is_escaped=False,
            ),
        }

        generator = AlertGenerator()
        alerts = generator.generate(results)

        assert len(alerts) == 0

    def test_only_red_alerts(self):
        """测试只有红色告警"""
        results = {
            "NODE001_心内科": EscapeVelocityResult(
                node_id="NODE001",
                dept="心内科",
                velocity=5.0,
                threshold=1.0,
                alert_level=AlertLevel.RED.value,
                is_escaped=True,
            ),
        }

        generator = AlertGenerator()
        alerts = generator.generate(results)

        assert len(alerts) == 1
        assert alerts[0].level == AlertLevel.RED.value

    def test_aggregate_empty(self):
        """测试空告警聚合"""
        generator = AlertGenerator()
        generator.generate({})

        by_dept = generator.aggregate_by_department()
        by_node = generator.aggregate_by_node()

        assert len(by_dept) == 0
        assert len(by_node) == 0
