"""
临床路径逃逸速度预警器 - 告警事件生成模块

本模块实现告警事件生成器，根据逃逸速度计算结果生成结构化的告警事件列表，
支持按级别过滤、按科室/节点聚合和摘要统计。
"""

from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from .models import AlertEvent, EscapeVelocityResult, AlertLevel


@dataclass
class AlertSummary:
    """
    告警摘要统计

    Attributes:
        total_alerts: 告警总数
        by_level: 各级别告警数量
        by_department: 各科室告警数量
        high_risk_departments: 高危科室排名（告警数量降序）
        critical_alerts: 红色告警列表
    """
    total_alerts: int
    by_level: Dict[str, int]
    by_department: Dict[str, int]
    high_risk_departments: List[Tuple[str, int]]
    critical_alerts: List[AlertEvent]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_alerts": self.total_alerts,
            "by_level": self.by_level,
            "by_department": self.by_department,
            "high_risk_departments": self.high_risk_departments,
            "critical_alerts": [a.to_dict() for a in self.critical_alerts],
        }


class AlertGenerator:
    """
    告警事件生成器

    根据 EscapeVelocityResult 逃逸速度计算结果生成结构化的告警事件列表，
    支持按告警级别过滤、按科室/节点聚合，以及生成告警摘要统计。

    Attributes:
        alerts: 生成的告警事件列表
        results: 关联的逃逸速度计算结果字典
    """

    def __init__(self):
        """初始化告警事件生成器"""
        self.alerts: List[AlertEvent] = []
        self.results: Dict[str, EscapeVelocityResult] = {}

    def generate(
        self,
        velocity_results: Dict[str, EscapeVelocityResult],
        include_escaped_only: bool = True,
    ) -> List[AlertEvent]:
        """
        遍历所有 EscapeVelocityResult，生成 AlertEvent

        对每个逃逸速度结果：
        1. 如果 is_escaped 为 True 或 include_escaped_only 为 False，生成告警事件
        2. 生成描述性告警信息
        3. 跳过绿色正常告警（除非 include_escaped_only 为 False）

        注意：AlertEvent 只支持 yellow/orange/red 告警级别，不支持 green。

        Args:
            velocity_results: 逃逸速度计算结果字典（key -> EscapeVelocityResult）
            include_escaped_only: 是否只包含已逃逸的告警（默认 True，即只生成黄/橙/红告警）

        Returns:
            生成的告警事件列表
        """
        self.results = velocity_results
        self.alerts = []

        for key, result in velocity_results.items():
            # 跳过绿色正常告警
            if result.alert_level == AlertLevel.GREEN.value:
                if include_escaped_only:
                    continue
                else:
                    # AlertEvent 不支持 green 级别，所以仍然跳过
                    continue

            # 如果只包含已逃逸的告警，跳过未逃逸的非绿色告警
            if include_escaped_only and not result.is_escaped:
                continue

            # 生成告警消息
            message = self._generate_message(result)

            # 创建告警事件
            alert = AlertEvent.create(
                dept=result.dept,
                node_id=result.node_id,
                velocity=result.velocity,
                level=result.alert_level,
                message=message,
            )
            self.alerts.append(alert)

        return self.alerts

    def _generate_message(self, result: EscapeVelocityResult) -> str:
        """
        根据逃逸速度结果生成描述性告警消息

        Args:
            result: 逃逸速度计算结果

        Returns:
            告警描述消息
        """
        level_names = {
            "green": "正常",
            "yellow": "黄色预警",
            "orange": "橙色预警",
            "red": "红色预警",
        }
        level_name = level_names.get(result.alert_level, result.alert_level)

        if result.is_escaped:
            msg = (
                f"【{level_name}】节点 {result.node_id} 在科室 {result.dept} "
                f"发生逃逸！当前逃逸速度 {result.velocity:.4f}/天，"
                f"超过阈值 {result.threshold:.4f}/天，"
                f"超出比例 {result.velocity / result.threshold:.2f} 倍。"
            )
        else:
            msg = (
                f"【{level_name}】节点 {result.node_id} 在科室 {result.dept} "
                f"当前逃逸速度 {result.velocity:.4f}/天，"
                f"阈值为 {result.threshold:.4f}/天。"
            )

        return msg

    def filter_by_level(self, level: str) -> List[AlertEvent]:
        """
        按告警级别过滤告警事件

        Args:
            level: 告警级别（green/yellow/orange/red）

        Returns:
            该级别的告警事件列表
        """
        return [a for a in self.alerts if a.level == level]

    def filter_by_department(self, dept: str) -> List[AlertEvent]:
        """
        按科室过滤告警事件

        Args:
            dept: 科室名称

        Returns:
            该科室的告警事件列表
        """
        return [a for a in self.alerts if a.dept == dept]

    def filter_by_node(self, node_id: str) -> List[AlertEvent]:
        """
        按节点过滤告警事件

        Args:
            node_id: 节点 ID

        Returns:
            该节点的告警事件列表
        """
        return [a for a in self.alerts if a.node_id == node_id]

    def aggregate_by_department(self) -> Dict[str, List[AlertEvent]]:
        """
        按科室聚合告警事件

        Returns:
            科室名称到告警事件列表的字典
        """
        aggregated: Dict[str, List[AlertEvent]] = defaultdict(list)
        for alert in self.alerts:
            aggregated[alert.dept].append(alert)
        return dict(aggregated)

    def aggregate_by_node(self) -> Dict[str, List[AlertEvent]]:
        """
        按节点聚合告警事件

        Returns:
            节点 ID 到告警事件列表的字典
        """
        aggregated: Dict[str, List[AlertEvent]] = defaultdict(list)
        for alert in self.alerts:
            aggregated[alert.node_id].append(alert)
        return dict(aggregated)

    def get_summary(self) -> AlertSummary:
        """
        生成告警摘要统计

        统计内容包括：
        - 告警总数
        - 各级别告警数量
        - 各科室告警数量
        - 高危科室排名
        - 红色告警列表

        Returns:
            告警摘要统计对象
        """
        # 各级别告警数量
        by_level: Dict[str, int] = defaultdict(int)
        for alert in self.alerts:
            by_level[alert.level] += 1

        # 各科室告警数量
        by_department: Dict[str, int] = defaultdict(int)
        for alert in self.alerts:
            by_department[alert.dept] += 1

        # 高危科室排名（按告警数量降序）
        high_risk = sorted(
            by_department.items(), key=lambda x: x[1], reverse=True
        )

        # 红色告警列表
        critical_alerts = self.filter_by_level(AlertLevel.RED.value)

        return AlertSummary(
            total_alerts=len(self.alerts),
            by_level=dict(by_level),
            by_department=dict(by_department),
            high_risk_departments=high_risk,
            critical_alerts=critical_alerts,
        )

    def get_high_risk_departments(self, top_n: int = 5) -> List[Tuple[str, int]]:
        """
        获取高危科室排名

        Args:
            top_n: 返回前 N 名

        Returns:
            (科室名称, 告警数量) 列表，按告警数量降序
        """
        summary = self.get_summary()
        return summary.high_risk_departments[:top_n]

    def get_alerts_by_level_summary(self) -> Dict[str, List[AlertEvent]]:
        """
        按告警级别分组返回告警事件

        Returns:
            级别到告警事件列表的字典
        """
        result: Dict[str, List[AlertEvent]] = {
            "yellow": [],
            "orange": [],
            "red": [],
        }
        for alert in self.alerts:
            if alert.level in result:
                result[alert.level].append(alert)
        return result

    def to_dict(self) -> Dict[str, Any]:
        """
        导出所有告警事件和统计信息为字典

        Returns:
            包含告警事件列表和摘要统计的字典
        """
        summary = self.get_summary()
        return {
            "alerts": [alert.to_dict() for alert in self.alerts],
            "summary": summary.to_dict(),
        }

    def get_all_alerts(self) -> List[AlertEvent]:
        """
        获取所有生成的告警事件

        Returns:
            告警事件列表
        """
        return self.alerts

    def get_total_count(self) -> int:
        """
        获取告警总数

        Returns:
            告警事件总数
        """
        return len(self.alerts)
