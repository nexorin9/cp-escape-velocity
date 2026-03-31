"""
临床路径逃逸速度预警器 - 逃逸速度计算引擎

本模块实现逃逸速度计算引擎，根据 Kaplan-Meier 存活曲线分析结果
计算每个节点的动态逃逸速度阈值，并生成分级告警。
"""

from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd

from .models import DeviationRecord, EscapeVelocityResult, AlertLevel
from .config import DetectionConfig
from .survival_analysis import KaplanMeierAnalyzer, GroupKey


class EscapeVelocityEngine:
    """
    逃逸速度计算引擎

    根据偏差记录和 Kaplan-Meier 分析结果，计算每个节点的逃逸速度，
    并与动态阈值比较，生成黄/橙/红三级告警。

    Attributes:
        config: 检测配置
        km_analyzer: Kaplan-Meier 分析器（可选，用于计算动态阈值）
        results: 各分组（节点+科室）的逃逸速度计算结果
        records: 偏差记录列表
        df: 偏差记录 DataFrame
    """

    def __init__(self, config: Optional[DetectionConfig] = None):
        """
        初始化逃逸速度计算引擎

        Args:
            config: 检测配置（包含告警阈值和时间窗口配置）
        """
        self.config = config or DetectionConfig.default()
        self.km_analyzer: Optional[KaplanMeierAnalyzer] = None
        self.results: Dict[str, EscapeVelocityResult] = {}
        self.records: List[DeviationRecord] = []
        self.df: Optional[pd.DataFrame] = None

    def compute_velocity(
        self,
        records: List[DeviationRecord],
        node_id: str,
        dept: str,
        time_window_days: Optional[int] = None,
    ) -> float:
        """
        给定时间窗口，计算偏离速率（单位时间偏离事件数）

        速率 = 偏差事件数 / 时间窗口长度

        Args:
            records: 偏差记录列表
            node_id: 节点 ID
            dept: 科室名称
            time_window_days: 时间窗口天数（默认使用配置的 analysis_window_days）

        Returns:
            逃逸速度（每天的偏差事件数）
        """
        if not records:
            return 0.0

        window_days = time_window_days if time_window_days is not None else self.config.time_window.analysis_window_days

        # 筛选指定节点和科室的记录
        filtered = [
            r for r in records
            if r.node_id == node_id and r.department == dept
        ]

        if not filtered:
            return 0.0

        # 计算时间范围
        event_times = [r.event_time for r in filtered]
        if isinstance(event_times[0], datetime):
            # 确保所有时间都是 datetime 对象
            pass

        time_delta_days = window_days * 1.0

        # 避免除零
        if time_delta_days <= 0:
            return 0.0

        # 速率 = 事件数 / 时间窗口
        velocity = len(filtered) / time_delta_days

        return velocity

    def get_dynamic_threshold(
        self,
        node_id: Optional[str] = None,
        dept: Optional[str] = None,
        km_analyzer: Optional[KaplanMeierAnalyzer] = None,
    ) -> float:
        """
        基于 Kaplan-Meier 中位时间动态计算阈值

        动态阈值 = 基础逃逸速度 × (中位存活时间 / 基准时间)
        如果无法获取中位存活时间，则使用配置中的固定阈值。

        Args:
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）
            km_analyzer: Kaplan-Meier 分析器实例

        Returns:
            动态阈值（每天的偏差事件数）
        """
        base_threshold = self.config.alert_threshold.escape_velocity
        danger_rate = self.config.alert_threshold.danger_rate

        analyzer = km_analyzer or self.km_analyzer

        if analyzer is None:
            # 无 Kaplan-Meier 分析器，使用固定阈值
            return base_threshold

        # 获取中位存活时间
        median_survival = analyzer.get_median_survival_time(
            node_id=node_id, dept=dept
        )

        if median_survival is None or median_survival <= 0:
            # 无法计算中位时间，使用固定阈值
            return base_threshold

        # 基准时间（天）
        baseline_days = 30.0

        # 动态阈值计算：
        # 中位存活时间越短，阈值越低（越危险）
        # 中位存活时间越长，阈值越高（越安全）
        # 使用 danger_rate 作为调整因子
        dynamic_threshold = base_threshold * (baseline_days / median_survival) * danger_rate

        # 动态阈值不应低于基础阈值
        return max(dynamic_threshold, base_threshold)

    def is_escaped(
        self,
        velocity: float,
        threshold: Optional[float] = None,
        node_id: Optional[str] = None,
        dept: Optional[str] = None,
        km_analyzer: Optional[KaplanMeierAnalyzer] = None,
    ) -> bool:
        """
        判断当前速率是否超过阈值（逃逸）

        同时会将计算结果存入 self.results，便于后续通过 get_velocity 查询。

        Args:
            velocity: 当前逃逸速度
            threshold: 阈值（可选，如果不提供则自动计算）
            node_id: 节点 ID（用于动态阈值计算）
            dept: 科室名称（用于动态阈值计算）
            km_analyzer: Kaplan-Meier 分析器实例

        Returns:
            是否已逃逸（True = 超过阈值）
        """
        if threshold is None:
            threshold = self.get_dynamic_threshold(
                node_id=node_id, dept=dept, km_analyzer=km_analyzer
            )

        return velocity > threshold

    def classify_alert_level(
        self,
        velocity: float,
        threshold: Optional[float] = None,
        node_id: Optional[str] = None,
        dept: Optional[str] = None,
        km_analyzer: Optional[KaplanMeierAnalyzer] = None,
    ) -> str:
        """
        根据速率与阈值的比例关系，判断告警级别

        告警级别：
        - green: 速率 <= 阈值（正常）
        - yellow: 阈值 < 速率 <= 阈值 × 1.5（黄色预警）
        - orange: 阈值 × 1.5 < 速率 <= 阈值 × 2.0（橙色预警）
        - red: 速率 > 阈值 × 2.0（红色预警）

        Args:
            velocity: 当前逃逸速度
            threshold: 阈值（可选，如果不提供则自动计算）
            node_id: 节点 ID（用于动态阈值计算）
            dept: 科室名称（用于动态阈值计算）
            km_analyzer: Kaplan-Meier 分析器实例

        Returns:
            告警级别（green/yellow/orange/red）
        """
        if threshold is None:
            threshold = self.get_dynamic_threshold(
                node_id=node_id, dept=dept, km_analyzer=km_analyzer
            )

        if velocity < threshold:
            return AlertLevel.GREEN.value

        ratio = velocity / threshold

        yellow = self.config.alert_threshold.yellow_threshold  # 1.0
        orange = self.config.alert_threshold.orange_threshold  # 1.5
        red = self.config.alert_threshold.red_threshold        # 2.0

        # 此时 velocity >= threshold，即 ratio >= 1
        if ratio < orange:  # 1.0 <= ratio < 1.5 → YELLOW
            return AlertLevel.YELLOW.value
        elif ratio <= red:  # 1.5 <= ratio <= 2.0 → ORANGE
            return AlertLevel.ORANGE.value
        else:  # ratio > 2.0 → RED
            return AlertLevel.RED.value

    def analyze(
        self,
        records: List[DeviationRecord],
        km_analyzer: Optional[KaplanMeierAnalyzer] = None,
        group_by_node: bool = True,
        group_by_dept: bool = True,
    ) -> Dict[str, EscapeVelocityResult]:
        """
        按 department 和 node_id 批量计算逃逸速度

        对每个节点+科室组合：
        1. 计算逃逸速度
        2. 获取动态阈值
        3. 判断是否逃逸
        4. 生成分级告警

        Args:
            records: 偏差记录列表
            km_analyzer: Kaplan-Meier 分析器实例（用于动态阈值计算）
            group_by_node: 是否按节点分组
            group_by_dept: 是否按科室分组

        Returns:
            分组键到逃逸速度结果的字典
        """
        if not records:
            return {}

        self.records = records
        self.km_analyzer = km_analyzer

        # 构建 DataFrame 以便分组
        data = []
        for r in records:
            data.append({
                "patient_id": r.patient_id,
                "path_id": r.path_id,
                "node_id": r.node_id,
                "department": r.department,
                "doctor_id": r.doctor_id,
                "event_time": r.event_time,
                "deviation_type": r.deviation_type,
            })
        self.df = pd.DataFrame(data)

        # 确定分组策略
        if group_by_node and group_by_dept:
            group_cols = ["node_id", "department"]
        elif group_by_node:
            group_cols = ["node_id"]
        elif group_by_dept:
            group_cols = ["department"]
        else:
            # 全局分析：直接使用全部记录计算总速率
            self.results = {}
            # 直接用记录数和窗口时间计算总速率
            time_window = self.config.time_window.analysis_window_days
            overall_velocity = len(records) / time_window
            threshold = self.get_dynamic_threshold(
                node_id=None, dept=None, km_analyzer=km_analyzer
            )
            alert_level = self.classify_alert_level(
                overall_velocity, threshold=threshold
            )
            result = EscapeVelocityResult(
                node_id="GLOBAL",
                dept="GLOBAL",
                velocity=overall_velocity,
                threshold=threshold,
                alert_level=alert_level,
                is_escaped=self.is_escaped(overall_velocity, threshold=threshold),
            )
            self.results["GLOBAL"] = result
            return self.results

        # 按分组计算逃逸速度
        self.results = {}
        time_window = self.config.time_window.analysis_window_days

        for group_values, group_df in self.df.groupby(group_cols):
            if group_by_node and group_by_dept:
                node_id, dept = group_values
                result_node_id = node_id
                result_dept = dept
            elif group_by_node:
                node_id = group_values[0]  # group_values 是单元素元组
                dept = ""  # 用于过滤（空字符串表示不限制科室）
                result_node_id = node_id
                result_dept = "ALL_DEPARTMENTS"  # 占位符，满足模型验证
            else:
                node_id = ""  # 用于过滤（空字符串表示不限制节点）
                dept = group_values[0]  # group_values 是单元素元组
                result_node_id = "ALL_NODES"  # 占位符，满足模型验证
                result_dept = dept

            # 获取该组的记录
            group_records = [
                r for r in records
                if (r.node_id == node_id if group_by_node else True)
                and (r.department == dept if group_by_dept else True)
            ]

            # 计算逃逸速度
            velocity = self.compute_velocity(
                group_records, node_id=node_id, dept=dept,
                time_window_days=time_window
            )

            # 获取动态阈值
            threshold = self.get_dynamic_threshold(
                node_id=result_node_id, dept=result_dept, km_analyzer=km_analyzer
            )

            # 判断告警级别
            alert_level = self.classify_alert_level(
                velocity, threshold=threshold,
                node_id=result_node_id, dept=result_dept, km_analyzer=km_analyzer
            )

            # 判断是否逃逸
            is_escaped = self.is_escaped(
                velocity, threshold=threshold
            )

            # 构建分组键
            group_key = f"{result_node_id}_{result_dept}"

            result = EscapeVelocityResult(
                node_id=result_node_id,
                dept=result_dept,
                velocity=velocity,
                threshold=threshold,
                alert_level=alert_level,
                is_escaped=is_escaped,
            )
            self.results[group_key] = result

        return self.results

    def get_velocity(
        self, node_id: Optional[str] = None, dept: Optional[str] = None
    ) -> Optional[EscapeVelocityResult]:
        """
        获取指定节点的逃逸速度结果

        Args:
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）

        Returns:
            EscapeVelocityResult 或 None
        """
        if not self.results:
            return None

        # 尝试精确匹配
        key = f"{node_id}_{dept}" if dept else node_id
        if key in self.results:
            return self.results[key]

        # 尝试模糊匹配（支持 node-only / dept-only 分析结果的查找）
        for result_key, result in self.results.items():
            node_match = (node_id is None) or (result.node_id == node_id) or (result.node_id == "")
            dept_match = (dept is None) or (result.dept == dept) or (result.dept == "")
            if node_match and dept_match:
                return result

        return None

    def get_all_results(self) -> Dict[str, EscapeVelocityResult]:
        """
        获取所有逃逸速度结果

        Returns:
            所有分组的结果字典
        """
        return self.results

    def get_escaped_nodes(self) -> List[EscapeVelocityResult]:
        """
        获取所有已逃逸的节点

        Returns:
            已逃逸节点的结果列表
        """
        return [r for r in self.results.values() if r.is_escaped]

    def get_alerts_by_level(self, level: str) -> List[EscapeVelocityResult]:
        """
        获取指定告警级别的所有节点

        Args:
            level: 告警级别（green/yellow/orange/red）

        Returns:
            该级别的结果列表
        """
        return [r for r in self.results.values() if r.alert_level == level]

    def get_high_risk_departments(self) -> List[Tuple[str, float]]:
        """
        获取高危科室排名（按逃逸速度降序）

        Returns:
            (科室名称, 平均逃逸速度) 列表
        """
        dept_velocities: Dict[str, List[float]] = {}

        for result in self.results.values():
            if result.dept:
                if result.dept not in dept_velocities:
                    dept_velocities[result.dept] = []
                dept_velocities[result.dept].append(result.velocity)

        rankings = []
        for dept, velocities in dept_velocities.items():
            if not dept:  # 跳过空科室（如全局分析或节点-only 分析）
                continue
            avg_velocity = sum(velocities) / len(velocities)
            rankings.append((dept, avg_velocity))

        # 按平均速度降序排列
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def to_dict(self) -> Dict[str, Any]:
        """
        导出所有结果为字典

        Returns:
            包含所有结果的字典
        """
        return {
            "results": {
                key: result.to_dict() for key, result in self.results.items()
            },
            "summary": {
                "total_nodes": len(self.results),
                "escaped_nodes": len(self.get_escaped_nodes()),
                "high_risk_departments": self.get_high_risk_departments()[:5],
                "alert_level_counts": {
                    "green": len(self.get_alerts_by_level("green")),
                    "yellow": len(self.get_alerts_by_level("yellow")),
                    "orange": len(self.get_alerts_by_level("orange")),
                    "red": len(self.get_alerts_by_level("red")),
                },
            },
        }
