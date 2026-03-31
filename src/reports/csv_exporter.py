"""
临床路径逃逸速度预警器 - CSV 导出模块

本模块实现 CSV 导出功能，支持导出告警事件、逃逸速度和存活曲线数据。
"""

from typing import List, Dict, Any, Optional
import csv
import os
from pathlib import Path

from ..models import AlertEvent, EscapeVelocityResult, KaplanMeierResult


class CSVExporter:
    """
    CSV 导出器

    将分析结果导出为 CSV 格式，便于后续数据分析和系统集成。

    Attributes:
        output_dir: 输出目录路径
    """

    def __init__(self, output_dir: str = "output"):
        """
        初始化 CSV 导出器

        Args:
            output_dir: 输出目录路径，默认为 "output"
        """
        self.output_dir = output_dir
        self._ensure_output_dir()

    def _ensure_output_dir(self) -> None:
        """确保输出目录存在"""
        os.makedirs(self.output_dir, exist_ok=True)

    def export_alerts(
        self,
        alerts: List[AlertEvent],
        filename: str = "alerts.csv",
    ) -> str:
        """
        导出告警事件到 CSV 文件

        Args:
            alerts: 告警事件列表
            filename: 输出文件名，默认为 "alerts.csv"

        Returns:
            导出文件的完整路径
        """
        filepath = os.path.join(self.output_dir, filename)

        fieldnames = [
            "alert_id",
            "timestamp",
            "dept",
            "node_id",
            "velocity",
            "level",
            "message",
        ]

        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for alert in alerts:
                writer.writerow({
                    "alert_id": alert.alert_id,
                    "timestamp": alert.timestamp.isoformat() if hasattr(alert.timestamp, "isoformat") else alert.timestamp,
                    "dept": alert.dept,
                    "node_id": alert.node_id,
                    "velocity": round(alert.velocity, 4),
                    "level": alert.level,
                    "message": alert.message,
                })

        return filepath

    def export_velocity(
        self,
        velocity_results: Dict[str, EscapeVelocityResult],
        filename: str = "velocity.csv",
    ) -> str:
        """
        导出各节点逃逸速度到 CSV 文件

        Args:
            velocity_results: 逃逸速度计算结果字典（key -> EscapeVelocityResult）
            filename: 输出文件名，默认为 "velocity.csv"

        Returns:
            导出文件的完整路径
        """
        filepath = os.path.join(self.output_dir, filename)

        fieldnames = [
            "node_id",
            "dept",
            "velocity",
            "threshold",
            "alert_level",
            "is_escaped",
        ]

        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for key, result in velocity_results.items():
                writer.writerow({
                    "node_id": result.node_id,
                    "dept": result.dept,
                    "velocity": round(result.velocity, 4),
                    "threshold": round(result.threshold, 4),
                    "alert_level": result.alert_level,
                    "is_escaped": result.is_escaped,
                })

        return filepath

    def export_survival(
        self,
        survival_results: Dict[str, KaplanMeierResult],
        filename: str = "survival.csv",
    ) -> str:
        """
        导出 Kaplan-Meier 存活曲线数据到 CSV 文件

        Args:
            survival_results: 存活曲线分析结果字典（key -> KaplanMeierResult）
            filename: 输出文件名，默认为 "survival.csv"

        Returns:
            导出文件的完整路径
        """
        filepath = os.path.join(self.output_dir, filename)

        # 展平存活曲线数据，每行代表一个时间点的存活概率
        rows = []
        for key, result in survival_results.items():
            node_id = result.node_id
            dept = result.dept
            median_survival = result.median_survival_time
            sample_size = result.sample_size
            events_count = result.events_count

            # 获取存活时间和概率配对
            survival_pairs = list(zip(
                result.survival_times,
                result.survival_probabilities,
                result.confidence_interval_lower,
                result.confidence_interval_upper,
            ))

            for i, (time, prob, ci_lower, ci_upper) in enumerate(survival_pairs):
                rows.append({
                    "node_id": node_id,
                    "dept": dept,
                    "time_point": i + 1,
                    "time_days": round(time, 4),
                    "survival_probability": round(prob, 4),
                    "ci_lower": round(ci_lower, 4),
                    "ci_upper": round(ci_upper, 4),
                    "median_survival_time": round(median_survival, 4) if median_survival else "",
                    "sample_size": sample_size,
                    "events_count": events_count,
                })

        fieldnames = [
            "node_id",
            "dept",
            "time_point",
            "time_days",
            "survival_probability",
            "ci_lower",
            "ci_upper",
            "median_survival_time",
            "sample_size",
            "events_count",
        ]

        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        return filepath

    def export_summary(
        self,
        alerts: List[AlertEvent],
        velocity_results: Dict[str, EscapeVelocityResult],
        survival_results: Dict[str, KaplanMeierResult],
        prefix: str = "summary",
    ) -> Dict[str, str]:
        """
        导出所有汇总数据到 CSV 文件

        Args:
            alerts: 告警事件列表
            velocity_results: 逃逸速度计算结果字典
            survival_results: 存活曲线分析结果字典
            prefix: 文件名前缀，默认为 "summary"

        Returns:
            包含各文件路径的字典
        """
        return {
            "alerts": self.export_alerts(alerts, f"{prefix}_alerts.csv"),
            "velocity": self.export_velocity(velocity_results, f"{prefix}_velocity.csv"),
            "survival": self.export_survival(survival_results, f"{prefix}_survival.csv"),
        }
