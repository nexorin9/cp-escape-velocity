"""
临床路径逃逸速度预警器 - 核心数据模型

本模块定义系统中使用的所有核心数据结构。
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum
import uuid


class DeviationType(Enum):
    """偏差类型枚举"""
    MINOR = "minor"           # 轻度偏离
    MODERATE = "moderate"     # 中度偏离
    SEVERE = "severe"         # 严重偏离
    CRITICAL = "critical"     # 危急偏离


class AlertLevel(Enum):
    """告警级别枚举"""
    GREEN = "green"           # 正常
    YELLOW = "yellow"          # 黄色预警
    ORANGE = "orange"          # 橙色预警
    RED = "red"                # 红色预警


@dataclass
class DeviationRecord:
    """
    临床路径偏差记录

    Attributes:
        patient_id: 患者唯一标识
        path_id: 临床路径唯一标识
        node_id: 路径节点唯一标识
        department: 科室名称
        doctor_id: 医生唯一标识
        event_time: 偏差事件发生时间
        deviation_type: 偏差类型（minor/moderate/severe/critical）
    """
    patient_id: str
    path_id: str
    node_id: str
    department: str
    doctor_id: str
    event_time: datetime
    deviation_type: str

    def __post_init__(self):
        """字段验证"""
        if not self.patient_id:
            raise ValueError("patient_id 不能为空")
        if not self.path_id:
            raise ValueError("path_id 不能为空")
        if not self.node_id:
            raise ValueError("node_id 不能为空")
        if not self.department:
            raise ValueError("department 不能为空")
        if not self.doctor_id:
            raise ValueError("doctor_id 不能为空")
        if not self.event_time:
            raise ValueError("event_time 不能为空")

        # 验证偏差类型有效性
        valid_types = [t.value for t in DeviationType]
        if self.deviation_type not in valid_types:
            raise ValueError(f"deviation_type 必须为 {valid_types} 之一")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "patient_id": self.patient_id,
            "path_id": self.path_id,
            "node_id": self.node_id,
            "department": self.department,
            "doctor_id": self.doctor_id,
            "event_time": self.event_time.isoformat() if isinstance(self.event_time, datetime) else self.event_time,
            "deviation_type": self.deviation_type
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeviationRecord":
        """从字典创建实例"""
        event_time = data["event_time"]
        if isinstance(event_time, str):
            event_time = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
        return cls(
            patient_id=data["patient_id"],
            path_id=data["path_id"],
            node_id=data["node_id"],
            department=data["department"],
            doctor_id=data["doctor_id"],
            event_time=event_time,
            deviation_type=data["deviation_type"]
        )


@dataclass
class EscapeVelocityResult:
    """
    逃逸速度计算结果

    Attributes:
        node_id: 路径节点唯一标识
        dept: 科室名称
        velocity: 当前逃逸速度（单位时间偏离事件数）
        threshold: 动态阈值
        alert_level: 告警级别
        is_escaped: 是否已逃逸（超过阈值）
    """
    node_id: str
    dept: str
    velocity: float
    threshold: float
    alert_level: str
    is_escaped: bool

    def __post_init__(self):
        """字段验证"""
        if not self.node_id:
            raise ValueError("node_id 不能为空")
        if not self.dept:
            raise ValueError("dept 不能为空")
        if self.velocity < 0:
            raise ValueError("velocity 不能为负数")
        if self.threshold < 0:
            raise ValueError("threshold 不能为负数")

        # 验证告警级别有效性
        valid_levels = [l.value for l in AlertLevel]
        if self.alert_level not in valid_levels:
            raise ValueError(f"alert_level 必须为 {valid_levels} 之一")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "node_id": self.node_id,
            "dept": self.dept,
            "velocity": round(self.velocity, 4),
            "threshold": round(self.threshold, 4),
            "alert_level": self.alert_level,
            "is_escaped": self.is_escaped
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EscapeVelocityResult":
        """从字典创建实例"""
        return cls(
            node_id=data["node_id"],
            dept=data["dept"],
            velocity=float(data["velocity"]),
            threshold=float(data["threshold"]),
            alert_level=data["alert_level"],
            is_escaped=bool(data["is_escaped"])
        )


@dataclass
class AlertEvent:
    """
    告警事件

    Attributes:
        alert_id: 告警唯一标识
        timestamp: 告警生成时间
        dept: 科室名称
        node_id: 路径节点唯一标识
        velocity: 触发告警的逃逸速度
        level: 告警级别（yellow/orange/red）
        message: 告警描述信息
    """
    alert_id: str
    timestamp: datetime
    dept: str
    node_id: str
    velocity: float
    level: str
    message: str

    def __post_init__(self):
        """字段验证"""
        if not self.alert_id:
            raise ValueError("alert_id 不能为空")
        if not self.timestamp:
            raise ValueError("timestamp 不能为空")
        if not self.dept:
            raise ValueError("dept 不能为空")
        if not self.node_id:
            raise ValueError("node_id 不能为空")
        if self.velocity < 0:
            raise ValueError("velocity 不能为负数")

        # 验证告警级别有效性（排除绿色正常）
        valid_levels = [AlertLevel.YELLOW.value, AlertLevel.ORANGE.value, AlertLevel.RED.value]
        if self.level not in valid_levels:
            raise ValueError(f"level 必须为 {valid_levels} 之一")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp.isoformat() if isinstance(self.timestamp, datetime) else self.timestamp,
            "dept": self.dept,
            "node_id": self.node_id,
            "velocity": round(self.velocity, 4),
            "level": self.level,
            "message": self.message
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AlertEvent":
        """从字典创建实例"""
        timestamp = data["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return cls(
            alert_id=data["alert_id"],
            timestamp=timestamp,
            dept=data["dept"],
            node_id=data["node_id"],
            velocity=float(data["velocity"]),
            level=data["level"],
            message=data["message"]
        )

    @classmethod
    def create(cls, dept: str, node_id: str, velocity: float, level: str, message: str) -> "AlertEvent":
        """工厂方法：创建新告警事件（自动生成 ID 和时间戳）"""
        return cls(
            alert_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(),
            dept=dept,
            node_id=node_id,
            velocity=velocity,
            level=level,
            message=message
        )


@dataclass
class KaplanMeierResult:
    """
    Kaplan-Meier 存活曲线分析结果

    Attributes:
        node_id: 路径节点唯一标识
        dept: 科室名称（如为全局分析则为空）
        survival_times: 存活时间列表
        survival_probabilities: 对应时间点的存活概率
        confidence_interval_lower: 95% 置信区间下界
        confidence_interval_upper: 95% 置信区间上界
        median_survival_time: 中位存活时间（50% 节点偏离的时间点）
        sample_size: 样本数量
        events_count: 事件（偏离）发生数量
    """
    node_id: str
    dept: str
    survival_times: List[float]
    survival_probabilities: List[float]
    confidence_interval_lower: List[float] = field(default_factory=list)
    confidence_interval_upper: List[float] = field(default_factory=list)
    median_survival_time: Optional[float] = None
    sample_size: int = 0
    events_count: int = 0

    def __post_init__(self):
        """字段验证"""
        if not self.node_id:
            raise ValueError("node_id 不能为空")

        if len(self.survival_times) != len(self.survival_probabilities):
            raise ValueError("survival_times 和 survival_probabilities 长度必须一致")

        if self.median_survival_time is not None and self.median_survival_time < 0:
            raise ValueError("median_survival_time 不能为负数")

        if self.sample_size < 0:
            raise ValueError("sample_size 不能为负数")

        if self.events_count < 0:
            raise ValueError("events_count 不能为负数")

        if self.events_count > self.sample_size:
            raise ValueError("events_count 不能大于 sample_size")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "node_id": self.node_id,
            "dept": self.dept,
            "survival_times": [round(t, 4) for t in self.survival_times],
            "survival_probabilities": [round(p, 4) for p in self.survival_probabilities],
            "confidence_interval_lower": [round(p, 4) for p in self.confidence_interval_lower],
            "confidence_interval_upper": [round(p, 4) for p in self.confidence_interval_upper],
            "median_survival_time": round(self.median_survival_time, 4) if self.median_survival_time else None,
            "sample_size": self.sample_size,
            "events_count": self.events_count
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KaplanMeierResult":
        """从字典创建实例"""
        return cls(
            node_id=data["node_id"],
            dept=data.get("dept", ""),
            survival_times=[float(t) for t in data["survival_times"]],
            survival_probabilities=[float(p) for p in data["survival_probabilities"]],
            confidence_interval_lower=[float(p) for p in data.get("confidence_interval_lower", [])],
            confidence_interval_upper=[float(p) for p in data.get("confidence_interval_upper", [])],
            median_survival_time=float(data["median_survival_time"]) if data.get("median_survival_time") else None,
            sample_size=int(data["sample_size"]),
            events_count=int(data["events_count"])
        )


@dataclass
class CoxRegressionResult:
    """
    Cox 比例风险回归分析结果

    Attributes:
        hazard_ratios: 各协变量的风险比（HR）
        confidence_intervals: 95% 置信区间
        p_values: 各协变量的 p 值
        significant_factors: p < 0.05 的显著风险因素列表
        concordance_index: 一致性指数（模型拟合优度）
    """
    hazard_ratios: Dict[str, float]
    confidence_intervals: Dict[str, tuple]
    p_values: Dict[str, float]
    significant_factors: List[str]
    concordance_index: float

    def __post_init__(self):
        """字段验证"""
        if not self.hazard_ratios:
            raise ValueError("hazard_ratios 不能为空")

        for factor, hr in self.hazard_ratios.items():
            if hr <= 0:
                raise ValueError(f"风险比 {factor} 必须为正数")

        if not -1 <= self.concordance_index <= 1:
            raise ValueError("concordance_index 必须在 [-1, 1] 范围内")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        ci_serializable = {
            k: (round(v[0], 4), round(v[1], 4))
            for k, v in self.confidence_intervals.items()
        }
        return {
            "hazard_ratios": {k: round(v, 4) for k, v in self.hazard_ratios.items()},
            "confidence_intervals": ci_serializable,
            "p_values": {k: round(v, 6) for k, v in self.p_values.items()},
            "significant_factors": self.significant_factors,
            "concordance_index": round(self.concordance_index, 4)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoxRegressionResult":
        """从字典创建实例"""
        ci = {
            k: (float(v[0]), float(v[1]))
            for k, v in data["confidence_intervals"].items()
        }
        return cls(
            hazard_ratios={k: float(v) for k, v in data["hazard_ratios"].items()},
            confidence_intervals=ci,
            p_values={k: float(v) for k, v in data["p_values"].items()},
            significant_factors=list(data["significant_factors"]),
            concordance_index=float(data["concordance_index"])
        )
