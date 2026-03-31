"""
临床路径逃逸速度预警器 - 配置管理模块

本模块管理系统运行时配置，包括告警阈值、随访窗口期等参数。
支持从 YAML 文件加载配置和 CLI 参数覆盖。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List
import yaml


@dataclass
class AlertThreshold:
    """告警阈值配置"""
    # 逃逸速度阈值（单位时间偏离事件数）
    escape_velocity: float = 0.5
    # 危险速率（用于计算动态阈值）
    danger_rate: float = 1.0
    # 黄色预警阈值（逃逸速度倍数）
    yellow_threshold: float = 1.0
    # 橙色预警阈值（逃逸速度倍数）
    orange_threshold: float = 1.5
    # 红色预警阈值（逃逸速度倍数）
    red_threshold: float = 2.0


@dataclass
class TimeWindow:
    """时间窗口配置"""
    # 分析时间窗口（天）
    analysis_window_days: int = 30
    # 随访窗口期（天）
    followup_window_days: int = 90
    # 时间分桶大小（小时）
    time_bucket_hours: int = 24


@dataclass
class SurvivalAnalysis:
    """生存分析配置"""
    # 置信区间水平
    confidence_level: float = 0.95
    # 最小样本量
    min_sample_size: int = 10
    # 是否使用分层分析
    use_stratification: bool = True


@dataclass
class Output:
    """输出配置"""
    # 输出目录
    output_dir: str = "output"
    # 是否生成 HTML 报告
    generate_html: bool = True
    # 是否生成 CSV 导出
    generate_csv: bool = True
    # HTML 报告文件名
    html_report_name: str = "escape_velocity_report.html"
    # 告警 CSV 文件名
    alerts_csv_name: str = "alerts.csv"
    # 逃逸速度 CSV 文件名
    velocity_csv_name: str = "velocity.csv"
    # 存活曲线 CSV 文件名
    survival_csv_name: str = "survival.csv"


@dataclass
class DataValidation:
    """数据验证配置"""
    # 是否验证必填字段
    validate_required_fields: bool = True
    # 是否验证时间格式
    validate_time_format: bool = True
    # 是否验证偏差类型白名单
    validate_deviation_whitelist: bool = True
    # 允许的偏差类型列表
    allowed_deviation_types: List[str] = field(default_factory=lambda: ["minor", "moderate", "severe", "critical"])


@dataclass
class DetectionConfig:
    """
    逃逸速度检测配置

    Attributes:
        alert_threshold: 告警阈值配置
        time_window: 时间窗口配置
        survival_analysis: 生存分析配置
        output: 输出配置
        data_validation: 数据验证配置
    """
    alert_threshold: AlertThreshold = field(default_factory=AlertThreshold)
    time_window: TimeWindow = field(default_factory=TimeWindow)
    survival_analysis: SurvivalAnalysis = field(default_factory=SurvivalAnalysis)
    output: Output = field(default_factory=Output)
    data_validation: DataValidation = field(default_factory=DataValidation)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DetectionConfig":
        """
        从 YAML 文件加载配置

        Args:
            yaml_path: YAML 文件路径

        Returns:
            DetectionConfig 实例
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            data = {}

        # 解析各部分配置
        alert_threshold_data = data.get("alert_threshold", {})
        alert_threshold = AlertThreshold(
            escape_velocity=alert_threshold_data.get("escape_velocity", AlertThreshold().escape_velocity),
            danger_rate=alert_threshold_data.get("danger_rate", AlertThreshold().danger_rate),
            yellow_threshold=alert_threshold_data.get("yellow_threshold", AlertThreshold().yellow_threshold),
            orange_threshold=alert_threshold_data.get("orange_threshold", AlertThreshold().orange_threshold),
            red_threshold=alert_threshold_data.get("red_threshold", AlertThreshold().red_threshold),
        )

        time_window_data = data.get("time_window", {})
        time_window = TimeWindow(
            analysis_window_days=time_window_data.get("analysis_window_days", TimeWindow().analysis_window_days),
            followup_window_days=time_window_data.get("followup_window_days", TimeWindow().followup_window_days),
            time_bucket_hours=time_window_data.get("time_bucket_hours", TimeWindow().time_bucket_hours),
        )

        survival_data = data.get("survival_analysis", {})
        survival_analysis = SurvivalAnalysis(
            confidence_level=survival_data.get("confidence_level", SurvivalAnalysis().confidence_level),
            min_sample_size=survival_data.get("min_sample_size", SurvivalAnalysis().min_sample_size),
            use_stratification=survival_data.get("use_stratification", SurvivalAnalysis().use_stratification),
        )

        output_data = data.get("output", {})
        output = Output(
            output_dir=output_data.get("output_dir", Output().output_dir),
            generate_html=output_data.get("generate_html", Output().generate_html),
            generate_csv=output_data.get("generate_csv", Output().generate_csv),
            html_report_name=output_data.get("html_report_name", Output().html_report_name),
            alerts_csv_name=output_data.get("alerts_csv_name", Output().alerts_csv_name),
            velocity_csv_name=output_data.get("velocity_csv_name", Output().velocity_csv_name),
            survival_csv_name=output_data.get("survival_csv_name", Output().survival_csv_name),
        )

        validation_data = data.get("data_validation", {})
        allowed_types = validation_data.get("allowed_deviation_types", DataValidation().allowed_deviation_types)
        data_validation = DataValidation(
            validate_required_fields=validation_data.get("validate_required_fields", DataValidation().validate_required_fields),
            validate_time_format=validation_data.get("validate_time_format", DataValidation().validate_time_format),
            validate_deviation_whitelist=validation_data.get("validate_deviation_whitelist", DataValidation().validate_deviation_whitelist),
            allowed_deviation_types=allowed_types,
        )

        return cls(
            alert_threshold=alert_threshold,
            time_window=time_window,
            survival_analysis=survival_analysis,
            output=output,
            data_validation=data_validation,
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "alert_threshold": {
                "escape_velocity": self.alert_threshold.escape_velocity,
                "danger_rate": self.alert_threshold.danger_rate,
                "yellow_threshold": self.alert_threshold.yellow_threshold,
                "orange_threshold": self.alert_threshold.orange_threshold,
                "red_threshold": self.alert_threshold.red_threshold,
            },
            "time_window": {
                "analysis_window_days": self.time_window.analysis_window_days,
                "followup_window_days": self.time_window.followup_window_days,
                "time_bucket_hours": self.time_window.time_bucket_hours,
            },
            "survival_analysis": {
                "confidence_level": self.survival_analysis.confidence_level,
                "min_sample_size": self.survival_analysis.min_sample_size,
                "use_stratification": self.survival_analysis.use_stratification,
            },
            "output": {
                "output_dir": self.output.output_dir,
                "generate_html": self.output.generate_html,
                "generate_csv": self.output.generate_csv,
                "html_report_name": self.output.html_report_name,
                "alerts_csv_name": self.output.alerts_csv_name,
                "velocity_csv_name": self.output.velocity_csv_name,
                "survival_csv_name": self.output.survival_csv_name,
            },
            "data_validation": {
                "validate_required_fields": self.data_validation.validate_required_fields,
                "validate_time_format": self.data_validation.validate_time_format,
                "validate_deviation_whitelist": self.data_validation.validate_deviation_whitelist,
                "allowed_deviation_types": self.data_validation.allowed_deviation_types,
            },
        }

    def to_yaml(self, yaml_path: str) -> None:
        """
        导出配置到 YAML 文件

        Args:
            yaml_path: YAML 文件路径
        """
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def with_overrides(
        self,
        escape_velocity: Optional[float] = None,
        danger_rate: Optional[float] = None,
        yellow_threshold: Optional[float] = None,
        orange_threshold: Optional[float] = None,
        red_threshold: Optional[float] = None,
        analysis_window_days: Optional[int] = None,
        followup_window_days: Optional[int] = None,
        time_bucket_hours: Optional[int] = None,
        output_dir: Optional[str] = None,
    ) -> "DetectionConfig":
        """
        创建带 CLI 参数覆盖的新配置

        Args:
            escape_velocity: 逃逸速度阈值覆盖
            danger_rate: 危险速率覆盖
            yellow_threshold: 黄色预警阈值覆盖
            orange_threshold: 橙色预警阈值覆盖
            red_threshold: 红色预警阈值覆盖
            analysis_window_days: 分析时间窗口覆盖
            followup_window_days: 随访窗口期覆盖
            time_bucket_hours: 时间分桶大小覆盖
            output_dir: 输出目录覆盖

        Returns:
            新的 DetectionConfig 实例
        """
        alert_threshold = AlertThreshold(
            escape_velocity=escape_velocity if escape_velocity is not None else self.alert_threshold.escape_velocity,
            danger_rate=danger_rate if danger_rate is not None else self.alert_threshold.danger_rate,
            yellow_threshold=yellow_threshold if yellow_threshold is not None else self.alert_threshold.yellow_threshold,
            orange_threshold=orange_threshold if orange_threshold is not None else self.alert_threshold.orange_threshold,
            red_threshold=red_threshold if red_threshold is not None else self.alert_threshold.red_threshold,
        )

        time_window = TimeWindow(
            analysis_window_days=analysis_window_days if analysis_window_days is not None else self.time_window.analysis_window_days,
            followup_window_days=followup_window_days if followup_window_days is not None else self.time_window.followup_window_days,
            time_bucket_hours=time_bucket_hours if time_bucket_hours is not None else self.time_window.time_bucket_hours,
        )

        return DetectionConfig(
            alert_threshold=alert_threshold,
            time_window=time_window,
            survival_analysis=self.survival_analysis,
            output=Output(
                output_dir=output_dir if output_dir is not None else self.output.output_dir,
                generate_html=self.output.generate_html,
                generate_csv=self.output.generate_csv,
                html_report_name=self.output.html_report_name,
                alerts_csv_name=self.output.alerts_csv_name,
                velocity_csv_name=self.output.velocity_csv_name,
                survival_csv_name=self.output.survival_csv_name,
            ),
            data_validation=self.data_validation,
        )

    @classmethod
    def default(cls) -> "DetectionConfig":
        """
        获取默认配置

        Returns:
            默认 DetectionConfig 实例
        """
        return cls()
