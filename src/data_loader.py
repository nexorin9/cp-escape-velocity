"""
临床路径逃逸速度预警器 - 数据加载模块

本模块负责从 CSV/JSON 文件加载临床路径偏差记录，
支持数据验证、预处理和统计分析。
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable
import json

import pandas as pd
from pandas import DataFrame

from .models import DeviationRecord, DeviationType


@dataclass
class DataValidationResult:
    """数据验证结果"""
    is_valid: bool
    """验证是否通过"""
    errors: List[str] = field(default_factory=list)
    """验证错误列表"""
    warnings: List[str] = field(default_factory=list)
    """验证警告列表"""
    records_loaded: int = 0
    """成功加载的记录数"""
    records_rejected: int = 0
    """被拒绝的记录数"""

    def add_error(self, error: str) -> None:
        """添加错误"""
        self.errors.append(error)
        self.is_valid = False

    def add_warning(self, warning: str) -> None:
        """添加警告"""
        self.warnings.append(warning)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "records_loaded": self.records_loaded,
            "records_rejected": self.records_rejected,
        }


@dataclass
class DataSummary:
    """数据概览统计"""
    total_records: int
    """总记录数"""
    unique_patients: int
    """唯一患者数"""
    unique_paths: int
    """唯一路径数"""
    unique_nodes: int
    """唯一节点数"""
    unique_departments: int
    """唯一科室数"""
    unique_doctors: int
    """唯一医生数"""
    date_range: tuple
    """日期范围 (开始, 结束)"""
    deviation_type_counts: Dict[str, int]
    """各偏差类型数量统计"""
    department_counts: Dict[str, int]
    """各科室记录数统计"""
    monthly_counts: Dict[str, int]
    """每月记录数统计"""

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_records": self.total_records,
            "unique_patients": self.unique_patients,
            "unique_paths": self.unique_paths,
            "unique_nodes": self.unique_nodes,
            "unique_departments": self.unique_departments,
            "unique_doctors": self.unique_doctors,
            "date_range": (
                self.date_range[0].isoformat() if self.date_range[0] else None,
                self.date_range[1].isoformat() if self.date_range[1] else None,
            ),
            "deviation_type_counts": self.deviation_type_counts,
            "department_counts": self.department_counts,
            "monthly_counts": self.monthly_counts,
        }


class DeviationDataLoader:
    """
    临床路径偏差数据加载器

    支持从 CSV/JSON 文件加载偏差记录，提供数据验证、预处理和统计分析功能。

    Attributes:
        data: 加载的偏差记录 DataFrame
        validation_result: 最后一次验证的结果
        config: 数据验证配置
    """

    # CSV 文件列名映射（支持多种命名方式）
    COLUMN_MAPPING = {
        "patient_id": ["patient_id", "patientid", "patient", "patientId"],
        "path_id": ["path_id", "pathid", "path", "pathId"],
        "node_id": ["node_id", "nodeid", "node", "nodeId"],
        "department": ["department", "dept", "department_name", "dept_name"],
        "doctor_id": ["doctor_id", "doctorid", "doctor", "doctorId"],
        "event_time": ["event_time", "eventtime", "time", "timestamp", "datetime", "event_datetime"],
        "deviation_type": ["deviation_type", "deviationtype", "type", "deviation"],
    }

    # 时间格式列表（按优先级排序）
    TIME_FORMATS = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
    ]

    def __init__(
        self,
        validate_required_fields: bool = True,
        validate_time_format: bool = True,
        validate_deviation_whitelist: bool = True,
        allowed_deviation_types: Optional[List[str]] = None,
        fill_missing_values: bool = True,
        missing_value_strategy: str = "empty",
    ):
        """
        初始化数据加载器

        Args:
            validate_required_fields: 是否验证必填字段
            validate_time_format: 是否验证时间格式
            validate_deviation_whitelist: 是否验证偏差类型白名单
            allowed_deviation_types: 允许的偏差类型列表
            fill_missing_values: 是否填充缺失值
            missing_value_strategy: 缺失值填充策略 ("empty", "forward", "backward")
        """
        self.data: Optional[DataFrame] = None
        self.validation_result: Optional[DataValidationResult] = None
        self.validate_required_fields = validate_required_fields
        self.validate_time_format = validate_time_format
        self.validate_deviation_whitelist = validate_deviation_whitelist
        self.allowed_deviation_types = (
            allowed_deviation_types
            if allowed_deviation_types
            else [t.value for t in DeviationType]
        )
        self.fill_missing_values = fill_missing_values
        self.missing_value_strategy = missing_value_strategy

    def _detect_column(self, df: DataFrame, target: str) -> Optional[str]:
        """
        检测 DataFrame 中与目标字段匹配的列名

        Args:
            df: 数据 DataFrame
            target: 目标字段名

        Returns:
            匹配的列名，如果未找到则返回 None
        """
        possible_names = self.COLUMN_MAPPING.get(target, [target])
        for name in possible_names:
            if name in df.columns:
                return name
        return None

    def _standardize_columns(self, df: DataFrame) -> DataFrame:
        """
        标准化列名

        Args:
            df: 原始 DataFrame

        Returns:
            列名标准化后的 DataFrame
        """
        result = df.copy()
        rename_map = {}
        for target, possible_names in self.COLUMN_MAPPING.items():
            for name in possible_names:
                if name in result.columns:
                    rename_map[name] = target
                    break
        return result.rename(columns=rename_map)

    def _parse_datetime(self, value: Any) -> Optional[datetime]:
        """
        解析日期时间

        Args:
            value: 待解析的值

        Returns:
            解析后的 datetime 对象，解析失败返回 None
        """
        if pd.isna(value):
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime()

        value_str = str(value).strip()
        for fmt in self.TIME_FORMATS:
            try:
                return datetime.strptime(value_str, fmt)
            except ValueError:
                continue
        return None

    def _validate_row(self, row: Dict[str, Any], index: int) -> tuple[bool, List[str]]:
        """
        验证单行数据

        Args:
            row: 行数据字典
            index: 行索引

        Returns:
            (是否有效, 错误列表)
        """
        errors = []

        # 必填字段验证
        if self.validate_required_fields:
            required_fields = ["patient_id", "path_id", "node_id", "department", "doctor_id", "event_time", "deviation_type"]
            for field_name in required_fields:
                value = row.get(field_name)
                if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                    errors.append(f"行 {index}: 必填字段 '{field_name}' 为空")

        # 时间格式验证
        if self.validate_time_format:
            event_time = row.get("event_time")
            if not pd.isna(event_time):
                parsed = self._parse_datetime(event_time)
                if parsed is None:
                    errors.append(f"行 {index}: 时间格式无效 '{event_time}'")

        # 偏差类型白名单验证
        if self.validate_deviation_whitelist:
            deviation_type = row.get("deviation_type")
            if not pd.isna(deviation_type) and deviation_type not in self.allowed_deviation_types:
                errors.append(
                    f"行 {index}: 偏差类型 '{deviation_type}' 不在白名单中 "
                    f"（允许: {self.allowed_deviation_types}）"
                )

        return len(errors) == 0, errors

    def load_csv(
        self,
        file_path: str,
        encoding: str = "utf-8",
        column_mapping: Optional[Dict[str, str]] = None,
    ) -> "DeviationDataLoader":
        """
        从 CSV 文件加载偏差记录

        Args:
            file_path: CSV 文件路径
            encoding: 文件编码（默认 utf-8）
            column_mapping: 自定义列映射（覆盖默认映射）

        Returns:
            self（支持链式调用）

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 数据格式错误
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV 文件不存在: {file_path}")

        # 读取 CSV
        df = pd.read_csv(file_path, encoding=encoding)

        # 标准化列名
        df = self._standardize_columns(df)

        # 应用自定义列映射
        if column_mapping:
            df = df.rename(columns=column_mapping)

        # 解析时间列
        if "event_time" in df.columns:
            df["event_time"] = df["event_time"].apply(self._parse_datetime)

        # 数据验证
        self._validate_dataframe(df)

        # 数据预处理
        if self.fill_missing_values:
            df = self._preprocess(df)

        self.data = df
        return self

    def load_json(
        self,
        file_path: str,
        encoding: str = "utf-8",
    ) -> "DeviationDataLoader":
        """
        从 JSON 文件加载偏差记录

        Args:
            file_path: JSON 文件路径
            encoding: 文件编码（默认 utf-8）

        Returns:
            self（支持链式调用）

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 数据格式错误
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSON 文件不存在: {file_path}")

        # 读取 JSON
        with open(file_path, "r", encoding=encoding) as f:
            data = json.load(f)

        # 支持多种 JSON 格式
        if isinstance(data, dict):
            if "records" in data:
                data = data["records"]
            elif "data" in data:
                data = data["data"]
            elif "deviations" in data:
                data = data["deviations"]

        if not isinstance(data, list):
            raise ValueError("JSON 数据格式错误：期望 records/data/deviations 数组")

        # 转换为 DataFrame
        df = pd.DataFrame(data)

        # 标准化列名
        df = self._standardize_columns(df)

        # 解析时间列
        if "event_time" in df.columns:
            df["event_time"] = df["event_time"].apply(self._parse_datetime)

        # 数据验证
        self._validate_dataframe(df)

        # 数据预处理
        if self.fill_missing_values:
            df = self._preprocess(df)

        self.data = df
        return self

    def _validate_dataframe(self, df: DataFrame) -> DataValidationResult:
        """
        验证 DataFrame

        Args:
            df: 待验证的 DataFrame

        Returns:
            DataValidationResult 验证结果
        """
        result = DataValidationResult(is_valid=True)
        records_rejected = 0

        # 检查是否为空
        if df.empty:
            result.add_error("数据文件为空")
            self.validation_result = result
            return result

        # 检查必需列是否存在
        required_cols = ["patient_id", "path_id", "node_id", "department", "doctor_id", "event_time", "deviation_type"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            result.add_error(f"缺少必需列: {missing_cols}")

        # 逐行验证
        for idx, row in df.iterrows():
            is_valid, errors = self._validate_row(row.to_dict(), idx)
            if not is_valid:
                records_rejected += 1
                for error in errors:
                    result.add_error(error)

        result.records_loaded = len(df) - records_rejected
        result.records_rejected = records_rejected

        # 如果有过多错误，发出警告
        if records_rejected > len(df) * 0.5:
            result.add_warning(f"超过 50% 的记录被拒绝，请检查数据格式")

        self.validation_result = result
        return result

    def _preprocess(self, df: DataFrame) -> DataFrame:
        """
        数据预处理

        Args:
            df: 待处理的 DataFrame

        Returns:
            处理后的 DataFrame
        """
        result = df.copy()

        # 字符串字段去空格
        string_fields = ["patient_id", "path_id", "node_id", "department", "doctor_id", "deviation_type"]
        for field in string_fields:
            if field in result.columns:
                result[field] = result[field].apply(
                    lambda x: str(x).strip() if pd.notna(x) else x
                )

        # 缺失值处理
        if self.missing_value_strategy == "empty":
            # 保持为空字符串
            pass
        elif self.missing_value_strategy == "forward":
            # 前向填充
            result = result.fillna(method="ffill")
        elif self.missing_value_strategy == "backward":
            # 后向填充
            result = result.fillna(method="bfill")

        return result

    def get_records(self) -> List[DeviationRecord]:
        """
        获取偏差记录列表

        Returns:
            DeviationRecord 对象列表

        Raises:
            ValueError: 数据未加载
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        records = []
        for _, row in self.data.iterrows():
            try:
                record = DeviationRecord(
                    patient_id=str(row["patient_id"]),
                    path_id=str(row["path_id"]),
                    node_id=str(row["node_id"]),
                    department=str(row["department"]),
                    doctor_id=str(row["doctor_id"]),
                    event_time=row["event_time"],
                    deviation_type=str(row["deviation_type"]),
                )
                records.append(record)
            except Exception as e:
                # 跳过无效记录
                continue

        return records

    def describe(self) -> DataSummary:
        """
        生成数据概览统计

        Returns:
            DataSummary 数据概览统计对象

        Raises:
            ValueError: 数据未加载
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        df = self.data

        # 日期范围
        if "event_time" in df.columns and not df["event_time"].isna().all():
            valid_times = df["event_time"].dropna()
            date_range = (valid_times.min(), valid_times.max()) if len(valid_times) > 0 else (None, None)
        else:
            date_range = (None, None)

        # 月度统计
        monthly_counts = {}
        if "event_time" in df.columns and not df["event_time"].isna().all():
            df_with_time = df.copy()
            df_with_time["month"] = df_with_time["event_time"].dt.to_period("M")
            monthly_counts = df_with_time["month"].value_counts().sort_index().to_dict()
            monthly_counts = {str(k): int(v) for k, v in monthly_counts.items()}

        summary = DataSummary(
            total_records=len(df),
            unique_patients=df["patient_id"].nunique() if "patient_id" in df.columns else 0,
            unique_paths=df["path_id"].nunique() if "path_id" in df.columns else 0,
            unique_nodes=df["node_id"].nunique() if "node_id" in df.columns else 0,
            unique_departments=df["department"].nunique() if "department" in df.columns else 0,
            unique_doctors=df["doctor_id"].nunique() if "doctor_id" in df.columns else 0,
            date_range=date_range,
            deviation_type_counts=df["deviation_type"].value_counts().to_dict() if "deviation_type" in df.columns else {},
            department_counts=df["department"].value_counts().to_dict() if "department" in df.columns else {},
            monthly_counts=monthly_counts,
        )

        return summary

    def filter(
        self,
        department: Optional[str] = None,
        path_id: Optional[str] = None,
        node_id: Optional[str] = None,
        doctor_id: Optional[str] = None,
        deviation_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> "DeviationDataLoader":
        """
        按条件过滤数据

        Args:
            department: 科室过滤
            path_id: 路径 ID 过滤
            node_id: 节点 ID 过滤
            doctor_id: 医生 ID 过滤
            deviation_type: 偏差类型过滤
            start_time: 开始时间过滤
            end_time: 结束时间过滤

        Returns:
            过滤后的 DeviationDataLoader（新的实例）
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        filtered = self.data.copy()

        if department and "department" in filtered.columns:
            filtered = filtered[filtered["department"] == department]

        if path_id and "path_id" in filtered.columns:
            filtered = filtered[filtered["path_id"] == path_id]

        if node_id and "node_id" in filtered.columns:
            filtered = filtered[filtered["node_id"] == node_id]

        if doctor_id and "doctor_id" in filtered.columns:
            filtered = filtered[filtered["doctor_id"] == doctor_id]

        if deviation_type and "deviation_type" in filtered.columns:
            filtered = filtered[filtered["deviation_type"] == deviation_type]

        if start_time and "event_time" in filtered.columns:
            filtered = filtered[filtered["event_time"] >= start_time]

        if end_time and "event_time" in filtered.columns:
            filtered = filtered[filtered["event_time"] <= end_time]

        # 创建新的加载器实例
        new_loader = DeviationDataLoader(
            validate_required_fields=self.validate_required_fields,
            validate_time_format=self.validate_time_format,
            validate_deviation_whitelist=self.validate_deviation_whitelist,
            allowed_deviation_types=self.allowed_deviation_types,
            fill_missing_values=False,
        )
        new_loader.data = filtered
        new_loader.validation_result = self.validation_result
        return new_loader

    def to_records(self) -> List[Dict[str, Any]]:
        """
        将数据转换为字典列表

        Returns:
            字典列表
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        return self.data.to_dict(orient="records")

    def to_csv(self, file_path: str, encoding: str = "utf-8") -> None:
        """
        将数据导出为 CSV

        Args:
            file_path: 输出文件路径
            encoding: 文件编码（默认 utf-8）
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        self.data.to_csv(file_path, index=False, encoding=encoding)

    def to_json(self, file_path: str, encoding: str = "utf-8") -> None:
        """
        将数据导出为 JSON

        Args:
            file_path: 输出文件路径
            encoding: 文件编码（默认 utf-8）
        """
        if self.data is None:
            raise ValueError("请先加载数据（调用 load_csv 或 load_json）")

        records = self.to_records()
        with open(file_path, "w", encoding=encoding) as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2, default=str)
