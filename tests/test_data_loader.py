"""
临床路径逃逸速度预警器 - 数据加载模块测试

测试数据加载、验证、预处理功能。
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DeviationDataLoader, DataValidationResult, DataSummary
from src.models import DeviationRecord, DeviationType


class TestDeviationDataLoader:
    """DeviationDataLoader 测试类"""

    @pytest.fixture
    def sample_csv_path(self, tmp_path) -> str:
        """创建临时 CSV 文件"""
        csv_file = tmp_path / "test_data.csv"
        data = """patient_id,path_id,node_id,department,doctor_id,event_time,deviation_type
P001,PATH001,NODE001,心内科,D001,2026-01-15 10:30:00,minor
P001,PATH001,NODE002,心内科,D001,2026-01-16 14:20:00,moderate
P002,PATH001,NODE001,呼吸科,D002,2026-01-17 09:00:00,minor
P002,PATH002,NODE003,呼吸科,D002,2026-01-20 11:15:00,severe
P003,PATH002,NODE001,内分泌科,D003,2026-02-01 08:45:00,minor
P003,PATH002,NODE002,内分泌科,D003,2026-02-05 16:30:00,critical
P004,PATH001,NODE001,心内科,D001,2026-02-10 10:00:00,moderate
P005,PATH003,NODE005,急诊科,D004,2026-03-01 12:00:00,minor
P005,PATH003,NODE006,急诊科,D004,2026-03-05 14:30:00,minor
P006,PATH002,NODE003,老年医学科,D005,2026-03-10 09:30:00,moderate"""
        csv_file.write_text(data, encoding="utf-8")
        return str(csv_file)

    @pytest.fixture
    def sample_json_path(self, tmp_path) -> str:
        """创建临时 JSON 文件"""
        json_file = tmp_path / "test_data.json"
        data = {
            "records": [
                {
                    "patient_id": "P001",
                    "path_id": "PATH001",
                    "node_id": "NODE001",
                    "department": "心内科",
                    "doctor_id": "D001",
                    "event_time": "2026-01-15 10:30:00",
                    "deviation_type": "minor",
                },
                {
                    "patient_id": "P002",
                    "path_id": "PATH001",
                    "node_id": "NODE001",
                    "department": "呼吸科",
                    "doctor_id": "D002",
                    "event_time": "2026-01-17 09:00:00",
                    "deviation_type": "minor",
                },
            ]
        }
        json_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return str(json_file)

    @pytest.fixture
    def invalid_csv_path(self, tmp_path) -> str:
        """创建无效的 CSV 文件"""
        csv_file = tmp_path / "invalid_data.csv"
        data = """patient_id,path_id,node_id,department,doctor_id,event_time,deviation_type
P001,PATH001,NODE001,心内科,D001,2026-01-15 10:30:00,minor
P001,PATH001,NODE001,心内科,D001,invalid_time,minor
P002,P002,NODE001,DEP1,DOC1,2026-01-01,invalid_type"""
        csv_file.write_text(data, encoding="utf-8")
        return str(csv_file)

    def test_load_csv_basic(self, sample_csv_path: str):
        """测试基本 CSV 加载功能"""
        loader = DeviationDataLoader()
        result = loader.load_csv(sample_csv_path)

        assert result is not None
        assert loader.data is not None
        assert len(loader.data) == 10

    def test_load_csv_not_found(self):
        """测试文件不存在时的错误处理"""
        loader = DeviationDataLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_csv("nonexistent_file.csv")

    def test_load_json_basic(self, sample_json_path: str):
        """测试基本 JSON 加载功能"""
        loader = DeviationDataLoader()
        loader.load_json(sample_json_path)

        assert loader.data is not None
        assert len(loader.data) == 2

    def test_load_json_not_found(self):
        """测试 JSON 文件不存在时的错误处理"""
        loader = DeviationDataLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_json("nonexistent_file.json")

    def test_load_json_records_key(self, tmp_path: Path):
        """测试 JSON 格式（records 键）"""
        json_file = tmp_path / "test.json"
        data = {"records": [{"patient_id": "P1", "path_id": "PATH1", "node_id": "N1",
                              "department": "心内科", "doctor_id": "D1",
                              "event_time": "2026-01-01", "deviation_type": "minor"}]}
        json_file.write_text(json.dumps(data), encoding="utf-8")

        loader = DeviationDataLoader()
        loader.load_json(str(json_file))
        assert len(loader.data) == 1

    def test_load_json_data_key(self, tmp_path: Path):
        """测试 JSON 格式（data 键）"""
        json_file = tmp_path / "test.json"
        data = {"data": [{"patient_id": "P1", "path_id": "PATH1", "node_id": "N1",
                           "department": "心内科", "doctor_id": "D1",
                           "event_time": "2026-01-01", "deviation_type": "minor"}]}
        json_file.write_text(json.dumps(data), encoding="utf-8")

        loader = DeviationDataLoader()
        loader.load_json(str(json_file))
        assert len(loader.data) == 1

    def test_get_records(self, sample_csv_path: str):
        """测试获取 DeviationRecord 列表"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        records = loader.get_records()

        assert len(records) == 10
        assert all(isinstance(r, DeviationRecord) for r in records)
        assert records[0].patient_id == "P001"
        assert records[0].deviation_type == "minor"

    def test_describe(self, sample_csv_path: str):
        """测试数据概览统计"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        summary = loader.describe()

        assert isinstance(summary, DataSummary)
        assert summary.total_records == 10
        assert summary.unique_patients == 6
        assert summary.unique_departments == 5
        assert summary.unique_doctors == 5
        assert "minor" in summary.deviation_type_counts
        assert "心内科" in summary.department_counts

    def test_filter_by_department(self, sample_csv_path: str):
        """测试按科室过滤"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        filtered = loader.filter(department="心内科")

        assert len(filtered.data) == 3
        assert all(filtered.data["department"] == "心内科")

    def test_filter_by_path_id(self, sample_csv_path: str):
        """测试按路径 ID 过滤"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        filtered = loader.filter(path_id="PATH001")

        assert len(filtered.data) == 4
        assert all(filtered.data["path_id"] == "PATH001")

    def test_filter_by_time_range(self, sample_csv_path: str):
        """测试按时间范围过滤"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        filtered = loader.filter(
            start_time=datetime(2026, 2, 1),
            end_time=datetime(2026, 2, 28)
        )

        assert len(filtered.data) == 3

    def test_filter_combined(self, sample_csv_path: str):
        """测试组合过滤"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        filtered = loader.filter(
            department="心内科",
            deviation_type="moderate"
        )

        assert len(filtered.data) == 2

    def test_to_records(self, sample_csv_path: str):
        """测试导出为字典列表"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        records = loader.to_records()

        assert len(records) == 10
        assert all(isinstance(r, dict) for r in records)
        assert "patient_id" in records[0]

    def test_to_csv(self, sample_csv_path: str, tmp_path: Path):
        """测试导出为 CSV"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        output_path = tmp_path / "output.csv"
        loader.to_csv(str(output_path))

        assert output_path.exists()

        # 验证导出内容
        df = pd.read_csv(output_path)
        assert len(df) == 10

    def test_to_json(self, sample_csv_path: str, tmp_path: Path):
        """测试导出为 JSON"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        output_path = tmp_path / "output.json"
        loader.to_json(str(output_path))

        assert output_path.exists()

        # 验证导出内容
        with open(output_path, encoding="utf-8") as f:
            data = json.load(f)
        assert "records" in data
        assert len(data["records"]) == 10

    def test_validation_result_tracking(self, sample_csv_path: str):
        """测试验证结果跟踪"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        assert loader.validation_result is not None
        assert loader.validation_result.records_loaded == 10
        assert loader.validation_result.records_rejected == 0

    def test_validation_invalid_data(self, invalid_csv_path: str):
        """测试无效数据验证"""
        loader = DeviationDataLoader()
        loader.load_csv(invalid_csv_path)

        assert loader.validation_result is not None
        assert loader.validation_result.records_rejected > 0
        assert not loader.validation_result.is_valid

    def test_column_name_detection(self, sample_csv_path: str):
        """测试列名检测"""
        loader = DeviationDataLoader()

        # 读取原始 CSV
        df = pd.read_csv(sample_csv_path)

        # 验证标准化列名
        standardized = loader._standardize_columns(df)
        assert "patient_id" in standardized.columns
        assert "path_id" in standardized.columns
        assert "event_time" in standardized.columns

    def test_datetime_parsing(self):
        """测试日期时间解析"""
        loader = DeviationDataLoader()

        # 测试各种日期格式
        test_cases = [
            ("2026-01-15 10:30:00", True),
            ("2026-01-15", True),
            ("2026/01/15 10:30:00", True),
            ("2026/01/15", True),
            ("invalid", False),
            ("", False),
        ]

        for value, expected_success in test_cases:
            result = loader._parse_datetime(value)
            if expected_success:
                assert result is not None, f"Failed to parse: {value}"
            else:
                assert result is None, f"Should not parse: {value}"

    def test_chain_calls(self, sample_csv_path: str):
        """测试链式调用"""
        loader = DeviationDataLoader()
        result = (
            loader
            .load_csv(sample_csv_path)
            .filter(department="心内科")
            .filter(deviation_type="minor")
        )

        assert len(result.data) == 1

    def test_empty_dataframe_error(self, tmp_path: Path):
        """测试空 DataFrame 处理"""
        csv_file = tmp_path / "empty.csv"
        csv_file.write_text("patient_id,path_id,node_id,department,doctor_id,event_time,deviation_type\n", encoding="utf-8")

        loader = DeviationDataLoader()
        loader.load_csv(str(csv_file))

        assert loader.validation_result is not None
        assert not loader.validation_result.is_valid

    def test_deviation_type_whitelist_validation(self, tmp_path: Path):
        """测试偏差类型白名单验证"""
        csv_file = tmp_path / "test.csv"
        data = """patient_id,path_id,node_id,department,doctor_id,event_time,deviation_type
P001,PATH001,NODE001,心内科,D001,2026-01-15 10:30:00,invalid_type"""
        csv_file.write_text(data, encoding="utf-8")

        loader = DeviationDataLoader(validate_deviation_whitelist=True)
        loader.load_csv(str(csv_file))

        assert loader.validation_result is not None
        assert loader.validation_result.records_rejected == 1

    def test_allowed_deviation_types_custom(self, tmp_path: Path):
        """测试自定义偏差类型白名单"""
        csv_file = tmp_path / "test.csv"
        data = """patient_id,path_id,node_id,department,doctor_id,event_time,deviation_type
P001,PATH001,NODE001,心内科,D001,2026-01-15 10:30:00,severe"""
        csv_file.write_text(data, encoding="utf-8")

        # 只允许 minor 类型
        loader = DeviationDataLoader(
            validate_deviation_whitelist=True,
            allowed_deviation_types=["minor"]
        )
        loader.load_csv(str(csv_file))

        assert loader.validation_result is not None
        assert loader.validation_result.records_rejected == 1

    def test_monthly_counts_in_summary(self, sample_csv_path: str):
        """测试月度统计"""
        loader = DeviationDataLoader()
        loader.load_csv(sample_csv_path)

        summary = loader.describe()

        assert len(summary.monthly_counts) > 0
        # 验证月份格式
        for month_key in summary.monthly_counts.keys():
            assert "2026-0" in month_key or "2026-1" in month_key


class TestDataValidationResult:
    """DataValidationResult 测试类"""

    def test_add_error(self):
        """测试添加错误"""
        result = DataValidationResult(is_valid=True)
        result.add_error("Test error")

        assert not result.is_valid
        assert "Test error" in result.errors

    def test_add_warning(self):
        """测试添加警告"""
        result = DataValidationResult(is_valid=True)
        result.add_warning("Test warning")

        assert result.is_valid
        assert "Test warning" in result.warnings

    def test_to_dict(self):
        """测试转换为字典"""
        result = DataValidationResult(
            is_valid=False,
            errors=["Error 1", "Error 2"],
            warnings=["Warning 1"],
            records_loaded=8,
            records_rejected=2,
        )

        d = result.to_dict()

        assert not d["is_valid"]
        assert len(d["errors"]) == 2
        assert len(d["warnings"]) == 1
        assert d["records_loaded"] == 8
        assert d["records_rejected"] == 2


class TestDataSummary:
    """DataSummary 测试类"""

    def test_to_dict(self):
        """测试转换为字典"""
        summary = DataSummary(
            total_records=100,
            unique_patients=50,
            unique_paths=5,
            unique_nodes=20,
            unique_departments=10,
            unique_doctors=15,
            date_range=(datetime(2026, 1, 1), datetime(2026, 3, 31)),
            deviation_type_counts={"minor": 60, "moderate": 30, "severe": 10},
            department_counts={"心内科": 30, "呼吸科": 25},
            monthly_counts={"2026-01": 40, "2026-02": 35, "2026-03": 25},
        )

        d = summary.to_dict()

        assert d["total_records"] == 100
        assert d["unique_patients"] == 50
        assert d["date_range"][0] == "2026-01-01T00:00:00"
        assert d["date_range"][1] == "2026-03-31T00:00:00"
        assert "minor" in d["deviation_type_counts"]
