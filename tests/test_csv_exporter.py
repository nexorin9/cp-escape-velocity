"""
临床路径逃逸速度预警器 - CSV 导出器测试
"""

import os
import tempfile
import shutil
from datetime import datetime
from typing import Dict

import pytest

from src.models import AlertEvent, EscapeVelocityResult, KaplanMeierResult
from src.reports.csv_exporter import CSVExporter


class TestCSVExporter:
    """CSV 导出器测试类"""

    @pytest.fixture
    def temp_output_dir(self):
        """创建临时输出目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def sample_alerts(self):
        """创建示例告警事件列表"""
        return [
            AlertEvent.create(
                dept="心内科",
                node_id="node_001",
                velocity=0.15,
                level="yellow",
                message="黄色预警：节点 node_001 在科室 心内科 发生逃逸！",
            ),
            AlertEvent.create(
                dept="呼吸科",
                node_id="node_002",
                velocity=0.25,
                level="orange",
                message="橙色预警：节点 node_002 在科室 呼吸科 当前逃逸速度 0.2500/天，",
            ),
            AlertEvent.create(
                dept="急诊科",
                node_id="node_003",
                velocity=0.35,
                level="red",
                message="红色预警：节点 node_003 在科室 急诊科 发生严重逃逸！",
            ),
        ]

    @pytest.fixture
    def sample_velocity_results(self):
        """创建示例逃逸速度结果字典"""
        return {
            "node_001_心内科": EscapeVelocityResult(
                node_id="node_001",
                dept="心内科",
                velocity=0.15,
                threshold=0.1,
                alert_level="yellow",
                is_escaped=True,
            ),
            "node_002_呼吸科": EscapeVelocityResult(
                node_id="node_002",
                dept="呼吸科",
                velocity=0.25,
                threshold=0.1,
                alert_level="orange",
                is_escaped=True,
            ),
            "node_003_急诊科": EscapeVelocityResult(
                node_id="node_003",
                dept="急诊科",
                velocity=0.35,
                threshold=0.1,
                alert_level="red",
                is_escaped=True,
            ),
        }

    @pytest.fixture
    def sample_survival_results(self):
        """创建示例存活曲线结果字典"""
        return {
            "node_001_心内科": KaplanMeierResult(
                node_id="node_001",
                dept="心内科",
                survival_times=[1.0, 2.0, 3.0, 4.0, 5.0],
                survival_probabilities=[1.0, 0.9, 0.8, 0.7, 0.6],
                confidence_interval_lower=[1.0, 0.85, 0.7, 0.55, 0.4],
                confidence_interval_upper=[1.0, 0.95, 0.9, 0.85, 0.8],
                median_survival_time=3.5,
                sample_size=100,
                events_count=40,
            ),
            "node_002_呼吸科": KaplanMeierResult(
                node_id="node_002",
                dept="呼吸科",
                survival_times=[1.0, 2.0, 3.0],
                survival_probabilities=[1.0, 0.8, 0.5],
                confidence_interval_lower=[1.0, 0.7, 0.3],
                confidence_interval_upper=[1.0, 0.9, 0.7],
                median_survival_time=2.5,
                sample_size=80,
                events_count=40,
            ),
        }

    def test_init_creates_output_dir(self, temp_output_dir):
        """测试初始化时创建输出目录"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        assert os.path.exists(exporter.output_dir)

    def test_export_alerts_creates_file(self, temp_output_dir, sample_alerts):
        """测试导出告警事件创建文件"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_alerts(sample_alerts)

        assert os.path.exists(filepath)
        assert filepath.endswith("alerts.csv")

    def test_export_alerts_content(self, temp_output_dir, sample_alerts):
        """测试导出告警事件内容正确"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_alerts(sample_alerts)

        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
            assert "alert_id" in content
            assert "timestamp" in content
            assert "dept" in content
            assert "node_id" in content
            assert "velocity" in content
            assert "level" in content
            assert "message" in content
            assert "心内科" in content
            assert "呼吸科" in content
            assert "急诊科" in content

    def test_export_velocity_creates_file(self, temp_output_dir, sample_velocity_results):
        """测试导出逃逸速度创建文件"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_velocity(sample_velocity_results)

        assert os.path.exists(filepath)
        assert filepath.endswith("velocity.csv")

    def test_export_velocity_content(self, temp_output_dir, sample_velocity_results):
        """测试导出逃逸速度内容正确"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_velocity(sample_velocity_results)

        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
            assert "node_id" in content
            assert "dept" in content
            assert "velocity" in content
            assert "threshold" in content
            assert "alert_level" in content
            assert "is_escaped" in content
            assert "node_001" in content
            assert "node_002" in content
            assert "node_003" in content

    def test_export_survival_creates_file(self, temp_output_dir, sample_survival_results):
        """测试导出存活曲线创建文件"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_survival(sample_survival_results)

        assert os.path.exists(filepath)
        assert filepath.endswith("survival.csv")

    def test_export_survival_content(self, temp_output_dir, sample_survival_results):
        """测试导出存活曲线内容正确"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_survival(sample_survival_results)

        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
            assert "node_id" in content
            assert "dept" in content
            assert "time_point" in content
            assert "time_days" in content
            assert "survival_probability" in content
            assert "ci_lower" in content
            assert "ci_upper" in content
            assert "median_survival_time" in content
            assert "sample_size" in content
            assert "events_count" in content
            assert "node_001" in content
            assert "node_002" in content

    def test_export_survival_expands_time_points(self, temp_output_dir, sample_survival_results):
        """测试存活曲线数据按时间点展开"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_survival(sample_survival_results)

        with open(filepath, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()
            # node_001 有 5 个时间点，node_002 有 3 个时间点
            # 加上表头，共 9 行
            assert len(lines) == 9

    def test_export_summary_returns_all_files(self, temp_output_dir, sample_alerts, sample_velocity_results, sample_survival_results):
        """测试汇总导出返回所有文件路径"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        result = exporter.export_summary(
            sample_alerts,
            sample_velocity_results,
            sample_survival_results,
        )

        assert "alerts" in result
        assert "velocity" in result
        assert "survival" in result
        assert os.path.exists(result["alerts"])
        assert os.path.exists(result["velocity"])
        assert os.path.exists(result["survival"])

    def test_custom_filename(self, temp_output_dir, sample_alerts):
        """测试自定义文件名"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_alerts(sample_alerts, filename="custom_alerts.csv")

        assert os.path.exists(filepath)
        assert "custom_alerts.csv" in filepath

    def test_empty_alerts_list(self, temp_output_dir):
        """测试空告警列表"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_alerts([], filename="empty_alerts.csv")

        assert os.path.exists(filepath)
        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
            assert "alert_id" in content
            # 只有表头，没有数据行
            lines = [line for line in content.strip().split("\n") if line]
            assert len(lines) == 1

    def test_empty_velocity_results(self, temp_output_dir):
        """测试空逃逸速度结果"""
        exporter = CSVExporter(output_dir=temp_output_dir)
        filepath = exporter.export_velocity({}, filename="empty_velocity.csv")

        assert os.path.exists(filepath)
        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
            assert "node_id" in content
            lines = [line for line in content.strip().split("\n") if line]
            assert len(lines) == 1
