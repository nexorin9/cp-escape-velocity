"""
临床路径逃逸速度预警器 - HTML 报告生成器测试
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import MagicMock, patch

from src.reports.html_report import HTMLReportGenerator, generate_html_report
from src.config import DetectionConfig


class TestHTMLReportGenerator:
    """HTML 报告生成器测试类"""

    def setup_method(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.config = DetectionConfig.default()

    def teardown_method(self):
        """测试后清理"""
        if Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir)

    def test_init(self):
        """测试初始化"""
        generator = HTMLReportGenerator(
            config=self.config,
            title="测试报告",
            output_dir=self.temp_dir,
        )
        assert generator.title == "测试报告"
        assert generator.output_dir == self.temp_dir
        assert generator.config == self.config

    def test_get_time_range_with_records(self):
        """测试获取数据时间范围"""
        generator = HTMLReportGenerator()

        # 创建模拟记录
        mock_records = []
        for i in range(5):
            record = MagicMock()
            record.event_time = datetime(2024, 1, i + 1)
            mock_records.append(record)

        time_range = generator._get_time_range(mock_records)
        assert time_range["start_date"] == "2024-01-01"
        assert time_range["end_date"] == "2024-01-05"

    def test_get_time_range_without_records(self):
        """测试无记录时的时间范围"""
        generator = HTMLReportGenerator()
        time_range = generator._get_time_range(None)
        assert time_range["start_date"] == "未知"
        assert time_range["end_date"] == "未知"

        time_range = generator._get_time_range([])
        assert time_range["start_date"] == "未知"
        assert time_range["end_date"] == "未知"

    def test_build_summary(self):
        """测试摘要统计构建"""
        generator = HTMLReportGenerator()

        # 创建模拟的 escape_engine
        mock_engine = MagicMock()
        mock_engine.get_all_results.return_value = {"node1": MagicMock(), "node2": MagicMock()}
        mock_engine.get_escaped_nodes.return_value = [MagicMock()]

        # 创建模拟的 alert_generator
        mock_alert_gen = MagicMock()
        mock_summary = MagicMock()
        mock_summary.total_alerts = 10
        mock_summary.by_level = {"red": 2, "orange": 3, "yellow": 5}
        mock_alert_gen.get_summary.return_value = mock_summary
        mock_alert_gen.get_high_risk_departments.return_value = [("心内科", 5), ("呼吸科", 3)]

        summary = generator._build_summary(mock_engine, mock_alert_gen)

        assert summary["total_nodes"] == 2
        assert summary["escaped_count"] == 1
        assert summary["total_alerts"] == 10
        assert summary["by_level"]["red"] == 2
        assert len(summary["high_risk_departments"]) == 2

    def test_empty_section(self):
        """测试空 section HTML 生成"""
        generator = HTMLReportGenerator()
        html = generator._empty_section("测试标题", "测试消息")
        assert "测试标题" in html
        assert "测试消息" in html
        assert "empty" in html

    def test_generate_with_mock_data(self):
        """测试完整 HTML 生成（使用模拟数据）"""
        generator = HTMLReportGenerator(
            config=self.config,
            title="测试告警报告",
            output_dir=self.temp_dir,
        )

        # 创建模拟的 km_analyzer
        mock_km = MagicMock()
        mock_km.get_all_km_data_for_visualization.return_value = []

        # 创建模拟的 escape_engine
        mock_engine = MagicMock()
        mock_engine.get_all_results.return_value = {}
        mock_engine.get_escaped_nodes.return_value = []

        # 创建模拟的 alert_generator
        mock_alert_gen = MagicMock()
        mock_summary = MagicMock()
        mock_summary.total_alerts = 0
        mock_summary.by_level = {}
        mock_alert_gen.get_summary.return_value = mock_summary
        mock_alert_gen.get_high_risk_departments.return_value = []
        mock_alert_gen.get_all_alerts.return_value = []

        output_path = generator.generate(
            km_analyzer=mock_km,
            escape_engine=mock_engine,
            alert_generator=mock_alert_gen,
            cox_analyzer=None,
            records=None,
        )

        assert Path(output_path).exists()
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "测试告警报告" in content
            assert "存活曲线分析" in content
            assert "逃逸速度告警" in content
            assert "风险因素分析" in content

    def test_generate_with_real_data(self):
        """测试使用部分真实数据的 HTML 生成"""
        generator = HTMLReportGenerator(
            config=self.config,
            output_dir=self.temp_dir,
        )

        # 创建模拟记录
        mock_records = []
        for i in range(3):
            record = MagicMock()
            record.event_time = datetime(2024, 1, i + 1)
            mock_records.append(record)

        # 创建空的分析器
        mock_km = MagicMock()
        mock_km.get_all_km_data_for_visualization.return_value = []

        mock_engine = MagicMock()
        mock_engine.get_all_results.return_value = {"node1": MagicMock()}
        mock_engine.get_escaped_nodes.return_value = []

        mock_alert_gen = MagicMock()
        mock_summary = MagicMock()
        mock_summary.total_alerts = 1
        mock_summary.by_level = {"yellow": 1}
        mock_alert_gen.get_summary.return_value = mock_summary
        mock_alert_gen.get_high_risk_departments.return_value = [("心内科", 1)]
        mock_alert_gen.get_all_alerts.return_value = []

        output_path = generator.generate(
            km_analyzer=mock_km,
            escape_engine=mock_engine,
            alert_generator=mock_alert_gen,
            records=mock_records,
        )

        assert Path(output_path).exists()
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
            # 验证时间范围被正确提取
            assert "2024-01-01" in content
            assert "2024-01-03" in content

    def test_generate_output_path(self):
        """测试输出路径设置"""
        generator = HTMLReportGenerator(output_dir=self.temp_dir)

        mock_km = MagicMock()
        mock_km.get_all_km_data_for_visualization.return_value = []

        mock_engine = MagicMock()
        mock_engine.get_all_results.return_value = {}
        mock_engine.get_escaped_nodes.return_value = []

        mock_alert_gen = MagicMock()
        mock_summary = MagicMock()
        mock_summary.total_alerts = 0
        mock_summary.by_level = {}
        mock_alert_gen.get_summary.return_value = mock_summary
        mock_alert_gen.get_high_risk_departments.return_value = []
        mock_alert_gen.get_all_alerts.return_value = []

        output_path = generator.generate(
            km_analyzer=mock_km,
            escape_engine=mock_engine,
            alert_generator=mock_alert_gen,
        )

        # 检查输出目录和默认文件名
        assert self.temp_dir in output_path
        assert "escape_velocity_report.html" in output_path

    def test_generate_custom_filename(self):
        """测试自定义输出文件名"""
        generator = HTMLReportGenerator(output_dir=self.temp_dir)

        mock_km = MagicMock()
        mock_km.get_all_km_data_for_visualization.return_value = []

        mock_engine = MagicMock()
        mock_engine.get_all_results.return_value = {}
        mock_engine.get_escaped_nodes.return_value = []

        mock_alert_gen = MagicMock()
        mock_summary = MagicMock()
        mock_summary.total_alerts = 0
        mock_summary.by_level = {}
        mock_alert_gen.get_summary.return_value = mock_summary
        mock_alert_gen.get_high_risk_departments.return_value = []
        mock_alert_gen.get_all_alerts.return_value = []

        output_path = generator.generate(
            km_analyzer=mock_km,
            escape_engine=mock_engine,
            alert_generator=mock_alert_gen,
            output_filename="custom_report.html",
        )

        assert "custom_report.html" in output_path
        assert Path(output_path).exists()


class TestGenerateHTMLReportFunction:
    """便捷函数测试"""

    def test_generate_html_report_function(self):
        """测试便捷函数"""
        temp_dir = tempfile.mkdtemp()
        try:
            mock_km = MagicMock()
            mock_km.get_all_km_data_for_visualization.return_value = []

            mock_engine = MagicMock()
            mock_engine.get_all_results.return_value = {}
            mock_engine.get_escaped_nodes.return_value = []

            mock_alert_gen = MagicMock()
            mock_summary = MagicMock()
            mock_summary.total_alerts = 0
            mock_summary.by_level = {}
            mock_alert_gen.get_summary.return_value = mock_summary
            mock_alert_gen.get_high_risk_departments.return_value = []
            mock_alert_gen.get_all_alerts.return_value = []

            output_path = generate_html_report(
                km_analyzer=mock_km,
                escape_engine=mock_engine,
                alert_generator=mock_alert_gen,
                config=DetectionConfig.default(),
                output_dir=temp_dir,
            )

            assert Path(output_path).exists()
            assert output_path.endswith(".html")
        finally:
            if Path(temp_dir).exists():
                shutil.rmtree(temp_dir)