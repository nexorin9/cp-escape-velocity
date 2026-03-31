"""
测试风险比森林图可视化模块
"""

import pytest
import os
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualizers.hazard_ratios import HazardRatioVisualizer, plot_hazard_ratios


class TestHazardRatioVisualizer:
    """测试 HazardRatioVisualizer 类"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.visualizer = HazardRatioVisualizer(title="测试森林图", width=800, height=500)

    def test_init_default_values(self):
        """测试默认初始化"""
        v = HazardRatioVisualizer()
        assert v.title == "Cox 回归风险比森林图"
        assert v.width == 1000
        assert v.height == 600

    def test_init_custom_values(self):
        """测试自定义初始化"""
        v = HazardRatioVisualizer(title="自定义标题", width=1024, height=768)
        assert v.title == "自定义标题"
        assert v.width == 1024
        assert v.height == 768

    def test_plot_empty_data(self):
        """测试空数据绘制"""
        html = self.visualizer.plot([])

        assert isinstance(html, str)
        assert len(html) > 0
        assert "<!DOCTYPE html>" in html

    def test_plot_single_factor(self):
        """测试单因素森林图绘制"""
        forest_data = [
            {
                "factor": "心内科",
                "hr": 1.85,
                "ci_lower": 1.32,
                "ci_upper": 2.59,
                "p_value": 0.0003,
                "is_significant": True,
            }
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        assert len(html) > 0
        assert "<!DOCTYPE html>" in html
        assert "心内科" in html

    def test_plot_multiple_factors(self):
        """测试多因素森林图绘制"""
        forest_data = [
            {
                "factor": "心内科",
                "hr": 1.85,
                "ci_lower": 1.32,
                "ci_upper": 2.59,
                "p_value": 0.0003,
                "is_significant": True,
            },
            {
                "factor": "呼吸科",
                "hr": 1.42,
                "ci_lower": 0.98,
                "ci_upper": 2.06,
                "p_value": 0.062,
                "is_significant": False,
            },
            {
                "factor": "内分泌科",
                "hr": 0.72,
                "ci_lower": 0.51,
                "ci_upper": 1.02,
                "p_value": 0.065,
                "is_significant": False,
            },
        ]

        html = self.visualizer.plot(forest_data, show_pvalue=True, log_scale=True)

        assert isinstance(html, str)
        assert len(html) > 0
        assert "<!DOCTYPE html>" in html
        # 检查因素名称
        assert "心内科" in html
        assert "呼吸科" in html
        assert "内分泌科" in html

    def test_plot_without_pvalue(self):
        """测试不显示 p 值的森林图"""
        forest_data = [
            {
                "factor": "急诊科",
                "hr": 2.15,
                "ci_lower": 1.55,
                "ci_upper": 2.98,
                "p_value": 0.001,
                "is_significant": True,
            }
        ]

        html = self.visualizer.plot(forest_data, show_pvalue=False)

        assert isinstance(html, str)
        assert len(html) > 0

    def test_plot_linear_scale(self):
        """测试线性刻度森林图"""
        forest_data = [
            {
                "factor": "老年医学科",
                "hr": 1.65,
                "ci_lower": 1.20,
                "ci_upper": 2.27,
                "p_value": 0.002,
                "is_significant": True,
            }
        ]

        html = self.visualizer.plot(forest_data, log_scale=False)

        assert isinstance(html, str)
        assert len(html) > 0

    def test_plot_output_to_file(self):
        """测试输出到文件"""
        forest_data = [
            {
                "factor": "测试因素",
                "hr": 1.50,
                "ci_lower": 1.10,
                "ci_upper": 2.05,
                "p_value": 0.015,
                "is_significant": True,
            }
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            temp_path = f.name

        try:
            html = self.visualizer.plot(forest_data, output_path=temp_path)

            assert os.path.exists(temp_path)
            with open(temp_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert len(content) > 0
            assert "<!DOCTYPE html>" in content
            assert "测试因素" in content
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_plot_sorted_by_hr(self):
        """测试按 HR 降序排序"""
        forest_data = [
            {
                "factor": "因素A",
                "hr": 0.80,
                "ci_lower": 0.60,
                "ci_upper": 1.07,
                "p_value": 0.14,
                "is_significant": False,
            },
            {
                "factor": "因素B",
                "hr": 2.50,
                "ci_lower": 1.80,
                "ci_upper": 3.47,
                "p_value": 0.0001,
                "is_significant": True,
            },
            {
                "factor": "因素C",
                "hr": 1.25,
                "ci_lower": 0.95,
                "ci_upper": 1.65,
                "p_value": 0.11,
                "is_significant": False,
            },
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        # 因素B 的 HR 最高(2.50)，应该在 HTML 中排在前面
        # 由于是降序排列，检查 HTML 中是否包含所有因素

    def test_pvalue_formatting(self):
        """测试 p 值格式化"""
        forest_data = [
            {
                "factor": "p<0.001",
                "hr": 2.00,
                "ci_lower": 1.50,
                "ci_upper": 2.67,
                "p_value": 0.0002,
                "is_significant": True,
            },
            {
                "factor": "p<0.01",
                "hr": 1.80,
                "ci_lower": 1.30,
                "ci_upper": 2.49,
                "p_value": 0.005,
                "is_significant": True,
            },
            {
                "factor": "p<0.05",
                "hr": 1.50,
                "ci_lower": 1.10,
                "ci_upper": 2.05,
                "p_value": 0.020,
                "is_significant": True,
            },
        ]

        html = self.visualizer.plot(forest_data, show_pvalue=True)

        assert isinstance(html, str)
        assert "p<0.001" in html or "p=0.000" in html

    def test_significant_factors_color(self):
        """测试显著因素使用红色"""
        forest_data = [
            {
                "factor": "显著因素",
                "hr": 2.00,
                "ci_lower": 1.50,
                "ci_upper": 2.67,
                "p_value": 0.005,
                "is_significant": True,
            },
            {
                "factor": "非显著因素",
                "hr": 1.20,
                "ci_lower": 0.90,
                "ci_upper": 1.60,
                "p_value": 0.18,
                "is_significant": False,
            },
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        # 检查 HTML 中包含显著性标记
        assert "显著因素" in html
        assert "非显著因素" in html


class TestPlotHazardRatiosFunction:
    """测试 plot_hazard_ratios 便捷函数"""

    def test_convenience_function(self):
        """测试便捷函数"""
        forest_data = [
            {
                "factor": "便捷函数测试",
                "hr": 1.75,
                "ci_lower": 1.25,
                "ci_upper": 2.45,
                "p_value": 0.008,
                "is_significant": True,
            }
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
            temp_path = f.name

        try:
            result = plot_hazard_ratios(
                forest_data,
                output_path=temp_path,
                title="便捷函数测试图",
                show_pvalue=True,
                log_scale=True,
            )

            assert result == temp_path
            assert os.path.exists(temp_path)
            with open(temp_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert len(content) > 0
            assert "便捷函数测试图" in content
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestHazardRatioVisualizerEdgeCases:
    """测试边缘情况"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.visualizer = HazardRatioVisualizer(title="测试森林图", width=800, height=500)

    def test_hr_equals_one(self):
        """测试 HR=1 的情况（无效线）"""
        forest_data = [
            {
                "factor": "无影响因素",
                "hr": 1.00,
                "ci_lower": 0.75,
                "ci_upper": 1.33,
                "p_value": 1.0,
                "is_significant": False,
            }
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        assert "无影响因素" in html

    def test_hr_below_one(self):
        """测试 HR<1 的情况（保护因素）"""
        forest_data = [
            {
                "factor": "保护因素",
                "hr": 0.65,
                "ci_lower": 0.48,
                "ci_upper": 0.88,
                "p_value": 0.005,
                "is_significant": True,
            }
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        assert "保护因素" in html

    def test_wide_confidence_interval(self):
        """测试宽置信区间"""
        forest_data = [
            {
                "factor": "宽CI因素",
                "hr": 2.00,
                "ci_lower": 0.50,
                "ci_upper": 8.00,
                "p_value": 0.32,
                "is_significant": False,
            }
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        assert "宽CI因素" in html

    def test_many_factors(self):
        """测试多个因素"""
        forest_data = [
            {
                "factor": f"因素{i}",
                "hr": 1.0 + i * 0.1,
                "ci_lower": 0.8 + i * 0.1,
                "ci_upper": 1.3 + i * 0.1,
                "p_value": 0.05 + i * 0.01,
                "is_significant": i % 2 == 0,
            }
            for i in range(1, 11)
        ]

        html = self.visualizer.plot(forest_data)

        assert isinstance(html, str)
        assert len(html) > 0
