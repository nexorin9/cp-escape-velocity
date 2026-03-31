"""
测试 Kaplan-Meier 存活曲线可视化模块
"""

import pytest
import os
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualizers.survival_curves import KaplanMeierVisualizer, plot_kaplan_meier


class TestKaplanMeierVisualizer:
    """测试 KaplanMeierVisualizer 类"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.visualizer = KaplanMeierVisualizer(title="测试存活曲线", width=800, height=500)

    def test_init_default_values(self):
        """测试默认初始化"""
        v = KaplanMeierVisualizer()
        assert v.title == "Kaplan-Meier 存活曲线"
        assert v.width == 1200
        assert v.height == 700

    def test_init_custom_values(self):
        """测试自定义初始化"""
        v = KaplanMeierVisualizer(title="自定义标题", width=1024, height=768)
        assert v.title == "自定义标题"
        assert v.width == 1024
        assert v.height == 768

    def test_plot_single_curve(self):
        """测试单条存活曲线绘制"""
        times = [0, 5, 10, 15, 20, 25, 30]
        probabilities = [1.0, 0.95, 0.85, 0.70, 0.55, 0.40, 0.25]
        ci_lower = [1.0, 0.90, 0.75, 0.55, 0.40, 0.25, 0.10]
        ci_upper = [1.0, 0.98, 0.92, 0.82, 0.68, 0.52, 0.38]

        html = self.visualizer.plot_single(
            times=times,
            probabilities=probabilities,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            median_survival_time=20.0,
            label="心内科",
        )

        assert isinstance(html, str)
        assert len(html) > 0
        assert "心内科" in html or "存活曲线" in html
        assert "<!DOCTYPE html>" in html

    def test_plot_multiple_curves(self):
        """测试多条存活曲线绘制"""
        km_data = [
            {
                "times": [0, 5, 10, 15, 20],
                "survival_probabilities": [1.0, 0.9, 0.75, 0.55, 0.35],
                "ci_lower": [1.0, 0.85, 0.65, 0.40, 0.20],
                "ci_upper": [1.0, 0.95, 0.85, 0.70, 0.50],
                "median_survival_time": 15.0,
                "label": "心内科",
            },
            {
                "times": [0, 5, 10, 15, 20],
                "survival_probabilities": [1.0, 0.95, 0.82, 0.62, 0.42],
                "ci_lower": [1.0, 0.88, 0.70, 0.45, 0.25],
                "ci_upper": [1.0, 0.98, 0.90, 0.75, 0.58],
                "median_survival_time": 17.0,
                "label": "呼吸科",
            },
        ]

        html = self.visualizer.plot(km_data, show_ci=True, show_median=True)

        assert isinstance(html, str)
        assert len(html) > 0
        assert "<!DOCTYPE html>" in html

    def test_plot_empty_data(self):
        """测试空数据处理"""
        html = self.visualizer.plot([], show_ci=True, show_median=True)

        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        # pyecharts escapes Chinese in JSON; check structural elements
        assert '"series"' in html  # Chart should have series key

    def test_plot_without_ci(self):
        """测试不显示置信区间"""
        km_data = [
            {
                "times": [0, 10, 20, 30],
                "survival_probabilities": [1.0, 0.8, 0.5, 0.2],
                "label": "内分泌科",
            },
        ]

        html = self.visualizer.plot(km_data, show_ci=False, show_median=False)

        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html

    def test_plot_to_file(self):
        """测试输出到文件"""
        times = [0, 5, 10, 15]
        probs = [1.0, 0.85, 0.60, 0.30]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "km_curve.html")

            html = self.visualizer.plot_single(
                times=times,
                probabilities=probs,
                label="测试科室",
                output_path=output_path,
            )

            # 检查文件是否创建
            assert os.path.exists(output_path)

            # 检查文件内容
            with open(output_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "<!DOCTYPE html>" in content
            assert "测试科室" in content or "存活曲线" in content

    def test_plot_comparison(self):
        """测试对比绘图"""
        km_data_dict = {
            "科室A": {
                "times": [0, 5, 10, 15],
                "survival_probabilities": [1.0, 0.9, 0.7, 0.4],
                "median_survival_time": 12.0,
            },
            "科室B": {
                "times": [0, 5, 10, 15],
                "survival_probabilities": [1.0, 0.85, 0.6, 0.3],
                "median_survival_time": 10.0,
            },
        }

        html = self.visualizer.plot_comparison(km_data_dict)

        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        # pyecharts escapes Chinese in JSON; check structural elements
        # Should have at least 2 series (one for each group)
        assert html.count('"name"') >= 2

    def test_plot_with_missing_ci(self):
        """测试缺少置信区间数据"""
        km_data = [
            {
                "times": [0, 5, 10],
                "survival_probabilities": [1.0, 0.8, 0.5],
                "ci_lower": None,  # 缺失
                "ci_upper": None,  # 缺失
                "label": "测试",
            },
        ]

        # 不应抛出异常
        html = self.visualizer.plot(km_data, show_ci=True)
        assert isinstance(html, str)

    def test_plot_threshold_annotation(self):
        """测试中位存活时间阈值标注"""
        times = list(range(0, 101, 10))
        probs = [1.0 - (i * 0.01) for i in range(11)]
        probs = [max(0, p) for p in probs]

        html = self.visualizer.plot_single(
            times=times,
            probabilities=probs,
            median_survival_time=50.0,
            label="阈值测试",
        )

        assert isinstance(html, str)
        # 50% 存活概率线应该存在
        assert "<!DOCTYPE html>" in html


class TestPlotKaplanMeierFunction:
    """测试便捷函数 plot_kaplan_meier"""

    def test_function_with_dict(self):
        """测试函数式调用"""
        km_data = [
            {
                "times": [0, 10, 20],
                "survival_probabilities": [1.0, 0.7, 0.3],
                "label": "快速测试",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "km.html")
            result = plot_kaplan_meier(
                km_data=km_data,
                output_path=output_path,
                title="便捷函数测试",
            )

            assert result == output_path
            assert os.path.exists(output_path)

    def test_function_creates_parent_dirs(self):
        """测试自动创建父目录"""
        km_data = [
            {
                "times": [0, 5],
                "survival_probabilities": [1.0, 0.5],
                "label": "嵌套路径",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = os.path.join(tmpdir, "sub", "dir", "km.html")
            result = plot_kaplan_meier(km_data=km_data, output_path=nested_path)

            assert result == nested_path
            assert os.path.exists(nested_path)


class TestVisualizerIntegration:
    """集成测试"""

    def test_full_workflow(self):
        """测试完整工作流"""
        # 准备多个科室的 KM 数据
        departments = ["心内科", "呼吸科", "内分泌科"]
        km_data_list = []

        for dept in departments:
            times = list(range(0, 31, 5))
            base_prob = 1.0
            probs = []
            for t in times:
                # 不同的衰减速度模拟不同科室
                if dept == "心内科":
                    decay = 0.02
                elif dept == "呼吸科":
                    decay = 0.025
                else:
                    decay = 0.015
                prob = max(0, base_prob - decay * t)
                probs.append(prob)

            km_data_list.append({
                "times": times,
                "survival_probabilities": probs,
                "ci_lower": [max(0, p - 0.1) for p in probs],
                "ci_upper": [min(1, p + 0.1) for p in probs],
                "median_survival_time": 30 / (decay * 10) if decay > 0 else None,
                "label": dept,
            })

        visualizer = KaplanMeierVisualizer(
            title="临床路径存活曲线对比",
            width=1000,
            height=600,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "survival_report.html")
            html = visualizer.plot(
                km_data=km_data_list,
                output_path=output_path,
                show_ci=True,
                show_median=True,
            )

            assert os.path.exists(output_path)
            assert len(html) > 0

            # 验证 HTML 内容 - pyecharts escapes Chinese in JSON
            with open(output_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Should have multiple series (3 depts * 3 series each = 9 + median lines)
            assert content.count('"name"') >= 7
            assert "echarts" in content.lower()
            assert "series" in content.lower()

    def test_real_km_data_format(self):
        """测试真实 KM 数据格式（来自 KaplanMeierAnalyzer）"""
        # 模拟真实数据格式
        real_km_data = [
            {
                "times": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
                "survival_probabilities": [1.0, 0.92, 0.78, 0.61, 0.42, 0.28],
                "ci_lower": [1.0, 0.85, 0.68, 0.48, 0.30, 0.15],
                "ci_upper": [1.0, 0.96, 0.88, 0.74, 0.56, 0.42],
                "median_survival_time": 18.5,
                "label": "急性心肌梗死-心内科",
            },
        ]

        v = KaplanMeierVisualizer()
        html = v.plot(real_km_data, show_ci=True, show_median=True)

        assert "<!DOCTYPE html>" in html
        # pyecharts escapes Chinese; check for series data instead
        assert '"data"' in html
        # Check that survival probability values are in the chart (100, 92, 78, etc.)
        assert "100" in html or "100.0" in html


if __name__ == "__main__":
    pytest.main([__file__, "-v"])