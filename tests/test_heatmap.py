"""
临床路径逃逸速度预警器 - 告警热力图可视化测试

测试 AlertHeatmapVisualizer 类的功能。
"""

import pytest
from datetime import datetime
from src.visualizers.heatmap import AlertHeatmapVisualizer
from src.models import AlertEvent


class TestAlertHeatmapVisualizer:
    """AlertHeatmapVisualizer 测试类"""

    @pytest.fixture
    def visualizer(self):
        """创建可视化器实例"""
        return AlertHeatmapVisualizer(title="测试热力图", width=800, height=600)

    @pytest.fixture
    def sample_alerts(self):
        """创建示例告警事件"""
        return [
            AlertEvent.create(
                dept="心内科",
                node_id="NODE001",
                velocity=0.85,
                level="red",
                message="心内科 NODE001 节点逃逸"
            ),
            AlertEvent.create(
                dept="心内科",
                node_id="NODE002",
                velocity=0.60,
                level="orange",
                message="心内科 NODE002 节点逃逸"
            ),
            AlertEvent.create(
                dept="呼吸科",
                node_id="NODE001",
                velocity=0.45,
                level="yellow",
                message="呼吸科 NODE001 节点预警"
            ),
            AlertEvent.create(
                dept="呼吸科",
                node_id="NODE003",
                velocity=0.30,
                level="yellow",
                message="呼吸科 NODE003 节点预警"
            ),
            AlertEvent.create(
                dept="内分泌科",
                node_id="NODE001",
                velocity=0.15,
                level="yellow",
                message="内分泌科 NODE001 节点预警"
            ),
        ]

    @pytest.fixture
    def empty_alerts(self):
        """创建空告警列表"""
        return []

    def test_init(self, visualizer):
        """测试可视化器初始化"""
        assert visualizer.title == "测试热力图"
        assert visualizer.width == 800
        assert visualizer.height == 600

    def test_init_default_values(self):
        """测试默认值初始化"""
        visualizer = AlertHeatmapVisualizer()
        assert visualizer.title == "科室告警热力图"
        assert visualizer.width == 1200
        assert visualizer.height == 700

    def test_aggregate_alerts_day(self, visualizer, sample_alerts):
        """测试按天聚合告警数据"""
        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            sample_alerts, "day"
        )

        # 验证科室标签
        assert "心内科" in y_labels
        assert "呼吸科" in y_labels
        assert "内分泌科" in y_labels

        # 验证时间标签格式
        for label in time_labels:
            assert len(label) == 10  # YYYY-MM-DD 格式
            assert "-" in label

        # 验证热力图数据格式
        assert all(len(d) == 3 for d in heatmap_data)  # [x, y, value]
        assert all(isinstance(d[0], int) for d in heatmap_data)  # x 索引
        assert all(isinstance(d[1], int) for d in heatmap_data)  # y 索引

    def test_aggregate_alerts_week(self, visualizer, sample_alerts):
        """测试按周聚合告警数据"""
        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            sample_alerts, "week"
        )

        # 验证时间标签格式
        for label in time_labels:
            assert "W" in label  # YYYY-Www 格式

    def test_aggregate_alerts_month(self, visualizer, sample_alerts):
        """测试按月聚合告警数据"""
        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            sample_alerts, "month"
        )

        # 验证时间标签格式
        for label in time_labels:
            assert len(label) == 7  # YYYY-MM 格式
            assert "-" in label

    def test_aggregate_alerts_empty(self, visualizer, empty_alerts):
        """测试空告警列表聚合"""
        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            empty_alerts, "day"
        )

        assert heatmap_data == []
        assert y_labels == []
        assert time_labels == []

    def test_aggregate_alerts_with_same_time_and_dept(self, visualizer):
        """测试同一时间同一科室多条告警聚合"""
        now = datetime.now()
        alerts = [
            AlertEvent(
                alert_id="1",
                timestamp=now,
                dept="心内科",
                node_id="NODE001",
                velocity=0.85,
                level="red",
                message="告警1"
            ),
            AlertEvent(
                alert_id="2",
                timestamp=now,
                dept="心内科",
                node_id="NODE002",
                velocity=0.60,
                level="orange",
                message="告警2"
            ),
        ]

        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            alerts, "day"
        )

        # 找到心内科在当前时间点的数据
        dept_idx = y_labels.index("心内科")
        time_idx = time_labels.index(now.strftime("%Y-%m-%d"))

        # 该单元格应该有最高级别（红色=3）* 100 + 事件数（2）= 302
        cell_data = None
        for d in heatmap_data:
            if d[0] == time_idx and d[1] == dept_idx:
                cell_data = d
                break

        assert cell_data is not None
        assert cell_data[2] == 302  # 红色级别 * 100 + 2个事件

    def test_aggregate_alerts_level_priority(self, visualizer):
        """测试告警级别优先级（最高级别为准）"""
        now = datetime.now()
        alerts = [
            AlertEvent(
                alert_id="1",
                timestamp=now,
                dept="心内科",
                node_id="NODE001",
                velocity=0.85,
                level="yellow",
                message="告警1"
            ),
            AlertEvent(
                alert_id="2",
                timestamp=now,
                dept="心内科",
                node_id="NODE002",
                velocity=0.60,
                level="red",
                message="告警2"
            ),
        ]

        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            alerts, "day"
        )

        # 应该取最高级别（红色=3）
        dept_idx = y_labels.index("心内科")
        time_idx = time_labels.index(now.strftime("%Y-%m-%d"))

        cell_data = None
        for d in heatmap_data:
            if d[0] == time_idx and d[1] == dept_idx:
                cell_data = d
                break

        assert cell_data is not None
        assert cell_data[2] == 302  # 红色级别 * 100 + 2个事件

    def test_render_heatmap(self, visualizer, sample_alerts):
        """测试热力图渲染"""
        heatmap_data, y_labels, time_labels = visualizer._aggregate_alerts(
            sample_alerts, "day"
        )

        html_content = visualizer._render_heatmap(
            heatmap_data, y_labels, time_labels
        )

        assert html_content is not None
        assert isinstance(html_content, str)
        assert len(html_content) > 0

    def test_render_empty_chart(self, visualizer):
        """测试空图表渲染"""
        html_content = visualizer._render_empty_chart()

        assert html_content is not None
        # pyecharts 将中文编码为 Unicode 转义序列
        # "（无告警数据）" -> \uff08\u65e0\u544a\u8b66\u6570\u636e\uff09
        assert "\\u65e0\\u544a\\u8b66" in html_content or "无告警" in html_content

    def test_wrap_html(self, visualizer):
        """测试 HTML 包装"""
        chart_html = "<div>Test Chart</div>"
        full_html = visualizer._wrap_html(chart_html)

        assert "<!DOCTYPE html>" in full_html
        assert "<html lang=\"zh-CN\">" in full_html
        assert chart_html in full_html
        assert "图例说明" in full_html
        assert "心内科" in full_html or "呼吸科" in full_html or full_html.count("color-box") >= 4

    def test_plot_returns_html(self, visualizer, sample_alerts):
        """测试 plot 方法返回 HTML"""
        html_content = visualizer.plot(sample_alerts)

        assert html_content is not None
        assert isinstance(html_content, str)
        assert "<!DOCTYPE html>" in html_content
        assert "热力图" in html_content or "heatmap" in html_content.lower()

    def test_plot_with_output_path(self, visualizer, sample_alerts, tmp_path):
        """测试带输出路径的 plot 方法"""
        output_file = tmp_path / "test_heatmap.html"

        html_content = visualizer.plot(
            sample_alerts,
            output_path=str(output_file),
            time_unit="day"
        )

        assert output_file.exists()
        assert output_file.read_text(encoding="utf-8") == html_content

    def test_plot_empty_alerts(self, visualizer, empty_alerts):
        """测试空告警列表的 plot 方法"""
        html_content = visualizer.plot(empty_alerts)

        assert html_content is not None
        # pyecharts 将中文编码为 Unicode 转义序列
        assert "\\u65e0\\u544a\\u8b66" in html_content or "无告警" in html_content

    def test_plot_different_time_units(self, visualizer, sample_alerts):
        """测试不同时间单位的 plot 方法"""
        for time_unit in ["day", "week", "month"]:
            html_content = visualizer.plot(
                sample_alerts,
                time_unit=time_unit
            )
            assert html_content is not None
            assert len(html_content) > 0

    def test_tooltip_formatter(self, visualizer):
        """测试 tooltip 格式化函数"""
        formatter = visualizer._get_tooltip_formatter()

        assert "function(params)" in formatter
        assert "levelText" in formatter
        assert "return" in formatter

    def test_level_to_value_mapping(self, visualizer):
        """测试告警级别数值映射"""
        assert visualizer.LEVEL_TO_VALUE["green"] == 0
        assert visualizer.LEVEL_TO_VALUE["yellow"] == 1
        assert visualizer.LEVEL_TO_VALUE["orange"] == 2
        assert visualizer.LEVEL_TO_VALUE["red"] == 3

    def test_heatmap_colors(self, visualizer):
        """测试热力图颜色配置"""
        assert len(visualizer.HEATMAP_COLORS) == 4
        assert "#e6fff0" in visualizer.HEATMAP_COLORS[0]  # 绿色极淡
        assert "#ffff00" in visualizer.HEATMAP_COLORS[1]  # 黄色
        assert "#ff7f00" in visualizer.HEATMAP_COLORS[2]  # 橙色
        assert "#ff0000" in visualizer.HEATMAP_COLORS[3]  # 红色


class TestPlotAlertHeatmapFunction:
    """便捷函数测试"""

    def test_plot_alert_heatmap(self, tmp_path):
        """测试便捷函数"""
        from src.visualizers.heatmap import plot_alert_heatmap

        alerts = [
            AlertEvent.create(
                dept="心内科",
                node_id="NODE001",
                velocity=0.85,
                level="red",
                message="心内科 NODE001 节点逃逸"
            ),
        ]

        output_path = tmp_path / "heatmap.html"
        result = plot_alert_heatmap(
            alerts,
            output_path=str(output_path),
            title="测试",
            time_unit="day"
        )

        assert output_path.exists()
        assert result == str(output_path)

    def test_plot_alert_heatmap_empty(self, tmp_path):
        """测试空数据的便捷函数"""
        from src.visualizers.heatmap import plot_alert_heatmap

        output_path = tmp_path / "heatmap.html"
        result = plot_alert_heatmap(
            [],
            output_path=str(output_path)
        )

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        # pyecharts 将中文编码为 Unicode 转义序列
        assert "\\u65e0\\u544a\\u8b66" in content or "无告警" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])