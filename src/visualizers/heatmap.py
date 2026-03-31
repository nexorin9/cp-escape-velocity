"""
临床路径逃逸速度预警器 - 告警热力图可视化模块

本模块使用 pyecharts (ECharts) 生成科室×时间的告警热力图 HTML 可视化报告。
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from pathlib import Path
from collections import defaultdict

from pyecharts import options as opts
from pyecharts.charts import HeatMap
from pyecharts.globals import ThemeType


class AlertHeatmapVisualizer:
    """
    告警热力图可视化器

    使用 pyecharts 生成科室×时间的告警热力图 HTML 报告，支持：
    - X 轴为时间（天/周/月）
    - Y 轴为科室
    - 颜色深浅表示告警级别（绿色=正常，黄色=预警，橙色=警告，红色=危急）
    - 鼠标悬停显示详情（节点、速率、告警级别）

    Attributes:
        title: 图表标题
        width: 图表宽度（像素）
        height: 图表高度（像素）
    """

    # 告警级别对应的数值（用于热力图数值编码）
    # 绿色=0, 黄色=1, 橙色=2, 红色=3
    LEVEL_TO_VALUE = {
        "green": 0,
        "yellow": 1,
        "orange": 2,
        "red": 3,
    }

    # 告警级别对应的颜色（ECharts 热力图颜色映射）
    # 从绿到红渐变：绿色(正常) -> 黄色(预警) -> 橙色(警告) -> 红色(危急)
    HEATMAP_COLORS = [
        "#e6fff0",  # 0 - 绿色极淡（正常）
        "#ffff00",  # 1 - 黄色（预警）
        "#ff7f00",  # 2 - 橙色（警告）
        "#ff0000",  # 3 - 红色（危急）
    ]

    def __init__(self, title: str = "科室告警热力图", width: int = 1200, height: int = 700):
        """
        初始化可视化器

        Args:
            title: 图表标题
            width: 图表宽度（像素）
            height: 图表高度（像素）
        """
        self.title = title
        self.width = width
        self.height = height

    def plot(
        self,
        alert_events: List[Any],
        output_path: Optional[str] = None,
        time_unit: str = "day",
    ) -> str:
        """
        绘制告警热力图

        Args:
            alert_events: AlertEvent 告警事件列表
            output_path: 输出 HTML 文件路径（可选）
            time_unit: 时间单位，可选 "day"（按天）或 "week"（按周）或 "month"（按月）

        Returns:
            HTML 字符串
        """
        if not alert_events:
            html_content = self._render_empty_chart()
            full_html = self._wrap_html(html_content)
            # 如果提供了输出路径，保存文件
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(full_html)
            return full_html

        # 按科室和时间聚合告警数据
        heatmap_data, y_labels, time_labels = self._aggregate_alerts(
            alert_events, time_unit
        )

        # 渲染热力图
        html_content = self._render_heatmap(
            heatmap_data, y_labels, time_labels
        )

        # 包装为完整 HTML
        full_html = self._wrap_html(html_content)

        # 如果提供了输出路径，保存文件
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_html)

        return full_html

    def _aggregate_alerts(
        self,
        alert_events: List[Any],
        time_unit: str,
    ) -> tuple:
        """
        将告警事件聚合为热力图数据格式

        Args:
            alert_events: AlertEvent 列表
            time_unit: 时间单位

        Returns:
            (heatmap_data, y_labels, time_labels) 元组
        """
        # 按科室聚合
        dept_alerts = defaultdict(lambda: defaultdict(list))
        all_depts = set()
        all_times = set()

        for event in alert_events:
            dept = event.dept
            node_id = event.node_id
            level = event.level
            velocity = event.velocity

            all_depts.add(dept)

            # 根据时间单位提取时间键
            if isinstance(event.timestamp, datetime):
                if time_unit == "day":
                    time_key = event.timestamp.strftime("%Y-%m-%d")
                elif time_unit == "week":
                    # 按 ISO 周
                    time_key = event.timestamp.strftime("%Y-W%W")
                elif time_unit == "month":
                    time_key = event.timestamp.strftime("%Y-%m")
                else:
                    time_key = event.timestamp.strftime("%Y-%m-%d")
            else:
                time_key = str(event.timestamp)

            all_times.add(time_key)
            dept_alerts[dept][time_key].append({
                "node_id": node_id,
                "level": level,
                "velocity": velocity,
            })

        # 排序时间和科室
        time_labels = sorted(all_times)
        y_labels = sorted(all_depts)

        # 构建热力图数据
        # ECharts HeatMap 格式: [[x_index, y_index, value], ...]
        heatmap_data = []
        for y_idx, dept in enumerate(y_labels):
            for x_idx, time_label in enumerate(time_labels):
                alerts_in_cell = dept_alerts[dept][time_label]
                if alerts_in_cell:
                    # 取最高告警级别作为该单元格的数值
                    max_level_value = max(
                        self.LEVEL_TO_VALUE.get(a["level"], 0)
                        for a in alerts_in_cell
                    )
                    # 同时考虑事件数量作为附加值
                    count = len(alerts_in_cell)
                    # 热力图数值 = 级别值 * 100 + 事件数（保证级别主导）
                    value = max_level_value * 100 + count
                    heatmap_data.append([x_idx, y_idx, value])
                else:
                    # 无告警，设为 -1（不显示）
                    heatmap_data.append([x_idx, y_idx, -1])

        return heatmap_data, y_labels, time_labels

    def _render_heatmap(
        self,
        heatmap_data: List[List[Any]],
        y_labels: List[str],
        time_labels: List[str],
    ) -> str:
        """
        渲染热力图 HTML

        Args:
            heatmap_data: 热力图数据
            y_labels: Y 轴标签（科室列表）
            time_labels: X 轴标签（时间列表）

        Returns:
            HTML 字符串
        """
        # 过滤掉值为 -1 的数据点（无告警）
        filtered_data = [d for d in heatmap_data if d[2] >= 0]

        # 转换数据格式为 pyecharts HeatMap 格式
        # pyecharts 2.x 格式: {'value': [x_index, y_index, heat_value]}
        chart_data = [
            {"value": [d[0], d[1], d[2]]}
            for d in filtered_data
        ]

        # yaxis_data 格式: [{'name': 'label1'}, {'name': 'label2'}, ...]
        yaxis_data = [{"name": label} for label in y_labels]

        heatmap = (
            HeatMap(init_opts=opts.InitOpts(
                width=f"{self.width}px",
                height=f"{self.height}px",
                theme=ThemeType.LIGHT,
            ))
            .add_xaxis(xaxis_data=time_labels)
            .add_yaxis(
                series_name="告警级别",
                yaxis_data=yaxis_data,
                value=chart_data,
                label_opts=opts.LabelOpts(
                    is_show=False,
                ),
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle=" 科室×时间 告警热力图",
                    pos_left="center",
                ),
                tooltip_opts=opts.TooltipOpts(
                    trigger="item",
                    formatter=self._get_tooltip_formatter(),
                ),
                xaxis_opts=opts.AxisOpts(
                    name="时间",
                    type_="category",
                    axislabel_opts=opts.LabelOpts(
                        rotate=45 if len(time_labels) > 10 else 0,
                    ),
                    splitarea_opts=opts.SplitAreaOpts(
                        is_show=True,
                    ),
                ),
                yaxis_opts=opts.AxisOpts(
                    name="科室",
                    type_="category",
                    splitarea_opts=opts.SplitAreaOpts(
                        is_show=True,
                    ),
                ),
                visualmap_opts=opts.VisualMapOpts(
                    min_=0,
                    max_=400,
                    is_piecewise=True,
                    orient="vertical",
                    pos_right="right",
                    pos_top="middle",
                    range_text=["告警级别", ""],
                    pieces=[
                        {"min": 0, "max": 0, "label": "无告警", "color": "#f0f0f0"},
                        {"min": 1, "max": 100, "label": "黄色", "color": "#ffff00"},
                        {"min": 101, "max": 200, "label": "橙色", "color": "#ff7f00"},
                        {"min": 201, "max": 300, "label": "红色", "color": "#ff0000"},
                        {"min": 301, "max": 400, "label": "红色(多)", "color": "#cc0000"},
                    ],
                    textstyle_opts=opts.TextStyleOpts(
                        color="#333",
                    ),
                ),
            )
        )

        return heatmap.render_embed()

    def _get_tooltip_formatter(self) -> str:
        """
        获取 tooltip 格式化 JS 函数

        Returns:
            JS 函数字符串
        """
        return (
            "function(params) { "
            "var data = params.data; "
            "var level = Math.floor(data[2] / 100); "
            "var count = data[2] % 100; "
            "var levelText = ''; "
            "if (level === 0) levelText = '绿色-正常'; "
            "else if (level === 1) levelText = '黄色-预警'; "
            "else if (level === 2) levelText = '橙色-警告'; "
            "else if (level === 3) levelText = '红色-危急'; "
            "else levelText = '未知'; "
            "return '时间: ' + data[3] + '<br/>科室: ' + data[1] + "
            "'<br/>告警级别: ' + levelText + '<br/>事件数: ' + count; "
            "}"
        )

    def _render_empty_chart(self) -> str:
        """
        渲染空图表（当没有数据时）

        Returns:
            HTML 字符串
        """
        heatmap = (
            HeatMap(init_opts=opts.InitOpts(
                width=f"{self.width}px",
                height=f"{self.height}px",
                theme=ThemeType.LIGHT,
            ))
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle="（无告警数据）",
                    pos_left="center",
                ),
            )
        )
        html_content = heatmap.render_embed()
        return self._wrap_html(html_content)

    def _wrap_html(self, chart_html: str) -> str:
        """
        将图表 HTML 包装为完整的 HTML 页面

        Args:
            chart_html: 图表 HTML 内容

        Returns:
            完整的 HTML 页面字符串
        """
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: #f5f7fa;
            padding: 20px;
        }}
        .chart-container {{
            background-color: white;
            border-radius: 8px;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
            padding: 20px;
            margin-bottom: 20px;
        }}
        .chart-title {{
            font-size: 18px;
            font-weight: 600;
            color: #333;
            margin-bottom: 15px;
        }}
        .chart-subtitle {{
            font-size: 14px;
            color: #666;
            margin-bottom: 20px;
        }}
        .legend-info {{
            margin-top: 15px;
            padding: 10px;
            background-color: #f8f9fa;
            border-radius: 4px;
            font-size: 13px;
            color: #555;
        }}
        .legend-info strong {{
            color: #333;
        }}
        .color-guide {{
            display: flex;
            gap: 20px;
            margin-top: 10px;
            flex-wrap: wrap;
        }}
        .color-item {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        .color-box {{
            width: 20px;
            height: 20px;
            border-radius: 3px;
            border: 1px solid #ddd;
        }}
    </style>
</head>
<body>
    <div class="chart-container">
        {chart_html}
        <div class="legend-info">
            <strong>图例说明：</strong><br/>
            · 热力图展示各科室在不同时间的告警情况<br/>
            · 颜色越深（黄→橙→红）表示告警级别越高<br/>
            · 鼠标悬停可查看详细告警信息<br/>
            <div class="color-guide">
                <div class="color-item">
                    <div class="color-box" style="background-color: #f0f0f0;"></div>
                    <span>无告警</span>
                </div>
                <div class="color-item">
                    <div class="color-box" style="background-color: #ffff00;"></div>
                    <span>黄色-预警</span>
                </div>
                <div class="color-item">
                    <div class="color-box" style="background-color: #ff7f00;"></div>
                    <span>橙色-警告</span>
                </div>
                <div class="color-item">
                    <div class="color-box" style="background-color: #ff0000;"></div>
                    <span>红色-危急</span>
                </div>
            </div>
        </div>
    </div>
</body>
</html>"""


def plot_alert_heatmap(
    alert_events: List[Any],
    output_path: str,
    title: str = "科室告警热力图",
    time_unit: str = "day",
) -> str:
    """
    便捷函数：绘制告警热力图

    Args:
        alert_events: AlertEvent 告警事件列表
        output_path: 输出 HTML 文件路径
        title: 图表标题
        time_unit: 时间单位

    Returns:
        HTML 文件路径
    """
    visualizer = AlertHeatmapVisualizer(title=title)
    html_content = visualizer.plot(alert_events, output_path=output_path, time_unit=time_unit)
    return output_path