"""
临床路径逃逸速度预警器 - Kaplan-Meier 存活曲线可视化模块

本模块使用 pyecharts (ECharts) 生成 Kaplan-Meier 存活曲线 HTML 可视化报告。
"""

from typing import Optional, List, Dict, Any
from pathlib import Path

from pyecharts import options as opts
from pyecharts.charts import Line
from pyecharts.globals import ThemeType


class KaplanMeierVisualizer:
    """
    Kaplan-Meier 存活曲线可视化器

    使用 pyecharts 生成存活曲线 HTML 报告，支持：
    - 多条曲线叠加对比（不同科室或不同节点）
    - 置信区间带绘制
    - 中位存活时间标注
    - 悬停详情显示

    Attributes:
        title: 图表标题
        width: 图表宽度（像素）
        height: 图表高度（像素）
    """

    def __init__(self, title: str = "Kaplan-Meier 存活曲线", width: int = 1200, height: int = 700):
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
        km_data: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        show_ci: bool = True,
        show_median: bool = True,
    ) -> str:
        """
        绘制 Kaplan-Meier 存活曲线

        Args:
            km_data: KM 可视化数据列表，每个元素包含：
                - times: 存活时间列表
                - survival_probabilities: 存活概率列表
                - ci_lower: 置信区间下界（可选）
                - ci_upper: 置信区间上界（可选）
                - median_survival_time: 中位存活时间（可选）
                - label: 曲线标签（如 "心内科" 或 "急性心肌梗死-节点1"）
            output_path: 输出 HTML 文件路径（可选）
            show_ci: 是否显示置信区间带
            show_median: 是否显示中位存活时间标注线

        Returns:
            HTML 字符串
        """
        if not km_data:
            return self._render_empty_chart()

        # 收集所有时间点，用于创建公共时间轴
        all_times = set()
        for data in km_data:
            all_times.update(data.get("times", []))
        sorted_times = sorted(all_times)

        # 颜色映射，用于多条曲线
        colors = [
            "#5470c6", "#91cc75", "#fac858", "#ee6666",
            "#73c0de", "#3ba272", "#fc8452", "#9a60b4",
            "#ea7ccc", "#48b8d0", "#c23531", "#2f4554",
        ]

        # 创建主图表
        line = (
            Line(init_opts=opts.InitOpts(
                width=f"{self.width}px",
                height=f"{self.height}px",
                theme=ThemeType.LIGHT,
            ))
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle=" Kaplan-Meier 存活曲线分析",
                    pos_left="center",
                ),
                tooltip_opts=opts.TooltipOpts(
                    trigger="axis",
                    formatter="{b} 天<br/>存活概率: {c}%",
                ),
                legend_opts=opts.LegendOpts(
                    pos_left="right",
                    pos_top="middle",
                    orient="vertical",
                ),
                xaxis_opts=opts.AxisOpts(
                    name="时间（天）",
                    type_="value",
                    min_=0,
                    max_=max(sorted_times) * 1.05 if sorted_times else 100,
                ),
                yaxis_opts=opts.AxisOpts(
                    name="存活概率",
                    type_="value",
                    min_=0,
                    max_=1.05,
                    axislabel_opts=opts.LabelOpts(
                        formatter="{value}%",
                    ),
                ),
                datazoom_opts=[
                    opts.DataZoomOpts(
                        type_="inside",
                        range_start=0,
                        range_end=100,
                    ),
                    opts.DataZoomOpts(
                        type_="slider",
                        range_start=0,
                        range_end=100,
                        pos_top="90%",
                    ),
                ],
            )
        )

        # 添加每条曲线
        for idx, data in enumerate(km_data):
            times = data.get("times", [])
            probabilities = data.get("survival_probabilities", [])
            ci_lower = data.get("ci_lower", [])
            ci_upper = data.get("ci_upper", [])
            median_time = data.get("median_survival_time")
            label = data.get("label", f"曲线 {idx + 1}")
            color = colors[idx % len(colors)]

            if not times or not probabilities:
                continue

            # 转换概率为百分比
            probs_pct = [p * 100 for p in probabilities]

            # 添加存活曲线
            line.add_xaxis(xaxis_data=[int(t) for t in times])
            line.add_yaxis(
                series_name=label,
                y_axis=probs_pct,
                is_smooth=True,
                linestyle_opts=opts.LineStyleOpts(
                    width=2,
                    color=color,
                ),
                itemstyle_opts=opts.ItemStyleOpts(
                    color=color,
                ),
                label_opts=opts.LabelOpts(
                    is_show=False,
                ),
                tooltip_opts=opts.TooltipOpts(
                    trigger="item",
                    formatter="{b} 天<br/>存活概率: {c}%",
                ),
            )

            # 添加置信区间（使用两条半透明线表示上下界，不使用堆叠）
            if show_ci and ci_lower and ci_upper and len(ci_lower) == len(times):
                ci_lower_pct = [p * 100 for p in ci_lower]
                ci_upper_pct = [p * 100 for p in ci_upper]

                # 上界
                line.add_yaxis(
                    series_name=f"{label} 95%CI 上界",
                    y_axis=ci_upper_pct,
                    is_smooth=True,
                    linestyle_opts=opts.LineStyleOpts(
                        width=1,
                        color=color,
                        opacity=0.4,
                        type_="dashed",
                    ),
                    label_opts=opts.LabelOpts(is_show=False),
                    tooltip_opts=opts.TooltipOpts(
                        trigger="item",
                        formatter="{b} 天<br/>95%CI 上界: {c}%",
                    ),
                )

                # 下界
                line.add_yaxis(
                    series_name=f"{label} 95%CI 下界",
                    y_axis=ci_lower_pct,
                    is_smooth=True,
                    linestyle_opts=opts.LineStyleOpts(
                        width=1,
                        color=color,
                        opacity=0.4,
                        type_="dashed",
                    ),
                    label_opts=opts.LabelOpts(is_show=False),
                    tooltip_opts=opts.TooltipOpts(
                        trigger="item",
                        formatter="{b} 天<br/>95%CI 下界: {c}%",
                    ),
                )

            # 添加中位存活时间标注线（水平虚线）
            if show_median and median_time is not None:
                line.add_yaxis(
                    series_name=f"{label} 中位时间",
                    y_axis=[50.0] * len(times),
                    is_smooth=False,
                    linestyle_opts=opts.LineStyleOpts(
                        width=1,
                        type_="dashed",
                        color=color,
                        opacity=0.5,
                    ),
                    label_opts=opts.LabelOpts(is_show=False),
                    tooltip_opts=opts.TooltipOpts(is_show=False),
                )

        # 渲染图表
        html_content = line.render_embed()

        # 包装为完整 HTML
        full_html = self._wrap_html(html_content)

        # 如果提供了输出路径，保存文件
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_html)

        return full_html

    def plot_single(
        self,
        times: List[float],
        probabilities: List[float],
        ci_lower: Optional[List[float]] = None,
        ci_upper: Optional[List[float]] = None,
        median_survival_time: Optional[float] = None,
        label: str = "存活曲线",
        output_path: Optional[str] = None,
    ) -> str:
        """
        绘制单条存活曲线

        Args:
            times: 存活时间列表
            probabilities: 存活概率列表
            ci_lower: 置信区间下界（可选）
            ci_upper: 置信区间上界（可选）
            median_survival_time: 中位存活时间（可选）
            label: 曲线标签
            output_path: 输出 HTML 文件路径（可选）

        Returns:
            HTML 字符串
        """
        km_data = [{
            "times": times,
            "survival_probabilities": probabilities,
            "ci_lower": ci_lower or [],
            "ci_upper": ci_upper or [],
            "median_survival_time": median_survival_time,
            "label": label,
        }]

        return self.plot(km_data, output_path, show_ci=ci_lower is not None, show_median=True)

    def _render_empty_chart(self) -> str:
        """
        渲染空图表（当没有数据时）

        Returns:
            HTML 字符串
        """
        line = (
            Line(init_opts=opts.InitOpts(
                width=f"{self.width}px",
                height=f"{self.height}px",
                theme=ThemeType.LIGHT,
            ))
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle="（无数据）",
                    pos_left="center",
                ),
            )
            .add_xaxis(xaxis_data=[])
            .add_yaxis(
                series_name="无数据",
                y_axis=[],
            )
        )
        html_content = line.render_embed()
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
        .ci-note {{
            color: #888;
            font-style: italic;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <div class="chart-container">
        {chart_html}
        <div class="legend-info">
            <strong>图例说明：</strong><br/>
            · 每条曲线代表一个分组（科室、节点或科室×节点）的存活概率随时间变化<br/>
            · 置信区间带（阴影区域）表示 95% 置信区间<br/>
            · 虚线标注中位存活时间（50% 存活概率）<br/>
            <span class="ci-note">注：置信区间越宽表示样本量越小，估计不确定性越大</span>
        </div>
    </div>
</body>
</html>"""

    def plot_comparison(
        self,
        km_data_dict: Dict[str, Dict[str, Any]],
        output_path: Optional[str] = None,
    ) -> str:
        """
        绘制多条存活曲线对比图

        Args:
            km_data_dict: 分组名称到 KM 数据的字典
            output_path: 输出 HTML 文件路径（可选）

        Returns:
            HTML 字符串
        """
        km_data_list = []
        for name, data in km_data_dict.items():
            data["label"] = name
            km_data_list.append(data)

        return self.plot(km_data_list, output_path)


def plot_kaplan_meier(
    km_data: List[Dict[str, Any]],
    output_path: str,
    title: str = "Kaplan-Meier 存活曲线",
    show_ci: bool = True,
) -> str:
    """
    便捷函数：绘制 Kaplan-Meier 存活曲线

    Args:
        km_data: KM 可视化数据列表
        output_path: 输出 HTML 文件路径
        title: 图表标题
        show_ci: 是否显示置信区间

    Returns:
        HTML 文件路径
    """
    visualizer = KaplanMeierVisualizer(title=title)
    html_content = visualizer.plot(km_data, output_path=output_path, show_ci=show_ci)
    return output_path