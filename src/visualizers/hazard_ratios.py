"""
临床路径逃逸速度预警器 - 风险比森林图可视化模块

本模块使用 pyecharts (ECharts) 生成 Cox 回归风险比森林图 HTML 可视化报告，
展示各风险因素的 HR 值、95% 置信区间和 p 值。
"""

from typing import Optional, List, Dict, Any
from pathlib import Path

from pyecharts import options as opts
from pyecharts.charts import Scatter, Line
from pyecharts.globals import ThemeType


class HazardRatioVisualizer:
    """
    Cox 回归风险比森林图可视化器

    使用 pyecharts 生成森林图 HTML 报告，支持：
    - 展示各风险因素的 HR 值（中心点）
    - 展示 95% 置信区间（横线）
    - 标注 p 值和显著性标记
    - 参考线 HR=1（无效线）
    - 按 HR 值排序显示

    Attributes:
        title: 图表标题
        width: 图表宽度（像素）
        height: 图表高度（像素）
    """

    def __init__(self, title: str = "Cox 回归风险比森林图", width: int = 1000, height: int = 600):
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
        forest_data: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        show_pvalue: bool = True,
        log_scale: bool = True,
    ) -> str:
        """
        绘制风险比森林图

        Args:
            forest_data: 森林图数据列表，每个元素包含：
                - factor: 因素名称
                - hr: 风险比值
                - ci_lower: 95% CI 下界
                - ci_upper: 95% CI 上界
                - p_value: p 值
                - is_significant: 是否显著（p < 0.05）
            output_path: 输出 HTML 文件路径（可选）
            show_pvalue: 是否显示 p 值标注
            log_scale: 是否使用对数刻度（推荐 True，更符合森林图习惯）

        Returns:
            HTML 字符串
        """
        if not forest_data:
            html_content = self._render_empty_chart()
            full_html = self._wrap_html(html_content)
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(full_html)
            return full_html

        # 按 HR 值降序排序
        sorted_data = sorted(forest_data, key=lambda x: x.get("hr", 1), reverse=True)

        # 提取数据
        factors = [d["factor"] for d in sorted_data]
        hrs = [d["hr"] for d in sorted_data]
        ci_lowers = [d["ci_lower"] for d in sorted_data]
        ci_uppers = [d["ci_upper"] for d in sorted_data]
        pvalues = [d["p_value"] for d in sorted_data]
        is_significant = [d.get("is_significant", False) for d in sorted_data]

        # 计算绘图区域
        if log_scale:
            # 对数刻度下，CI 范围
            all_cis = ci_lowers + ci_uppers
            min_x = max(0.1, min(all_cis) * 0.5)
            max_x = max(all_cis) * 2.0
        else:
            # 线性刻度下，CI 范围
            min_x = 0
            max_x = max(ci_uppers) * 1.5

        # 创建图表
        chart = self._create_forest_chart(
            factors=factors,
            hrs=hrs,
            ci_lowers=ci_lowers,
            ci_uppers=ci_uppers,
            pvalues=pvalues,
            is_significant=is_significant,
            show_pvalue=show_pvalue,
            log_scale=log_scale,
            min_x=min_x,
            max_x=max_x,
        )

        html_content = chart.render_embed()
        full_html = self._wrap_html(html_content, sorted_data, show_pvalue, log_scale)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_html)

        return full_html

    def _create_forest_chart(
        self,
        factors: List[str],
        hrs: List[float],
        ci_lowers: List[float],
        ci_uppers: List[float],
        pvalues: List[float],
        is_significant: List[bool],
        show_pvalue: bool,
        log_scale: bool,
        min_x: float,
        max_x: float,
    ) -> Line:
        """
        创建森林图

        Args:
            factors: 因素名称列表
            hrs: HR 值列表
            ci_lowers: CI 下界列表
            ci_uppers: CI 上界列表
            pvalues: p 值列表
            is_significant: 显著性列表
            show_pvalue: 是否显示 p 值
            log_scale: 是否使用对数刻度
            min_x: x 轴最小值
            max_x: x 轴最大值

        Returns:
            Line 图表对象
        """
        # 颜色列表：显著因素用红色，非显著用蓝色
        colors = []
        for sig in is_significant:
            if sig:
                colors.append("#ee6666")  # 红色 - 显著
            else:
                colors.append("#5470c6")  # 蓝色 - 不显著

        # 创建图表 - 使用 Line 展示
        chart = (
            Line(init_opts=opts.InitOpts(
                width=f"{self.width}px",
                height=f"{self.height}px",
                theme=ThemeType.LIGHT,
            ))
            .add_xaxis(xaxis_data=factors)
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle=" Cox 比例风险回归分析 - 风险比森林图",
                    pos_left="center",
                ),
                tooltip_opts=opts.TooltipOpts(
                    trigger="item",
                    formatter=self._get_tooltip_formatter(),
                ),
                xaxis_opts=opts.AxisOpts(
                    name="风险因素",
                    type_="category",
                    axislabel_opts=opts.LabelOpts(
                        rotate=30 if len(factors) > 5 else 0,
                    ),
                ),
                yaxis_opts=opts.AxisOpts(
                    name="风险比 (HR)",
                    type_="log" if log_scale else "value",
                    min_=min_x if log_scale else 0,
                    max_=max_x,
                ),
                datazoom_opts=[
                    opts.DataZoomOpts(
                        type_="inside",
                        range_start=0,
                        range_end=100,
                    ),
                ],
            )
        )

        # 添加 HR 中心点（菱形标记）
        chart.add_yaxis(
            series_name="HR",
            y_axis=hrs,
            symbol="diamond",
            symbol_size=14,
            linestyle_opts=opts.LineStyleOpts(
                width=2,
                color="#333333",
            ),
            itemstyle_opts=opts.ItemStyleOpts(
                color="#333333",
            ),
            label_opts=opts.LabelOpts(
                is_show=True,
                position="top",
                formatter="{c}",
                font_size=10,
                color="#333",
            ),
            tooltip_opts=opts.TooltipOpts(
                formatter="HR: {c}",
            ),
        )

        # 添加 CI 下界连线
        chart.add_yaxis(
            series_name="95% CI 下界",
            y_axis=ci_lowers,
            symbol="none",
            linestyle_opts=opts.LineStyleOpts(
                width=1.5,
                color="#999999",
                type_="dashed",
            ),
            label_opts=opts.LabelOpts(is_show=False),
            tooltip_opts=opts.TooltipOpts(is_show=False),
        )

        # 添加 CI 上界连线
        chart.add_yaxis(
            series_name="95% CI 上界",
            y_axis=ci_uppers,
            symbol="none",
            linestyle_opts=opts.LineStyleOpts(
                width=1.5,
                color="#999999",
                type_="dashed",
            ),
            label_opts=opts.LabelOpts(is_show=False),
            tooltip_opts=opts.TooltipOpts(is_show=False),
        )

        # 添加无效线 HR=1
        if log_scale and min_x <= 1 <= max_x:
            chart.add_yaxis(
                series_name="无效线 (HR=1)",
                y_axis=[1.0] * len(factors),
                symbol="none",
                linestyle_opts=opts.LineStyleOpts(
                    width=2,
                    color="#666666",
                    type_="dashdot",
                ),
                label_opts=opts.LabelOpts(is_show=False),
                tooltip_opts=opts.TooltipOpts(is_show=False),
            )

        # 添加 p 值标注
        if show_pvalue:
            pvalue_labels = []
            for pv in pvalues:
                if pv < 0.001:
                    pv_text = "p<0.001"
                elif pv < 0.01:
                    pv_text = f"p={pv:.3f}"
                else:
                    pv_text = f"p={pv:.2f}"
                pvalue_labels.append(pv_text)

            chart.add_yaxis(
                series_name="p 值",
                y_axis=[0] * len(pvalues),  # 放在最底部
                symbol="none",
                label_opts=opts.LabelOpts(
                    is_show=True,
                    position="bottom",
                    formatter=lambda p: pvalue_labels[p[0]] if p[0] < len(pvalue_labels) else "",
                    font_size=10,
                    color="#666",
                ),
                tooltip_opts=opts.TooltipOpts(is_show=False),
            )

        return chart

    def _get_tooltip_formatter(self) -> str:
        """
        获取 tooltip 格式化 JS 函数

        Returns:
            JS 函数字符串
        """
        return (
            "function(params) { "
            "var factor = params.axisValue; "
            "var seriesName = params.seriesName; "
            "var value = params.value; "
            "if (seriesName === 'HR') { "
            "return factor + ': HR = ' + value.toFixed(4); "
            "} "
            "return ''; "
            "}"
        )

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
            .add_xaxis(xaxis_data=[])
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=self.title,
                    subtitle="（无风险因素数据）",
                    pos_left="center",
                ),
            )
            .add_yaxis(
                series_name="无数据",
                y_axis=[],
            )
        )
        return line.render_embed()

    def _wrap_html(
        self,
        chart_html: str,
        forest_data: Optional[List[Dict[str, Any]]] = None,
        show_pvalue: bool = True,
        log_scale: bool = True,
    ) -> str:
        """
        将图表 HTML 包装为完整的 HTML 页面

        Args:
            chart_html: 图表 HTML 内容
            forest_data: 森林图数据（用于图例说明）
            show_pvalue: 是否显示 p 值
            log_scale: 是否使用对数刻度

        Returns:
            完整的 HTML 页面字符串
        """
        legend_info = ""
        if forest_data:
            # 生成图例说明表格
            table_rows = ""
            for d in forest_data:
                factor = d["factor"]
                hr = d["hr"]
                ci_lower = d["ci_lower"]
                ci_upper = d["ci_upper"]
                pvalue = d["p_value"]
                is_sig = d.get("is_significant", False)

                if pvalue < 0.001:
                    pv_text = "p<0.001"
                elif pvalue < 0.01:
                    pv_text = f"p={pvalue:.3f}"
                else:
                    pv_text = f"p={pvalue:.2f}"

                sig_marker = "**" if is_sig else ""

                table_rows += f"""
                <tr>
                    <td>{factor}</td>
                    <td>{hr:.2f}</td>
                    <td>[{ci_lower:.2f}, {ci_upper:.2f}]</td>
                    <td>{pv_text} {sig_marker}</td>
                </tr>"""

            legend_info = f"""
        <div class="legend-info">
            <strong>图例说明：</strong><br/>
            · 菱形点表示风险比（HR），横线表示 95% 置信区间（CI）<br/>
            · 虚线为 CI 边界，点线为无效线（HR = 1）<br/>
            · 红色表示 p &lt; 0.05，具有统计学显著性；蓝色表示无显著差异<br/>
            · 跨过无效线的因素无显著影响<br/>
            <table class="forest-table">
                <thead>
                    <tr>
                        <th>风险因素</th>
                        <th>HR</th>
                        <th>95% CI</th>
                        <th>p 值</th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
            <div class="sig-note">
                <strong>**</strong> 表示 p &lt; 0.05，具有统计学显著性
            </div>
        </div>"""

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
            padding: 15px;
            background-color: #f8f9fa;
            border-radius: 4px;
            font-size: 13px;
            color: #555;
        }}
        .legend-info strong {{
            color: #333;
        }}
        .forest-table {{
            width: 100%;
            margin-top: 10px;
            border-collapse: collapse;
            font-size: 12px;
        }}
        .forest-table th,
        .forest-table td {{
            padding: 8px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        .forest-table th {{
            background-color: #f0f0f0;
            font-weight: 600;
            color: #333;
        }}
        .forest-table tr:hover {{
            background-color: #f8f9fa;
        }}
        .sig-note {{
            margin-top: 10px;
            color: #888;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="chart-container">
        {chart_html}
        {legend_info}
    </div>
</body>
</html>"""


def plot_hazard_ratios(
    forest_data: List[Dict[str, Any]],
    output_path: str,
    title: str = "Cox 回归风险比森林图",
    show_pvalue: bool = True,
    log_scale: bool = True,
) -> str:
    """
    便捷函数：绘制风险比森林图

    Args:
        forest_data: 森林图数据列表
        output_path: 输出 HTML 文件路径
        title: 图表标题
        show_pvalue: 是否显示 p 值标注
        log_scale: 是否使用对数刻度

    Returns:
        HTML 文件路径
    """
    visualizer = HazardRatioVisualizer(title=title)
    html_content = visualizer.plot(
        forest_data,
        output_path=output_path,
        show_pvalue=show_pvalue,
        log_scale=log_scale,
    )
    return output_path
