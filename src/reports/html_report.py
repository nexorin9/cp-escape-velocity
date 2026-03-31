"""
临床路径逃逸速度预警器 - HTML 报告生成模块

本模块整合所有可视化模块，生成完整的 HTML 告警报告。
"""

from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime

from ..models import AlertEvent, EscapeVelocityResult
from ..config import DetectionConfig
from ..visualizers.survival_curves import KaplanMeierVisualizer
from ..visualizers.heatmap import AlertHeatmapVisualizer
from ..visualizers.hazard_ratios import HazardRatioVisualizer


class HTMLReportGenerator:
    """
    HTML 报告生成器

    整合所有可视化模块，生成完整的 HTML 告警报告，包含：
    - 报告封面（项目名、数据时间范围、摘要统计）
    - 分节结构（概述、存活分析、逃逸速度告警、风险因素分析）
    - CSS 样式（简洁、打印友好）

    Attributes:
        config: 检测配置
        title: 报告标题
        output_dir: 输出目录
    """

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        title: str = "临床路径逃逸速度预警报告",
        output_dir: str = "output",
    ):
        """
        初始化 HTML 报告生成器

        Args:
            config: 检测配置（用于获取输出路径等配置）
            title: 报告标题
            output_dir: 输出目录
        """
        self.config = config or DetectionConfig.default()
        self.title = title
        self.output_dir = output_dir

    def generate(
        self,
        km_analyzer: Any,
        escape_engine: Any,
        alert_generator: Any,
        cox_analyzer: Optional[Any] = None,
        records: Optional[List[Any]] = None,
        output_filename: Optional[str] = None,
    ) -> str:
        """
        生成完整的 HTML 告警报告

        Args:
            km_analyzer: KaplanMeierAnalyzer 实例
            escape_engine: EscapeVelocityEngine 实例
            alert_generator: AlertGenerator 实例
            cox_analyzer: CoxPHAnalyzer 实例（可选）
            records: 偏差记录列表（用于获取时间范围）
            output_filename: 输出文件名（可选，默认使用配置中的文件名）

        Returns:
            生成的 HTML 文件路径
        """
        if output_filename is None:
            output_filename = self.config.output.html_report_name

        output_path = Path(self.output_dir) / output_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 获取数据时间范围
        time_range = self._get_time_range(records)

        # 获取摘要统计
        summary = self._build_summary(escape_engine, alert_generator)

        # 生成各可视化 HTML
        survival_html = self._generate_survival_section(km_analyzer)
        alert_html = self._generate_alert_section(alert_generator, escape_engine)
        risk_html = self._generate_risk_section(cox_analyzer)

        # 组装完整 HTML
        full_html = self._build_html(
            time_range=time_range,
            summary=summary,
            survival_html=survival_html,
            alert_html=alert_html,
            risk_html=risk_html,
        )

        # 写入文件
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full_html)

        return str(output_path)

    def _get_time_range(self, records: Optional[List[Any]]) -> Dict[str, str]:
        """
        获取数据时间范围

        Args:
            records: 偏差记录列表

        Returns:
            包含 start_date 和 end_date 的字典
        """
        if not records:
            return {"start_date": "未知", "end_date": "未知"}

        try:
            from datetime import datetime

            event_times = []
            for r in records:
                if hasattr(r, "event_time") and r.event_time:
                    if isinstance(r.event_time, datetime):
                        event_times.append(r.event_time)
                    elif isinstance(r.event_time, str):
                        event_times.append(datetime.fromisoformat(r.event_time.replace("Z", "+00:00")))

            if not event_times:
                return {"start_date": "未知", "end_date": "未知"}

            start_date = min(event_times)
            end_date = max(event_times)

            return {
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
            }
        except Exception:
            return {"start_date": "未知", "end_date": "未知"}

    def _build_summary(
        self,
        escape_engine: Any,
        alert_generator: Any,
    ) -> Dict[str, Any]:
        """
        构建摘要统计

        Args:
            escape_engine: EscapeVelocityEngine 实例
            alert_generator: AlertGenerator 实例

        Returns:
            摘要统计字典
        """
        try:
            # 获取逃逸速度结果统计
            all_results = escape_engine.get_all_results() if escape_engine else {}
            escaped_nodes = escape_engine.get_escaped_nodes() if escape_engine else []

            # 获取告警统计
            alert_summary = alert_generator.get_summary() if alert_generator else None
            total_alerts = alert_summary.total_alerts if alert_summary else 0
            by_level = alert_summary.by_level if alert_summary else {}

            # 高危科室
            high_risk = alert_generator.get_high_risk_departments(top_n=5) if alert_generator else []

            return {
                "total_nodes": len(all_results),
                "escaped_count": len(escaped_nodes),
                "total_alerts": total_alerts,
                "by_level": by_level,
                "high_risk_departments": high_risk,
            }
        except Exception as e:
            return {
                "total_nodes": 0,
                "escaped_count": 0,
                "total_alerts": 0,
                "by_level": {},
                "high_risk_departments": [],
            }

    def _generate_survival_section(self, km_analyzer: Any) -> str:
        """
        生成存活分析 section HTML

        Args:
            km_analyzer: KaplanMeierAnalyzer 实例

        Returns:
            HTML 字符串
        """
        try:
            if km_analyzer is None:
                return self._empty_section("存活分析", "（无存活分析数据）")

            # 获取所有 KM 数据用于可视化
            km_data_list = km_analyzer.get_all_km_data_for_visualization()
            if not km_data_list or all(d is None for d in km_data_list):
                return self._empty_section("存活分析", "（无存活分析数据）")

            # 过滤 None 值
            valid_km_data = [d for d in km_data_list if d is not None]
            if not valid_km_data:
                return self._empty_section("存活分析", "（无存活分析数据）")

            # 使用可视化器生成 HTML
            visualizer = KaplanMeierVisualizer(title="Kaplan-Meier 存活曲线")
            chart_html = visualizer.plot(valid_km_data, show_ci=True, show_median=True)

            # 提取 chart-container 内的内容
            return self._extract_chart_content(chart_html)
        except Exception as e:
            return self._empty_section("存活分析", f"（生成失败: {str(e)}）")

    def _generate_alert_section(
        self,
        alert_generator: Any,
        escape_engine: Any,
    ) -> str:
        """
        生成逃逸速度告警 section HTML

        Args:
            alert_generator: AlertGenerator 实例
            escape_engine: EscapeVelocityEngine 实例

        Returns:
            HTML 字符串
        """
        try:
            if alert_generator is None:
                return self._empty_section("逃逸速度告警", "（无告警数据）")

            alerts = alert_generator.get_all_alerts()
            if not alerts:
                return self._empty_section("逃逸速度告警", "（无告警事件）")

            # 使用热力图可视化器
            heatmap_viz = AlertHeatmapVisualizer(title="科室告警热力图")
            heatmap_html = heatmap_viz.plot(alerts, time_unit="day")
            heatmap_content = self._extract_chart_content(heatmap_html)

            # 生成告警列表 HTML
            alert_list_html = self._generate_alert_list(alerts)

            return f"""
            <div class="section-content">
                <div class="chart-wrapper">
                    {heatmap_content}
                </div>
                <div class="alert-list-wrapper">
                    <h3>告警事件清单</h3>
                    {alert_list_html}
                </div>
            </div>
            """
        except Exception as e:
            return self._empty_section("逃逸速度告警", f"（生成失败: {str(e)}）")

    def _generate_risk_section(self, cox_analyzer: Any) -> str:
        """
        生成风险因素分析 section HTML

        Args:
            cox_analyzer: CoxPHAnalyzer 实例

        Returns:
            HTML 字符串
        """
        try:
            if cox_analyzer is None:
                return self._empty_section("风险因素分析", "（无 Cox 回归分析数据）")

            # 获取森林图数据
            forest_data = cox_analyzer.get_forest_plot_data()
            if not forest_data:
                return self._empty_section("风险因素分析", "（无显著风险因素）")

            # 使用可视化器生成 HTML
            viz = HazardRatioVisualizer(title="Cox 回归风险比森林图")
            chart_html = viz.plot(forest_data, show_pvalue=True, log_scale=True)
            chart_content = self._extract_chart_content(chart_html)

            # 生成解释说明
            interpretation = cox_analyzer.to_dict()
            sig_factors = interpretation.get("significant_factors", [])

            sig_html = ""
            if sig_factors:
                sig_html = f"""
                <div class="sig-factors">
                    <h4>显著风险因素 (p &lt; 0.05)</h4>
                    <ul>
                        {"".join(f"<li>{f}</li>" for f in sig_factors)}
                    </ul>
                </div>
                """

            return f"""
            <div class="section-content">
                <div class="chart-wrapper">
                    {chart_content}
                </div>
                {sig_html}
            </div>
            """
        except Exception as e:
            return self._empty_section("风险因素分析", f"（生成失败: {str(e)}）")

    def _generate_alert_list(self, alerts: List[Any]) -> str:
        """
        生成告警事件列表 HTML

        Args:
            alerts: AlertEvent 列表

        Returns:
            HTML 字符串
        """
        # 按告警级别分组
        by_level: Dict[str, List] = {
            "red": [],
            "orange": [],
            "yellow": [],
        }

        for alert in alerts:
            level = alert.level if hasattr(alert, "level") else "unknown"
            if level in by_level:
                by_level[level].append(alert)

        # 生成每组的 HTML
        level_names = {"red": "红色告警", "orange": "橙色告警", "yellow": "黄色告警"}
        level_colors = {"red": "#dc2626", "orange": "#ea580c", "yellow": "#ca8a04"}

        list_items = []
        for level in ["red", "orange", "yellow"]:
            alerts_in_level = by_level.get(level, [])
            if not alerts_in_level:
                continue

            color = level_colors[level]
            name = level_names[level]

            items_html = ""
            for alert in alerts_in_level[:10]:  # 最多显示 10 个
                msg = alert.message if hasattr(alert, "message") else ""
                dept = alert.dept if hasattr(alert, "dept") else ""
                node_id = alert.node_id if hasattr(alert, "node_id") else ""
                velocity = alert.velocity if hasattr(alert, "velocity") else 0

                items_html += f"""
                <li class="alert-item" style="border-left: 3px solid {color};">
                    <div class="alert-header">
                        <span class="alert-level" style="color: {color};">{name}</span>
                        <span class="alert-dept">{dept}</span>
                    </div>
                    <div class="alert-body">
                        <div>节点: {node_id}</div>
                        <div>逃逸速度: {velocity:.4f}/天</div>
                        <div class="alert-message">{msg}</div>
                    </div>
                </li>
                """

            if len(alerts_in_level) > 10:
                items_html += f"<li class=\"alert-more\">... 还有 {len(alerts_in_level) - 10} 条告警</li>"

            list_items.append(f"<ul class=\"alert-level-group\">{items_html}</ul>")

        return "".join(list_items) if list_items else "<p>无告警事件</p>"

    def _empty_section(self, title: str, message: str) -> str:
        """
        生成空 section HTML

        Args:
            title: section 标题
            message: 提示消息

        Returns:
            HTML 字符串
        """
        return f"""
        <div class="section">
            <h2 class="section-title">{title}</h2>
            <div class="section-content empty">
                <p class="empty-message">{message}</p>
            </div>
        </div>
        """

    def _extract_chart_content(self, full_html: str) -> str:
        """
        从完整 HTML 中提取图表内容

        Args:
            full_html: 包含完整 HTML 页面的字符串

        Returns:
            chart-container 内的内容
        """
        try:
            # 简单提取 chart-container 内容
            import re

            match = re.search(r'<div class="chart-container">(.*?)</div>\s*</body>', full_html, re.DOTALL)
            if match:
                return match.group(0)
            return full_html
        except Exception:
            return full_html

    def _build_html(
        self,
        time_range: Dict[str, str],
        summary: Dict[str, Any],
        survival_html: str,
        alert_html: str,
        risk_html: str,
    ) -> str:
        """
        组装完整 HTML 页面

        Args:
            time_range: 数据时间范围
            summary: 摘要统计
            survival_html: 存活分析 HTML
            alert_html: 告警分析 HTML
            risk_html: 风险因素 HTML

        Returns:
            完整 HTML 字符串
        """
        # 构建告警级别颜色
        level_counts = summary.get("by_level", {})
        red_count = level_counts.get("red", 0)
        orange_count = level_counts.get("orange", 0)
        yellow_count = level_counts.get("yellow", 0)

        # 构建高危科室 HTML
        high_risk = summary.get("high_risk_departments", [])
        high_risk_html = ""
        if high_risk:
            items = "".join(
                f"<li><span class=\"dept-name\">{dept}</span> <span class=\"dept-count\">{count} 条告警</span></li>"
                for dept, count in high_risk[:5]
            )
            high_risk_html = f"<ul class=\"high-risk-list\">{items}</ul>"
        else:
            high_risk_html = "<p>无高危科室</p>"

        # 告警级别 badge
        alert_badges = ""
        if red_count > 0:
            alert_badges += f'<span class="badge badge-red">{red_count} 红色</span>'
        if orange_count > 0:
            alert_badges += f'<span class="badge badge-orange">{orange_count} 橙色</span>'
        if yellow_count > 0:
            alert_badges += f'<span class="badge badge-yellow">{yellow_count} 黄色</span>'
        if not alert_badges:
            alert_badges = '<span class="badge badge-green">无告警</span>'

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <style>
        /* ===== 基础样式 ===== */
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: #f5f7fa;
            color: #333;
            line-height: 1.6;
            font-size: 14px;
        }}

        /* ===== 封面 ===== */
        .cover {{
            background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
            color: white;
            padding: 60px 40px;
            text-align: center;
            min-height: 300px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
        }}
        .cover-title {{
            font-size: 36px;
            font-weight: 700;
            margin-bottom: 20px;
            text-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }}
        .cover-subtitle {{
            font-size: 18px;
            opacity: 0.9;
            margin-bottom: 30px;
        }}
        .cover-meta {{
            display: flex;
            gap: 30px;
            flex-wrap: wrap;
            justify-content: center;
            margin-bottom: 30px;
        }}
        .cover-meta-item {{
            background: rgba(255,255,255,0.15);
            padding: 10px 20px;
            border-radius: 8px;
            backdrop-filter: blur(10px);
        }}
        .cover-meta-label {{
            font-size: 12px;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .cover-meta-value {{
            font-size: 18px;
            font-weight: 600;
        }}

        /* ===== 摘要卡片 ===== */
        .summary-section {{
            background: white;
            margin: -40px 40px 30px 40px;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            padding: 30px;
            position: relative;
            z-index: 10;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }}
        .summary-card {{
            text-align: center;
            padding: 15px;
            border-radius: 8px;
            background: #f8f9fa;
        }}
        .summary-card-value {{
            font-size: 32px;
            font-weight: 700;
            color: #1e3a5f;
        }}
        .summary-card-label {{
            font-size: 13px;
            color: #666;
            margin-top: 5px;
        }}
        .alert-badges {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            justify-content: center;
            margin-top: 10px;
        }}
        .badge {{
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
        }}
        .badge-red {{ background: #fee2e2; color: #dc2626; }}
        .badge-orange {{ background: #ffedd5; color: #ea580c; }}
        .badge-yellow {{ background: #fef9c3; color: #ca8a04; }}
        .badge-green {{ background: #dcfce7; color: #16a34a; }}

        /* ===== 内容区域 ===== */
        .content {{
            padding: 0 40px 60px 40px;
            max-width: 1400px;
            margin: 0 auto;
        }}

        /* ===== 分节 ===== */
        .section {{
            background: white;
            border-radius: 12px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.06);
            margin-bottom: 30px;
            overflow: hidden;
        }}
        .section-title {{
            font-size: 20px;
            font-weight: 600;
            color: #1e3a5f;
            padding: 20px 30px;
            border-bottom: 1px solid #eee;
            background: #fafbfc;
        }}
        .section-content {{
            padding: 30px;
        }}
        .section-content.empty {{
            text-align: center;
            padding: 60px 30px;
            color: #999;
        }}
        .empty-message {{
            font-size: 16px;
        }}

        /* ===== 图表容器 ===== */
        .chart-wrapper {{
            margin-bottom: 30px;
        }}
        .alert-list-wrapper h3 {{
            font-size: 16px;
            color: #333;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 1px solid #eee;
        }}

        /* ===== 告警列表 ===== */
        .alert-level-group {{
            list-style: none;
            margin-bottom: 20px;
        }}
        .alert-item {{
            background: #f8f9fa;
            padding: 12px 15px;
            margin-bottom: 8px;
            border-radius: 6px;
            list-style: none;
        }}
        .alert-header {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .alert-level {{
            font-weight: 600;
            font-size: 13px;
        }}
        .alert-dept {{
            color: #666;
            font-size: 13px;
        }}
        .alert-body {{
            font-size: 13px;
            color: #555;
        }}
        .alert-body > div {{
            margin-bottom: 3px;
        }}
        .alert-message {{
            color: #666;
            font-style: italic;
            margin-top: 5px;
        }}
        .alert-more {{
            color: #999;
            font-style: italic;
            padding: 5px 0;
            list-style: none;
        }}

        /* ===== 显著风险因素 ===== */
        .sig-factors {{
            background: #f0f9ff;
            border: 1px solid #bae6fd;
            border-radius: 8px;
            padding: 15px 20px;
            margin-top: 20px;
        }}
        .sig-factors h4 {{
            color: #0369a1;
            font-size: 14px;
            margin-bottom: 10px;
        }}
        .sig-factors ul {{
            list-style: disc;
            padding-left: 20px;
            color: #333;
        }}
        .sig-factors li {{
            margin-bottom: 5px;
        }}

        /* ===== 高危科室 ===== */
        .high-risk-list {{
            list-style: none;
        }}
        .high-risk-list li {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #eee;
        }}
        .high-risk-list li:last-child {{
            border-bottom: none;
        }}
        .dept-name {{
            font-weight: 500;
        }}
        .dept-count {{
            color: #dc2626;
        }}

        /* ===== 页脚 ===== */
        .footer {{
            text-align: center;
            padding: 30px;
            color: #999;
            font-size: 12px;
            border-top: 1px solid #eee;
            background: #fafbfc;
        }}

        /* ===== 打印友好 ===== */
        @media print {{
            body {{ background: white; }}
            .cover {{
                background: #1e3a5f !important;
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
                min-height: auto;
                padding: 30px;
            }}
            .summary-section {{
                margin: -20px 0 20px 0;
                box-shadow: none;
                border: 1px solid #ddd;
            }}
            .section {{
                box-shadow: none;
                border: 1px solid #ddd;
                page-break-inside: avoid;
            }}
            .badge {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
        }}

        /* ===== 响应式 ===== */
        @media (max-width: 768px) {{
            .cover {{ padding: 40px 20px; }}
            .cover-title {{ font-size: 24px; }}
            .summary-section {{ margin: -20px 20px 20px 20px; padding: 20px; }}
            .content {{ padding: 0 20px 40px 20px; }}
            .section-content {{ padding: 20px; }}
            .cover-meta {{ flex-direction: column; gap: 15px; }}
        }}
    </style>
</head>
<body>
    <!-- 封面 -->
    <div class="cover">
        <h1 class="cover-title">{self.title}</h1>
        <p class="cover-subtitle">基于 Kaplan-Meier 生存分析和 Cox 比例风险回归的临床路径逃逸速度预警</p>
        <div class="cover-meta">
            <div class="cover-meta-item">
                <div class="cover-meta-label">数据起始日期</div>
                <div class="cover-meta-value">{time_range.get('start_date', '未知')}</div>
            </div>
            <div class="cover-meta-item">
                <div class="cover-meta-label">数据截止日期</div>
                <div class="cover-meta-value">{time_range.get('end_date', '未知')}</div>
            </div>
            <div class="cover-meta-item">
                <div class="cover-meta-label">生成时间</div>
                <div class="cover-meta-value">{datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
            </div>
        </div>
    </div>

    <!-- 摘要统计 -->
    <div class="summary-section">
        <div class="summary-grid">
            <div class="summary-card">
                <div class="summary-card-value">{summary.get('total_nodes', 0)}</div>
                <div class="summary-card-label">分析节点总数</div>
            </div>
            <div class="summary-card">
                <div class="summary-card-value">{summary.get('escaped_count', 0)}</div>
                <div class="summary-card-label">已逃逸节点数</div>
            </div>
            <div class="summary-card">
                <div class="summary-card-value">{summary.get('total_alerts', 0)}</div>
                <div class="summary-card-label">告警事件总数</div>
                <div class="alert-badges">{alert_badges}</div>
            </div>
        </div>
        <div style="margin-top: 25px;">
            <h4 style="font-size: 14px; color: #333; margin-bottom: 10px;">高危科室排名 (Top 5)</h4>
            {high_risk_html}
        </div>
    </div>

    <!-- 内容区域 -->
    <div class="content">
        <!-- 存活分析 Section -->
        <div class="section">
            <h2 class="section-title">存活曲线分析</h2>
            <div class="section-content">
                <div class="chart-wrapper">
                    {survival_html if survival_html else self._empty_section('', '(无存活分析数据)')}
                </div>
            </div>
        </div>

        <!-- 逃逸速度告警 Section -->
        <div class="section">
            <h2 class="section-title">逃逸速度告警</h2>
            {alert_html if alert_html else self._empty_section('', '(无告警数据)')}
        </div>

        <!-- 风险因素分析 Section -->
        <div class="section">
            <h2 class="section-title">风险因素分析</h2>
            {risk_html if risk_html else self._empty_section('', '(无 Cox 回归数据)')}
        </div>
    </div>

    <!-- 页脚 -->
    <div class="footer">
        <p>本报告由 <strong>临床路径逃逸速度预警器</strong> 自动生成</p>
        <p>基于 Kaplan-Meier 存活曲线分析和 Cox 比例风险回归模型</p>
    </div>
</body>
</html>"""
        return html


def generate_html_report(
    km_analyzer: Any,
    escape_engine: Any,
    alert_generator: Any,
    config: Optional[DetectionConfig] = None,
    cox_analyzer: Optional[Any] = None,
    records: Optional[List[Any]] = None,
    output_dir: str = "output",
) -> str:
    """
    便捷函数：生成 HTML 报告

    Args:
        km_analyzer: KaplanMeierAnalyzer 实例
        escape_engine: EscapeVelocityEngine 实例
        alert_generator: AlertGenerator 实例
        config: 检测配置
        cox_analyzer: CoxPHAnalyzer 实例（可选）
        records: 偏差记录列表（用于获取时间范围）
        output_dir: 输出目录

    Returns:
        生成的 HTML 文件路径
    """
    generator = HTMLReportGenerator(config=config, output_dir=output_dir)
    return generator.generate(
        km_analyzer=km_analyzer,
        escape_engine=escape_engine,
        alert_generator=alert_generator,
        cox_analyzer=cox_analyzer,
        records=records,
    )