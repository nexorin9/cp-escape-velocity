"""
临床路径逃逸速度预警器 - CLI 入口模块

本模块提供命令行接口，支持从 CSV 文件加载临床路径偏差记录，
运行生存分析和逃逸速度计算，生成 HTML 告警报告和 CSV 导出。
"""

import sys
from pathlib import Path
from typing import Optional

import click

from .config import DetectionConfig
from .data_loader import DeviationDataLoader
from .survival_analysis import KaplanMeierAnalyzer
from .cox_regression import CoxPHAnalyzer
from .escape_velocity import EscapeVelocityEngine
from .alert_generator import AlertGenerator
from .reports.html_report import HTMLReportGenerator
from .reports.csv_exporter import CSVExporter

# 版本信息
__version__ = "0.1.0"


def print_section(title: str) -> None:
    """打印分节标题"""
    click.echo(f"\n{'=' * 60}")
    click.echo(f"  {title}")
    click.echo('=' * 60)


def print_info(msg: str) -> None:
    """打印信息"""
    click.echo(f"  {msg}")


def print_success(msg: str) -> None:
    """打印成功信息"""
    click.echo(click.style(f"  ✓ {msg}", fg="green"))


def print_warning(msg: str) -> None:
    """打印警告信息"""
    click.echo(click.style(f"  ⚠ {msg}", fg="yellow"))


def print_error(msg: str) -> None:
    """打印错误信息"""
    click.echo(click.style(f"  ✗ {msg}", fg="red"))


@click.command()
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    type=click.Path(exists=True),
    help="临床路径偏差记录 CSV 文件路径（必填）",
)
@click.option(
    "--output-dir",
    "-o",
    "output_dir",
    default="output",
    type=click.Path(),
    help="输出目录，默认为 output/",
)
@click.option(
    "--config",
    "-c",
    "config_path",
    type=click.Path(exists=True),
    help="YAML 配置文件路径（可选）",
)
@click.option(
    "--alert-threshold",
    "-t",
    "alert_threshold",
    type=float,
    help="逃逸速度阈值覆盖（单位时间偏离事件数）",
)
@click.option(
    "--danger-rate",
    "danger_rate",
    type=float,
    help="危险速率覆盖（用于计算动态阈值）",
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["html", "csv", "both"], case_sensitive=False),
    default="both",
    help="输出格式：html（仅 HTML 报告）、csv（仅 CSV 导出）、both（两者都生成），默认为 both",
)
@click.option(
    "--analysis-window",
    "analysis_window_days",
    type=int,
    help="分析时间窗口（天），覆盖配置中的默认值",
)
@click.option(
    "--group-by",
    "group_by",
    type=click.Choice(["both", "node", "dept", "global"], case_sensitive=False),
    default="both",
    help="分组策略：both（按节点+科室）、node（仅按节点）、dept（仅按科室）、global（全局），默认为 both",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="显示详细输出",
)
@click.version_option(version=__version__, prog_name="cp-escape-velocity")
def cli(
    input_path: str,
    output_dir: str,
    config_path: Optional[str],
    alert_threshold: Optional[float],
    danger_rate: Optional[float],
    output_format: str,
    analysis_window_days: Optional[int],
    group_by: str,
    verbose: bool,
) -> None:
    """
    临床路径逃逸速度预警器

    用生存分析方法建模每个科室/病种的临床路径偏离存活曲线，
    计算动态逃逸速度阈值，超过即触发分级告警（黄/橙/红），
    输出路径风险热力图和 Kaplan-Meier 存活曲线 HTML 可视化报告。

    示例：

        cp-escape-velocity --input data/deviation_records.csv

        cp-escape-velocity -i data/deviation_records.csv -o output/

        cp-escape-velocity -i data/deviation_records.csv -c config.yaml -f html
    """
    # 构建分组策略参数
    group_by_node = group_by in ("both", "node")
    group_by_dept = group_by in ("both", "dept")

    try:
        # Step 1: 加载配置
        print_section("加载配置")
        if config_path:
            config = DetectionConfig.from_yaml(config_path)
            print_info(f"从配置文件加载: {config_path}")
        else:
            config = DetectionConfig.default()
            print_info("使用默认配置")

        # CLI 参数覆盖配置
        config = config.with_overrides(
            escape_velocity=alert_threshold,
            danger_rate=danger_rate,
            analysis_window_days=analysis_window_days,
            output_dir=output_dir,
        )
        if alert_threshold is not None:
            print_info(f"告警阈值已覆盖: {alert_threshold}")
        if danger_rate is not None:
            print_info(f"危险速率已覆盖: {danger_rate}")
        if analysis_window_days is not None:
            print_info(f"分析窗口期已覆盖: {analysis_window_days} 天")
        print_success("配置加载完成")

        # Step 2: 加载数据
        print_section("加载偏差记录")
        loader = DeviationDataLoader(
            validate_required_fields=config.data_validation.validate_required_fields,
            validate_time_format=config.data_validation.validate_time_format,
            validate_deviation_whitelist=config.data_validation.validate_deviation_whitelist,
            allowed_deviation_types=config.data_validation.allowed_deviation_types,
        )
        loader.load_csv(input_path)
        records = loader.get_records()
        print_info(f"数据文件: {input_path}")
        print_info(f"加载记录数: {len(records)}")

        # 显示数据概览
        summary = loader.describe()
        if summary:
            print_info(f"唯一患者数: {summary.unique_patients}")
            print_info(f"覆盖科室数: {summary.unique_departments}")
            print_info(f"覆盖节点数: {summary.unique_nodes}")
            if summary.date_range:
                print_info(f"数据时间范围: {summary.date_range}")
        print_success("数据加载完成")

        # Step 3: Kaplan-Meier 存活曲线分析
        print_section("Kaplan-Meier 存活曲线分析")
        km_analyzer = KaplanMeierAnalyzer(config=config)
        km_results = km_analyzer.fit(
            records,
            group_by_node=group_by_node,
            group_by_dept=group_by_dept,
        )
        print_info(f"分析分组数: {len(km_results)}")
        median_times = km_analyzer.get_all_median_survival_times()
        valid_medians = [t for t in median_times.values() if t is not None and t > 0]
        if valid_medians:
            avg_median = sum(valid_medians) / len(valid_medians)
            print_info(f"中位存活时间均值: {avg_median:.2f} 天")
        print_success("Kaplan-Meier 分析完成")

        # Step 4: Cox 比例风险回归分析
        print_section("Cox 比例风险回归分析")
        cox_analyzer = CoxPHAnalyzer(config=config)
        try:
            cox_results = cox_analyzer.fit(records)
            hazard_ratios = cox_analyzer.get_hazard_ratios()
            if hazard_ratios:
                print_info(f"风险因素数量: {len(hazard_ratios)}")
            significant = cox_analyzer.get_significant_factors()
            if significant:
                print_info(f"显著风险因素 (p<0.05): {len(significant)}")
                if verbose:
                    for factor in significant[:5]:
                        print_info(f"  - {factor}")
            print_success("Cox 回归分析完成")
        except Exception as e:
            print_warning(f"Cox 回归分析失败: {e}")
            cox_analyzer = None

        # Step 5: 逃逸速度计算
        print_section("逃逸速度计算")
        escape_engine = EscapeVelocityEngine(config=config)
        velocity_results = escape_engine.analyze(
            records,
            km_analyzer=km_analyzer,
            group_by_node=group_by_node,
            group_by_dept=group_by_dept,
        )
        print_info(f"分析节点数: {len(velocity_results)}")

        # 统计各级别告警数量
        level_counts = {
            "green": len(escape_engine.get_alerts_by_level("green")),
            "yellow": len(escape_engine.get_alerts_by_level("yellow")),
            "orange": len(escape_engine.get_alerts_by_level("orange")),
            "red": len(escape_engine.get_alerts_by_level("red")),
        }
        print_info(f"告警分布: 绿色 {level_counts['green']}, 黄色 {level_counts['yellow']}, 橙色 {level_counts['orange']}, 红色 {level_counts['red']}")

        escaped_nodes = escape_engine.get_escaped_nodes()
        print_info(f"已逃逸节点数: {len(escaped_nodes)}")
        print_success("逃逸速度计算完成")

        # Step 6: 生成告警事件
        print_section("告警事件生成")
        alert_generator = AlertGenerator()
        alerts = alert_generator.generate(velocity_results, include_escaped_only=False)
        print_info(f"生成告警事件数: {len(alerts)}")

        if alerts:
            summary = alert_generator.get_summary()
            print_info(f"告警摘要:")
            print_info(f"  - 红色告警: {summary.by_level.get('red', 0)}")
            print_info(f"  - 橙色告警: {summary.by_level.get('orange', 0)}")
            print_info(f"  - 黄色告警: {summary.by_level.get('yellow', 0)}")

            high_risk = alert_generator.get_high_risk_departments(top_n=3)
            if high_risk:
                print_info("高危科室 Top 3:")
                for dept, count in high_risk:
                    print_info(f"  - {dept}: {count} 条告警")
        print_success("告警事件生成完成")

        # Step 7: 生成输出
        print_section("生成输出报告")

        # 确保输出目录存在
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 生成 HTML 报告
        if output_format in ("html", "both"):
            print_info("生成 HTML 告警报告...")
            html_generator = HTMLReportGenerator(
                config=config,
                output_dir=output_dir,
            )
            html_file = html_generator.generate(
                km_analyzer=km_analyzer,
                escape_engine=escape_engine,
                alert_generator=alert_generator,
                cox_analyzer=cox_analyzer,
                records=records,
            )
            print_success(f"HTML 报告已生成: {html_file}")

        # 生成 CSV 导出
        if output_format in ("csv", "both"):
            print_info("导出 CSV 数据...")
            csv_exporter = CSVExporter(output_dir=output_dir)

            alerts_file = csv_exporter.export_alerts(alerts)
            print_success(f"告警事件已导出: {alerts_file}")

            velocity_file = csv_exporter.export_velocity(velocity_results)
            print_success(f"逃逸速度数据已导出: {velocity_file}")

            survival_file = csv_exporter.export_survival(km_results)
            print_success(f"存活曲线数据已导出: {survival_file}")

        # 完成
        print_section("分析完成")
        print_success(f"所有输出已保存到: {output_dir}")
        click.echo(f"\n使用 --verbose 查看更多详情，或查看 {output_dir} 目录下的输出文件。")

    except FileNotFoundError as e:
        print_error(f"文件未找到: {e}")
        sys.exit(1)
    except ValueError as e:
        print_error(f"数据错误: {e}")
        sys.exit(1)
    except Exception as e:
        print_error(f"执行失败: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    cli()
