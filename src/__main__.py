"""
临床路径逃逸速度预警器 - 包入口模块

支持 python -m src 运行 CLI
"""

from .cli import cli

if __name__ == "__main__":
    cli()
