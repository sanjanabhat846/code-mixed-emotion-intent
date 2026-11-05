"""Environment and Directory Verification Script.

Ensures that the directory hierarchy, configuration files, and Python runtime
meet the project specifications.
"""

from __future__ import annotations

import sys
from pathlib import Path
import yaml
from rich.console import Console
from rich.table import Table

console = Console()


def verify_environment(project_root: Path) -> bool:
    console.print("[bold blue]=== Indian Code-Mixed NLP: Environment Verification ===[/bold blue]")

    # 1. Python version check
    py_version = sys.version_info
    console.print(f"Python Version: {py_version.major}.{py_version.minor}.{py_version.micro}")
    if py_version.major < 3 or (py_version.major == 3 and py_version.minor < 10):
        console.print("[bold red]ERROR: Python 3.10+ required.[/bold red]")
        return False

    # 2. Key Directories Check
    required_dirs = [
        "data/raw/kannada_english",
        "data/raw/hindi_english",
        "data/interim",
        "data/annotated",
        "data/processed",
        "data/splits",
        "data/external",
        "configs",
        "annotation",
        "preprocessing",
        "data_collection",
        "data_validation",
        "scripts",
        "tests",
        "docs",
        "reports",
        "logs",
    ]

    table = Table(title="Directory Structure Status")
    table.add_column("Directory Path", style="cyan")
    table.add_column("Status", style="green")

    all_dirs_ok = True
    for d in required_dirs:
        dir_path = project_root / d
        if dir_path.exists():
            table.add_row(d, "[green]EXISTS[/green]")
        else:
            table.add_row(d, "[yellow]CREATED[/yellow]")
            dir_path.mkdir(parents=True, exist_ok=True)

    console.print(table)

    # 3. Configuration Files Check
    config_files = [
        "configs/project_config.yaml",
        "configs/data_config.yaml",
        "configs/label_config.yaml",
        "annotation/annotation_schema.json",
    ]

    config_table = Table(title="Configuration Files Status")
    config_table.add_column("Configuration File", style="cyan")
    config_table.add_column("Status", style="green")

    all_configs_ok = True
    for cf in config_files:
        p = project_root / cf
        if p.exists():
            config_table.add_row(cf, "[green]FOUND[/green]")
        else:
            config_table.add_row(cf, "[red]MISSING[/red]")
            all_configs_ok = False

    console.print(config_table)

    if all_dirs_ok and all_configs_ok:
        console.print("[bold green]Environment initialization and verification passed successfully![/bold green]")
        return True
    return False


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    success = verify_environment(root)
    sys.exit(0 if success else 1)
