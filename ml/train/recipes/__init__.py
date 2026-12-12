"""【ml/train/recipes/ 配方层】
集中导出配方类型、解析器、起始配置和快照写入入口。
训练前从文件或对象取得配方，TrainingRun 启动时保存实际使用的配置。
"""

from .schema import Recipe, load_recipe, parse_recipe, starter
from .snapshot import write_snapshot

__all__ = ["Recipe", "parse_recipe", "load_recipe", "starter", "write_snapshot"]
