from dataclasses import fields

from one_dragon.base.operation.application.application_config import ApplicationConfig

from .const import APP_ID
from .strategy import Limits


class AuctionConfig(ApplicationConfig):
    def __init__(self, instance_idx: int, group_id: str):
        super().__init__(APP_ID, instance_idx, group_id)

    @property
    def continuous(self) -> bool:
        return self.get('continuous', False) is True

    @property
    def match_count(self) -> int:
        count = self.get('match_count', 1)
        return count if type(count) is int and 1 <= count <= 99 else 1

    @property
    def convert_collectibles(self) -> bool:
        return self.get('convert_collectibles', False) is True

    @property
    def auto_actions(self) -> bool:
        return self.limits.auto_actions

    @property
    def clue_budget(self) -> int:
        return self.limits.clue_budget

    @property
    def bid_limit(self) -> int:
        return self.limits.bid_limit

    @property
    def profit(self) -> int:
        return self.limits.profit

    @property
    def show_hud(self) -> bool:
        return self.limits.show_hud

    @property
    def auto_snipe(self) -> bool:
        return self.limits.auto_snipe

    @property
    def limits(self) -> Limits:
        defaults = Limits()
        values = {}
        for item in fields(defaults):
            default = getattr(defaults, item.name)
            value = self.get(item.name, default)
            if type(value) is not type(default) or not 0 <= value <= 100_000_000:
                raise ValueError(f'无效的拍卖设置 {item.name}')
            values[item.name] = value
        return Limits(**values)
