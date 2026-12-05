from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const
from .config import AuctionConfig


class AuctionFactory(ApplicationFactory):
    def __init__(self, ctx):
        super().__init__(const)
        self.ctx = ctx

    def create_config(self, instance_idx, group_id):
        return AuctionConfig(instance_idx, group_id)

    def create_application(self, instance_idx, group_id):
        from .app import AuctionApp

        return AuctionApp(self.ctx, self.get_config(instance_idx, group_id))
