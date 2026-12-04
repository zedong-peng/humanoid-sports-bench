"""MuJoCo training spaces for a humanoid strength gym and a shared sports park."""
from gymnasium.envs.registration import register

from .env import SportsPark as parallel_env

register(id="EmbodiedGym-v0", entry_point="sports_bench.gym.env:EmbodiedGym")
register(id="EmbodiedGym-PickupReturn-v0", entry_point="sports_bench.gym.pickup:PickupReturn")
register(id="EmbodiedGym-StrengthStation-v0", entry_point="sports_bench.gym.strength:StrengthStation")

__version__ = "1.0.1"

register(id="EmbodiedGym-MarinePFT-v0", entry_point="sports_bench.gym.pft:MarinePFT")
register(id="EmbodiedGym-NFLCombine-v0", entry_point="sports_bench.gym.nfl:NFLCombine")
register(id="EmbodiedGym-ArmyAFT-v0", entry_point="sports_bench.gym.aft:ArmyAFT")
register(id="EmbodiedGym-NBADraftCombine-v0", entry_point="sports_bench.gym.nba:NBACombine")
