"""Resource bounds for the captured A100 BF16 causal Prefill Attention."""

from dataclasses import dataclass
from math import ceil, isfinite

from .model import D, HEADS, HW, KV_HEADS, rolling


TILE = 128


def work(tokens, past=0):
    tiles = ceil(tokens / TILE)
    panels = [ceil((past + min(tokens, tile*TILE))/TILE) for tile in range(1, tiles + 1)]
    panel_reads = HEADS * sum(panels) * TILE * D * 4
    query = tokens * HEADS * D * 2
    kv = (past + tokens) * KV_HEADS * D * 4
    return tiles, panel_reads, query, kv


@dataclass(frozen=True)
class PrefillAttention:
    cta_fixed_ns: float
    panel_ns: float
    l2_panel_ratio: float
    l2_query_ratio: float
    l2_pressure_ratio: float
    l2_kv_share: float
    hbm_first_read_ratio: float
    hbm_reread_ratio: float
    hbm_output_ratio: float
    hbm_panel_write_ratio: float

    def __post_init__(self):
        if (any(not isfinite(value) or value < 0 for value in vars(self).values())
                or not self.panel_ns or not 0 < self.l2_kv_share <= 1):
            raise ValueError("Invalid captured Prefill Attention service parameters")

    def service(self, node, tokens, past):
        tiles, panel_reads, query, kv = work(tokens, past)
        if (past < 0 or node["kernel"] != "_fwd_kernel" or node["grid"] != [1, HEADS, tiles]
                or node["block"] != [256, 1, 1] or node["registers"] != 255 or node["smem"] != 65536):
            raise ValueError("Prefill Attention calibration requires the captured A100 launch family")
        # Read traffic rises as causal revisits outgrow the L2 share available to K/V.
        pressure = max(0, 1 - self.l2_kv_share * HW["effective_l2_bytes"] / kv)
        repeated = pressure * panel_reads
        l2 = round(self.l2_panel_ratio * panel_reads + self.l2_query_ratio * query
                   + self.l2_pressure_ratio * repeated)
        dram_read = round(self.hbm_first_read_ratio * (query + kv) + self.hbm_reread_ratio * repeated)
        dram_write = round(self.hbm_output_ratio * query + self.hbm_panel_write_ratio * panel_reads)
        cta = rolling(
            (HEADS, self.cta_fixed_ns + ceil((past + min(tokens, tile*TILE))/TILE) * self.panel_ns)
            for tile in range(1, tiles + 1)
        )
        return max(cta, (l2 + query) / HW["l2_bw"]), l2, dram_read, dram_write
