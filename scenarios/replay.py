"""Protocol shared between the migrated request generators and the device worker."""

from dataclasses import dataclass, field
from itertools import chain

from common import BUILD, execute, read_csv

PAGE = 4096
MIB = 1 << 20
FS_PER_NS = 10**6
FS_PER_MS = 10**12


@dataclass
class Plan:
    tier: str
    mapped: int
    local: int
    reserved: int
    replica: int
    lhb: int = 32 * MIB
    hbm_capacity: int = 80_000_000_000
    hbm_gbps: int = 1766
    object_bytes: int = 0
    max_kib: int = 128
    rx_prime: bool = True
    legacy_ports: bool = False
    stream_remote: bool = False
    jobs: list = field(default_factory=list)

    def add(self, op, payload, deps=(), at=0):
        idx = len(self.jobs)
        args = [payload] if isinstance(payload, int) else payload
        deps = tuple(dict.fromkeys(deps))
        self.jobs.append((op, at, len(deps), *deps, *args))
        return idx

    def spans(self, op, segments, deps=()):
        return self.add(op, [len(segments), *chain.from_iterable(segments)], deps)

    def serialize(self):
        hbf = self.tier in ("direct", "staged")
        credits = {"ddr": 64, "ssd": 512}.get(self.tier, 32 if self.legacy_ports else 4096)
        rows = [("HBF_REPLAY_V1", self.tier, self.mapped, self.object_bytes, self.hbm_capacity,
                 self.local, self.reserved, self.replica, self.lhb, credits, self.max_kib * 1024,
                 int(self.rx_prime), int(self.stream_remote)),
                (self.hbm_gbps, 191 * FS_PER_NS, 0),
                (512, 0, 0),  # LHB port, as in the dev native replay.
                (1280, 10 * FS_PER_NS, 128) if self.legacy_ports else (0, 0, 0),
                (512, 0, 16) if self.legacy_ports else (3072, 4 * FS_PER_NS, 0),
                (128, 20 * FS_PER_NS, 8) if hbf and self.legacy_ports else (0, 0, 0)]
        if self.tier == "ddr":
            rows += [(256 << 30,), (76.8, 50 * FS_PER_NS, 0), (16, FS_PER_NS, 0), (0,)]
        elif self.tier == "ssd":
            rows += [(4096 << 30,), (14, 80_500 * FS_PER_NS, 0), (16, 250 * FS_PER_NS, 0),
                     (20 * FS_PER_NS,)]
        return "".join(" ".join(map(str, row)) + "\n" for row in [*rows, (len(self.jobs),), *self.jobs])

    def run(self, folder):
        folder.mkdir(parents=True)
        plan, groups, totals = [folder / name for name in ("plan.txt", "jobs.csv", "counters.csv")]
        plan.write_text(self.serialize())
        worker = BUILD / "hbf_scenario_replay"
        record = execute(folder, [worker, plan, groups, totals], inputs=(worker, plan), outputs=(groups, totals))
        counters, = read_csv(totals)
        parsed = [{key: value if key == "op" else int(value) for key, value in row.items()}
                  for row in read_csv(groups)]
        return parsed, {key: int(value) for key, value in counters.items()}, record
