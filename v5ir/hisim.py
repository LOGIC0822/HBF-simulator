"""Single-request hisim boundary. All GPU time and traffic come from DeviceSession."""
import json
import math
from contextlib import ExitStack
from pathlib import Path

from .forward import Forward, VOCAB
from .live import DeviceSession
from .session import ReplayPolicy

FS = 10**15
NO_DEADLINE = (1 << 64) - 1  # src/sim_time.hpp 保留的哨兵值


def check(condition, message):
    if not condition:
        raise ValueError(message)


class SingleRequest:
    """One request per profile. Explicit scheduler slots keep their physical order."""
    def __init__(self, settings, out):
        self.settings = settings
        self.out = Path(out)
        self.tokens = settings["tokens"]
        self.limit = settings["decode_steps"]
        self.layers = settings["layers"]
        self.prefix_ids = settings.get("prefix_ids", [])
        check(isinstance(self.prefix_ids,list) and all(type(x) is int and 0<=x<VOCAB for x in self.prefix_ids),
              "invalid prefix IDs")
        self.prefix = len(self.prefix_ids)
        self.prefix_slots = ()
        check(type(self.tokens) is int and (self.tokens in (512, 1024, 2048) or
              (settings.get("adaptive") and 0<self.tokens<=(32768 if settings.get("chunk_size") else 2048))), "missing prefill capture")
        check(type(self.limit) is int and 0 <= self.limit <= 32768 - self.tokens - self.prefix, "invalid decode budget")
        check(type(self.layers) is int and 1 <= self.layers <= 36, "invalid layer count")
        ids = settings.get("output_ids")
        if ids is not None:
            check(len(ids) == self.limit + 1 and all(type(x) is int and 0 <= x < VOCAB for x in ids),
                  "fixed output stream must include one token per forward")
        self.stack = ExitStack()
        self.device = None
        self.rid = None
        self.end = 0
        self.steps = self.pages = 0
        self.past = self.prefix
        self.used = set()
        self.retired = False
        self.failed = False

    def bind_prefix(self, slots):
        # 单请求独占空池，前缀在逻辑槽 1..P，在线 KV 在 P+1 之后。
        check(not self.prefix_slots and not self.steps and self.prefix>0 and
              tuple(slots)==tuple(range(1,self.prefix+1)), "invalid preloaded prefix slots")
        self.prefix_slots=tuple(slots)

    def _open(self):
        s = self.settings
        model = Forward(s["archive"], s["compiler"], s["plans"], self.tokens, self.layers,
                        self.limit, s["placement"], prefix=self.prefix, profile=s.get("hardware"),
                        capacity=(s["capacity_mib"] << 20) if "capacity_mib" in s else None)
        model.session.policy = ReplayPolicy(stack_layout=s["stack_layout"])
        if s.get("admission"):
            model.session.budget.set_admission(s["admission"])
        return self.stack.enter_context(DeviceSession(
            model, self.out / "device", s["worker"], dirty_ways=s["dirty_ways"]))

    def _validate(self, batch, phase, start_s, request_ids, kv_slots, request_slices, token_ids):
        check(not self.failed and not self.retired and self.steps <= self.limit, "request is closed")
        check(batch.batch_size == 1 and len(request_ids) == 1 and request_ids[0] and
              (self.rid is None or request_ids[0] == self.rid), "expected the same single request")
        expected = "prefill" if self.steps == 0 else "decode"
        m = self.tokens if self.steps == 0 else 1
        check(phase == expected and request_slices and list(request_slices) == [(expected, m, self.past)],
              "invalid phase, chunked prompt or KV history")
        check(batch.request_info() == [[m, self.past + int(self.steps > 0)]],
              "scheduler batch and request slice disagree")
        check(token_ids and len(token_ids) == 1 and len(token_ids[0]) == m and
              all(type(x) is int and 0 <= x < VOCAB for x in token_ids[0]), "invalid scheduler token IDs")
        expected_ids = self.settings.get("output_ids")
        if self.steps and expected_ids is not None:
            check(token_ids[0][0] == expected_ids[self.steps - 1], "decode input differs from previous sampled ID")
        check(len(self.prefix_slots)==self.prefix, "missing scheduler prefix binding")
        # 保留在线槽之间的相对顺序，前缀另有独立的只读对象。
        check(len(kv_slots) == m and all(type(x) is int and self.prefix < x <= self.prefix + self.tokens + self.limit
                                          for x in kv_slots), "KV slot outside the single-request pool")
        check(len(set(kv_slots)) == m and self.used.isdisjoint(kv_slots), "duplicate or live KV slot")
        check(math.isfinite(start_s) and start_s >= 0, "invalid scheduler clock")
        # 首版只支持从零开始的连续设备时间。浮点往返允许一个 ULP，不能吞掉真实间隙。
        check(abs(round(start_s * FS) - self.end) <= max(1, math.ceil(math.ulp(start_s) * FS)),
              "scheduler clock gap or regression")

    def predict_step(self, batch, *, phase, start_s, request_ids, kv_slots, request_slices, token_ids):
        try:
            self._validate(batch, phase, start_s, request_ids, kv_slots, request_slices, token_ids)
            if self.device is None:
                self.device = self._open()
            self.rid = request_ids[0]
            slots = [x - 1 - self.prefix for x in kv_slots]
            if self.settings.get("admission",{}).get("compact"):
                slots=list(range(len(self.used),len(self.used)+len(kv_slots)))
            rec = self.device.forward(token_ids[0], kv_slots=slots)
            check(rec["step"] == self.steps and rec["phase"] == phase and rec["start_fs"] == self.end
                  and rec["end_fs"] == rec["drained_fs"] > self.end
                  and rec["context"] == self.past + len(slots), "device acknowledgement mismatch")
            check(rec["hbf_read_B"] == 4096 * rec["hbf_submitted"], "HBF accounting mismatch")
            entry = dict(request_id=self.rid, phase=phase, step=self.steps, past=self.past,
                         input_ids=token_ids[0], scheduler_slots=kv_slots, device_slots=slots,
                         scheduler_start_s=start_s, **{k: rec[k] for k in (
                             "start_fs", "end_fs", "hbf_submitted", "plan_sha256", "operations")})
            if self.prefix and not self.steps:
                entry.update(prefix_slots=self.prefix_slots, prefix_tokens=self.prefix)
            with (self.out / "bindings.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            duration = rec["end_fs"] - self.end
            self.end = rec["end_fs"]
            self.past += len(slots)
            self.pages += rec["hbf_submitted"]
            self.used.update(kv_slots)
            self.steps += 1
            return duration / FS
        except BaseException as exc:
            self.abort(exc)
            raise

    def abort(self, error):
        self.failed = True
        self.stack.__exit__(type(error), error, error.__traceback__)

    def close(self):
        # 调度器意外退出时销毁未退役的会话，避免把半个请求写成成功结果。
        if not self.failed and not self.retired:
            self.abort(RuntimeError("scheduler stopped before request retirement"))

    def retire(self, requests):
        try:
            check(not self.retired and not self.failed and self.rid is not None and
                  tuple(requests) == (self.rid,) and self.steps == self.limit + 1,
                  "early, duplicate or foreign request retirement")
            self.stack.close()
            self.retired = True
        except BaseException as exc:
            self.abort(exc)
            raise

