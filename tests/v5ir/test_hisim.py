"""Exercise scheduler state transitions without importing SGLang or touching a GPU."""
from tempfile import TemporaryDirectory
import json
import unittest

from v5ir.hisim import FS, SingleRequest


class Batch:
    def __init__(self, m, seen, size=1):
        self.meta = [[m, seen]]
        self.batch_size = size

    def request_info(self):
        return self.meta


class Device:
    def __init__(self):
        self.calls = []
        self.time = 0
        self.exits = []
        self.delta = 1234567890123

    def __enter__(self):
        return self

    def __exit__(self, typ, value, tb):
        self.exits.append(typ)

    def forward(self, ids, *, kv_slots):
        i = len(self.calls)
        self.calls.append((ids, kv_slots))
        start = self.time
        self.time += self.delta + i
        return dict(step=i, phase="decode" if i else "prefill", context=512+i,
                    start_fs=start, end_fs=self.time, drained_fs=self.time,
                    hbf_read_B=8192, hbf_submitted=2, operations=1, plan_sha256="sample")


class Bridge(unittest.TestCase):
    def make(self, output_ids=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        q = SingleRequest(dict(tokens=512, layers=2, decode_steps=2, output_ids=output_ids), tmp.name)
        self.addCleanup(q.stack.close)
        self.dev = Device()
        q._open = lambda: q.stack.enter_context(self.dev)
        return q

    def call(self, q, **changes):
        j = q.steps
        phase, m = ("decode", 1) if j else ("prefill", 512)
        fields = dict(batch=Batch(m, 512+j if j else 0),
                      request_ids=("r",), phase=phase, start_s=q.end / FS,
                      kv_slots=(512+j,) if j else tuple(range(1, 513)),
                      request_slices=[(phase, m, q.past)], token_ids=((42,) if j else (8,)*512,))
        fields.update(changes)
        return q.predict_step(**fields)

    def test_one_session_and_sparse_rows(self):
        q = self.make([42, 9, 3])
        raw = (514,) + tuple(range(2, 513))
        for j, update in enumerate([dict(kv_slots=raw), {}, dict(kv_slots=(1,), token_ids=((9,),))]):
            dt = self.call(q, **update)
            self.assertEqual(round(dt*FS), self.dev.delta+j)
        q.retire(("r",))
        self.assertEqual([x[1] for x in self.dev.calls], [[513]+list(range(1,512)),[512],[0]])
        self.assertEqual((q.steps, q.past, q.pages), (3, 514, 6))
        self.assertEqual(self.dev.exits, [None])
        rows = [json.loads(x) for x in (q.out/"bindings.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["scheduler_slots"], list(raw))
        self.assertEqual(rows[2]["device_slots"], [0])
        self.assertEqual(rows[1]["input_ids"], [42])
        with self.assertRaises(ValueError):
            q.retire(("r",))
        self.assertEqual(self.dev.exits, [None])

    def test_reject_before_start(self):
        for fields in [dict(batch=Batch(512,0,2)),dict(request_ids=("a","b")),
                       dict(phase="decode"),dict(request_slices=[("prefill",256,0)]),
                       dict(token_ids=((1,),)),dict(kv_slots=tuple(range(512))),
                       dict(kv_slots=(1,)*512),dict(start_s=1e-7),dict(start_s=float("nan"))]:
            with self.subTest(keys=list(fields)):
                q=self.make()
                with self.assertRaises(ValueError):
                    self.call(q, **fields)
                self.assertFalse(self.dev.calls)
                self.assertTrue(q.failed)

    def test_reject_mid_session_and_reap(self):
        for fields in [dict(request_ids=("another",)),dict(request_slices=[("decode",1,510)]),
                       dict(batch=Batch(1,512)),dict(kv_slots=(512,)),dict(kv_slots=(515,)),
                       dict(start_s=0),dict(start_s=2),dict(token_ids=((152000,),)),
                       dict(token_ids=((41,),))]:
            with self.subTest(update=fields):
                q=self.make([42,9,3])
                self.call(q)
                with self.assertRaises(ValueError):
                    self.call(q, **fields)
                self.assertEqual(len(self.dev.calls),1)
                self.assertEqual(self.dev.exits,[ValueError])
                with self.assertRaises(ValueError):
                    self.call(q)

    def test_retire_early_and_worker_error(self):
        q=self.make()
        self.call(q)
        with self.assertRaises(ValueError):
            q.retire(("r",))
        self.assertEqual(self.dev.exits,[ValueError])
        q=self.make()
        def fail(*args, **kwargs):
            raise OSError("worker stopped")
        self.dev.forward=fail
        with self.assertRaises(OSError):
            self.call(q)
        self.assertEqual(self.dev.exits,[OSError])
        self.assertEqual(q.end,0)

    def test_scheduler_shutdown_is_idempotent(self):
        q = self.make()
        self.call(q)
        q.close()
        q.close()
        self.assertTrue(q.failed)
        self.assertFalse(q.retired)
        self.assertEqual(self.dev.exits, [RuntimeError])
        with self.assertRaises(ValueError):
            self.call(q)

    def test_scheduler_capacity(self):
        from v5ir.run_hisim import scheduler_capacity
        for tokens in (512, 1024, 2048):
            for outputs in (1, 2, 3, 16, 32769 - tokens):
                cap = scheduler_capacity(tokens, outputs)
                self.assertLess(tokens, cap - 6)
                self.assertGreaterEqual(cap - tokens - 2, outputs)
        self.assertEqual(scheduler_capacity(512, 3), 2048)
        self.assertEqual(scheduler_capacity(1024, 2), 2048)

    def test_bad_ack_is_fatal(self):
        q=self.make()
        self.dev.time=1000
        with self.assertRaises(ValueError):
            self.call(q)
        self.assertEqual(self.dev.exits,[ValueError])
        self.assertEqual(q.steps,0)


if __name__ == "__main__":
    unittest.main()

