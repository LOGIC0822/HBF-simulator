"""Imported only by the hisim v5 configuration branch."""
from sglang_simulator.time_predictor.base import ScheduledStepPredictor

from .hisim import SingleRequest, check
from .batch_requests import BatchRequests


class V5Predictor(ScheduledStepPredictor):
    serve_requests = True

    def __init__(self, baseline, *, settings, out):
        super().__init__(baseline.model, baseline.hw, baseline.config)
        m = self.model
        hf = m.hf_config
        if hasattr(hf, "to_dict"):
            hf = hf.to_dict()
        check((m.hidden_size, m.num_hidden_layers, m.num_attention_heads, m.head_dim,
               m.num_key_value_heads, m.vocab_size, m.torch_dtype, m.attention_arch) ==
              (4096, 36, 32, 128, 8, 151936, "bfloat16", "MHA")
              and hf.get("intermediate_size") == 12288 and not hf.get("tie_word_embeddings", False)
              and all(getattr(self.config, a) == 1 for a in
                      ("tp_size", "pp_size", "cp_size", "dp_size", "ep_size")),
              "v5 requires single-rank Qwen3-8B BF16")
        cls = BatchRequests if "requests" in settings else SingleRequest
        self.request = cls(settings, out)
        self.online_slots = []

    def seed_prefix(self, scheduler):
        """Install one existing KV prefix in the real scheduler allocator and radix tree."""
        q=self.request
        if not q.prefix:
            return
        from array import array
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        pool=scheduler.token_to_kv_pool_allocator
        cache=scheduler.tree_cache
        check(not cache.disable and cache.page_size==1,"expected one-token radix pages")
        slots=pool.alloc(q.prefix)
        check(slots is not None, "cannot allocate logical prefix slots")
        q.bind_prefix(slots.tolist())
        key=RadixKey(array("q",q.prefix_ids))
        inserted=cache.insert(InsertParams(key=key, value=slots))
        check(inserted.prefix_len==0, "unexpected existing prefix")

    def allow_prefill(self, rid, pending, now):
        return not isinstance(self.request,BatchRequests) or self.request.allow(rid,pending,now)

    def verify_history(self, batch):
        q=self.request
        if isinstance(q,BatchRequests):
            return q.verify_history(batch)
        if not q.prefix:
            return
        req,=batch.reqs
        if not q.steps:
            check(list(req.get_fill_ids()[:q.prefix])==q.prefix_ids, "wrong prefix tokens")
        mapping=batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx,:q.past]
        check(mapping.tolist()==list(q.prefix_slots)+self.online_slots,
              "scheduler changed a live prefix or KV slot")

    @property
    def last_end(self):
        return self.request.end

    def predict_infer_time(self, batch):
        raise RuntimeError("v5 requires scheduled tokens, KV slots and start time")

    def predict_step(self, batch, **kwargs):
        result = self.request.predict_step(batch, **kwargs)
        if self.request.prefix and not isinstance(self.request,BatchRequests):
            self.online_slots.extend(kwargs["kv_slots"])
        return result

    def retire_requests(self, request_ids):
        self.request.retire(request_ids)

    def close(self):
        self.request.close()

    def get_metrics(self):
        q = self.request
        writes=q.device.write_metrics if q.device else {}
        if isinstance(q,BatchRequests):
            if q.admission:
                writes.update(capacity_deferrals=q.admission.deferred,peak_live_kv_slots=q.admission.peak)
            return {"v5":dict(steps=q.steps,layers=q.layers,hbf_pages=q.pages,final_fs=q.end,
                              prefix_tokens=q.prefix,retired=q.retired,forwards=q.forwards,
                              requests=len(q.done),max_batch=q.max_batch,kernel_policy=q.settings["kernel_policy"],**writes)}
        return {"v5": dict(steps=q.steps, layers=q.layers, hbf_pages=q.pages,
                           final_fs=q.end, prefix_tokens=q.prefix, retired=q.retired, request_id=q.rid,**writes)}

    def reset_metrics(self):
        # start_profile 在请求前后各调用一次。中途重置必须终止 worker。
        q = self.request
        if q.steps and not q.retired:
            error = RuntimeError("profile reset before request retirement")
            q.abort(error)
            raise error

