"""BF16 operator and placement model. Times are ms, storage and traffic are bytes."""
import json
import numpy as np
from routes import CONTEXT

PEAK = 312e12
COMPUTE_EFF, BW_EFF = .65, .8
MODES = ('pure_hbm', 'hbm_replace_hbf', 'hbm_plus_hbf')
DEGREES = (1, 2, 4, 8, 16, 32)
OPS = ('qkv_proj', 'attention', 'o_proj', 'router', 'shared_expert', 'routed_experts',
       'comm', 'hbf_exposed_wait', 'dense_mlp', 'norm_residual', 'embedding', 'lm_head')
FIELDS = ('compute_ms', 'hbm_io_ms', 'hbf_io_ms', 'comm_ms', 'exposed_wait_ms',
          'total_ms', 'flops', 'hbm_bytes', 'hbf_bytes', 'hbf_useful_bytes', 'hbf_busy_ms')


class Deployment:
    def __init__(self, inputs, model, mode, phase, batch, n, reserve_prefetch=True):
        c = json.loads((inputs / f'{model}.json').read_text())
        self.model, self.mode, self.phase, self.batch, self.n = model, mode, phase, batch, n
        self.cap = (40 if mode == 'hbm_replace_hbf' else 80) * 10**9
        self.bw = (883 if mode == 'hbm_replace_hbf' else 1766) * 1e9
        self.h, self.v, self.layers = c['hidden_size'], c['vocab_size'], c['num_hidden_layers']
        self.k = c['num_experts_per_tok']
        self.mla = model == 'deepseek'
        self.dense = c.get('first_k_dense_replace', 0)
        self.ml = self.layers - self.dense
        self.e = c.get('num_experts', c.get('n_routed_experts'))
        self.local = self.e // n
        self.exp = 3 * self.h * c['moe_intermediate_size'] * 2
        self.shared = self.exp * c.get('n_shared_experts', 0) // n
        self.dense_bytes = 6 * self.h * c['intermediate_size'] // n
        self.heads = c['num_attention_heads'] // n
        self.norm_params = 2 * self.h
        if self.mla:
            qr, kr = c['q_lora_rank'], c['kv_lora_rank']
            rope, plain, val = c['qk_rope_head_dim'], c['qk_nope_head_dim'], c['v_head_dim']
            self.qa_out = qr + kr + rope + self.heads * (rope + 2 * plain + val)
            self.qkv = 2 * (self.h * (qr + kr + rope) +
                            self.heads * (qr * (plain + rope) + kr * (plain + val)))
            self.kv = 2 * (kr + rope)
            self.dot_dims = (kr + rope + kr) if phase == 'decode' else (plain + rope + val)
            self.o = 2 * self.heads * val * self.h
            self.norm_params += qr + kr
        else:
            dim = c['head_dim']
            kv_heads = max(1, c['num_key_value_heads'] // n)
            self.qa_out = (self.heads + 2 * kv_heads) * dim
            self.qkv = 2 * self.h * self.qa_out
            self.kv = 4 * kv_heads * dim
            self.dot_dims = 2 * dim
            self.o = 2 * self.heads * dim * self.h
            self.norm_params += 2 * dim
        self.router = 2 * self.e * self.h
        self.emb = 2 * self.h * self.v // n
        self.weight_fixed = (2 * self.emb + self.h * 2 + self.layers *
                             (self.qkv + self.o + self.norm_params * 2) +
                             self.ml * (self.router + self.shared) + self.dense * self.dense_bytes)
        length = CONTEXT + int(phase == 'decode')
        self.kv_bytes = self.layers * batch * length * self.kv
        self.workspace = 3758096384 + (0 if n == 1 else 358612992 if n == 2 else 411041792)
        fixed = self.weight_fixed + self.kv_bytes + self.workspace
        all_bytes = self.local * self.ml * self.exp
        self.backing = 0 if mode == 'pure_hbm' else all_bytes
        if fixed + all_bytes <= self.cap or mode == 'pure_hbm':
            self.slots = self.local
            self.scratch = 0
        else:
            # Reserve a complete layer's active expert working set before assigning cache slots.
            self.scratch = (min(self.local, self.tokens * self.k) +
                            (min(4,self.local) if reserve_prefetch else 0)) * self.exp
            self.slots = min(self.local, max(0, (self.cap-fixed-self.scratch) // (self.ml*self.exp)))
        self.alloc = fixed + self.slots * self.ml * self.exp + self.scratch
        self.fits = self.alloc <= self.cap and self.backing <= 512e9

    @property
    def tokens(self):
        return self.batch * (CONTEXT if self.phase == 'prefill' else 1)

    def layout(self):
        return dict(model=self.model, phase=self.phase, batch=self.batch, hardware=self.mode,
                    gpu_count=self.n, tp=self.n, ep=self.n, dp=1, capacity_fits=self.fits,
                    expert_slots_per_layer_rank=self.slots, experts_per_layer_rank=self.local,
                    fixed_weight_bytes_rank=self.weight_fixed, kv_bytes_rank=self.kv_bytes,
                    workspace_bytes_rank=self.workspace, staging_reserved_bytes_rank=self.scratch,
                    hbm_allocated_bytes_rank=self.alloc, hbm_capacity_bytes_rank=self.cap,
                    hbf_backing_bytes_rank=self.backing)

    def base_rows(self):
        # Last two rows of the layer dimension are the model input and output.
        a = np.zeros((self.layers + 2, len(OPS), len(FIELDS)))
        t, b, h = self.tokens, self.batch, self.h
        def roof(layer, op, flops, traffic):
            row = a[layer, OPS.index(op)]
            row[..., 0] = flops / (PEAK * COMPUTE_EFF) * 1000
            row[..., 1] = traffic / (self.bw * BW_EFF) * 1000
            row[..., 5] = np.maximum(row[..., 0], row[..., 1])
            row[..., 6], row[..., 7] = flops, traffic
        layers = slice(0, self.layers)
        moe = slice(self.dense, self.layers)
        roof(layers, 'qkv_proj', t*self.qkv, self.qkv + 2*t*(h+self.qa_out))
        pairs = t*(CONTEXT+1)/2 if self.phase == 'prefill' else b*(CONTEXT+1)
        kv_traffic = (t*self.kv*2 if self.phase == 'prefill' else b*(CONTEXT+2)*self.kv)
        # Prefill MLA materializes expanded K/V for attention. Decode uses latent KV.
        extra_kv = 2*t*self.heads*(192+128) if self.mla and self.phase == 'prefill' else 0
        roof(layers, 'attention', 2*pairs*self.heads*self.dot_dims,
             kv_traffic + extra_kv + 2*t*self.heads*self.dot_dims)
        roof(layers, 'o_proj', t*self.o, self.o + 2*t*(h+self.o//(2*h)))
        roof(moe, 'router', t*self.router, self.router + 2*t*(h+self.e))
        if self.shared:
            roof(moe, 'shared_expert', t*self.shared, self.shared+4*t*h + 4*t*self.shared//(6*h))
        if self.dense:
            roof(slice(0, self.dense), 'dense_mlp', t*self.dense_bytes,
                 self.dense_bytes + 4*t*h + 4*t*self.dense_bytes//(6*h))
        roof(layers, 'norm_residual', 12*t*h, 2*self.norm_params + 12*t*h)
        roof(self.layers, 'embedding', 0, 4*t*h)
        roof(self.layers+1, 'lm_head', b*self.emb + 5*b*h, self.emb + 2*b*(self.v//self.n+2*h)+2*h)
        if self.n > 1:
            # Hierarchical link simplified to the bottleneck rate per rank.
            bw = (300 if self.n <= 8 else 25)*1e9
            alpha = 0.010
            ar = 2*np.log2(self.n)*alpha + 2*(self.n-1)/self.n*(2*t*h)/bw*1000
            # TP attention output, plus dense/shared FFN reduction; routed EP combines via A2A.
            a[layers, 6, 3] = ar
            if self.shared or self.dense:
                a[layers, 6, 3] += ar
            a[self.layers, 6, 3] = ar
            a[self.layers+1, 6, 3] = np.log2(self.n)*alpha + 8*b*(self.n-1)/bw*1000
            a[:, 6, 5] = a[:, 6, 3]
        return a
