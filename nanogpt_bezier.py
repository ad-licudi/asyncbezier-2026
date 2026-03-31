"""
FORKED FROM ORIGINAL AT https://github.com/karpathy/nanoGPT/blob/master/model.py

Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
import curve_models
from torch.nn import Module, Parameter
import nanogpt
from bezier_networks import BezierModule

FIX_POINTS = [True, False, True]
FIXED_LAYER = [True, False, True]
EMBEDDING_LAYER = FIXED_LAYER
CLASSIFIER_LAYER = FIX_POINTS

class LayerNorm(curve_models.CurveModule[nanogpt.LayerNorm]):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, fix_points, bias=False):
        super().__init__(fix_points, ('weight','bias') if bias else ('weight',))
        self.ndim = ndim
        self.has_bias = bias

        for i, fixed in enumerate(self.fix_points):
            self.register_parameter(
                'weight_%d' % i,
                Parameter(torch.ones(ndim), requires_grad=not fixed)
            )
            if bias:
                self.register_parameter(
                    'bias_%d' % i,
                    Parameter(torch.zeros(ndim), requires_grad=not fixed)
                )

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_bends):
            getattr(self, 'weight_%d' % i).data = torch.ones(self.ndim)
            if self.has_bias:
                getattr(self, 'bias_%d' % i).data = torch.zeros(self.ndim)

    def forward(self, input, coeffs_t):
        weight_t = self.compute_weights_t(coeffs_t)[0]
        if self.has_bias:
            bias_t = self.compute_weights_t(coeffs_t)[1]
        else: bias_t = None
        return F.layer_norm(input, weight_t.shape, weight_t, bias_t, 1e-5)

class CausalSelfAttention(BezierModule[nanogpt.CausalSelfAttention]):

    def __init__(self, config, fix_points = FIX_POINTS):
        super().__init__(["c_attn", "c_proj"])
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = curve_models.Linear(config.n_embd, 3 * config.n_embd, fix_points, bias=config.bias)
        # output projection
        self.c_proj = curve_models.Linear(config.n_embd, config.n_embd, fix_points, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, coeffs_t):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x, coeffs_t).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y, coeffs_t))
        return y

class MLP(BezierModule[nanogpt.MLP]):

    def __init__(self, config, fix_points = FIX_POINTS):
        super().__init__(["c_fc", "c_proj"])
        self.c_fc    = curve_models.Linear(config.n_embd, 4 * config.n_embd, fix_points, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = curve_models.Linear(4 * config.n_embd, config.n_embd, fix_points, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, coeffs_t):
        x = self.c_fc(x, coeffs_t)
        x = self.gelu(x)
        x = self.c_proj(x, coeffs_t)
        x = self.dropout(x)
        return x

class Block(BezierModule[nanogpt.Block]):

    def __init__(self, config, fix_points = FIX_POINTS):
        super().__init__(["ln_1", "attn", "ln_2", "mlp"])
        self.ln_1 = LayerNorm(config.n_embd, fix_points, bias=config.bias)
        self.attn = CausalSelfAttention(config, fix_points = fix_points)
        self.ln_2 = LayerNorm(config.n_embd, fix_points, bias=config.bias)
        self.mlp = MLP(config, fix_points = fix_points)

    def forward(self, x, coeffs_t):
        x = x + self.attn(self.ln_1(x, coeffs_t), coeffs_t)
        x = x + self.mlp(self.ln_2(x, coeffs_t), coeffs_t)
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

class BezierModuleList:
    def __init__(self, modules):
        super(BezierModuleList, self).__init__() #type:ignore
        self.modules = modules
    
    def __iter__(self):
        return iter(self.modules)

    def set_params(self, modules: nn.ModuleList, idx: int = 0):
        for ours,theirs in zip(self.modules, modules):
            ours.set_params(theirs, idx)
    def set_local_params(self, local_net: nn.ModuleList):
        self.set_params(local_net, 2)
    def set_global_params(self, global_net: nn.ModuleList):
        self.set_params(global_net, 0)

    def set_endpoints(self, local_net: nn.ModuleList, global_net: nn.ModuleList):
        for ours,local_module,global_module in zip(self.modules, local_net, global_net):
            ours.set_endpoints(local_module, global_module)

    def get_control_points(self, orth: bool = True, idx: int = 1):
        points: list[torch.Tensor] = []
        for module in self.modules:
            points += module.get_control_points(orth, idx)
        return points
    
    def control_point_params(self, idx: int = 1):
        points: list[torch.Tensor] = []
        for module in self.modules:
            points += module.control_point_params(idx)
        return points

class GPT(BezierModule[nanogpt.GPT]):

    def __init__(self, config):
        super().__init__(["wte","wpe","h","ln_f","lm_head"])
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.wte = curve_models.Embedding(config.vocab_size, config.n_embd, EMBEDDING_LAYER)
        self.wpe = curve_models.Embedding(config.block_size, config.n_embd, EMBEDDING_LAYER)
        self.drop = nn.Dropout(config.dropout)
        n_frozen = min(config.n_layer // 2, 2)
        n_trainable = config.n_layer - n_frozen
        self.h = BezierModuleList([Block(config, EMBEDDING_LAYER) for _ in range(n_trainable)] + [Block(config, CLASSIFIER_LAYER) for _ in range(n_frozen)])
        self.ln_f = LayerNorm(config.n_embd, CLASSIFIER_LAYER, bias=config.bias)
        self.lm_head = curve_models.Linear(config.n_embd, config.vocab_size, CLASSIFIER_LAYER, bias=False)

        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.wte.weight_0 = self.lm_head.weight_0 # https://paperswithcode.com/method/weight-tying
        self.wte.weight_1 = self.lm_head.weight_1
        self.wte.weight_2 = self.lm_head.weight_2
        # HACK: weight tying could be much more elegant

        # HACK: we only ever init weights from endpoints, so we ignore
        # init all weights
        #self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        #for pn, p in self.named_parameters():
        #    if pn.endswith('c_proj.weight'):
        #        torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        print (list(self.state_dict().keys()))
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= 3 * self.wpe.weight_0.numel()
        return n_params

    def forward(self, idx, coeffs_t):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.wte(idx, coeffs_t) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.wpe(pos, coeffs_t) # position embeddings of shape (t, n_embd)
        #print (tok_emb.shape, pos_emb.shape)
        x = self.drop(tok_emb + pos_emb)
        for block in self.h:
            x = block(x, coeffs_t)
        x = self.ln_f(x, coeffs_t)

        logits = self.lm_head(x[:, [-1], :], coeffs_t) # note: using list [-1] to preserve the time dim
        return F.log_softmax(logits[:, -1, :], dim = -1)

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx