import torch


class AutoregressiveDecoder:
    def __init__(self, model, max_new_tokens_limit: int | None = None):
        self.model = model
        if max_new_tokens_limit is not None and max_new_tokens_limit < 0:
            raise ValueError("max_new_tokens_limit must be non-negative.")
        self.max_new_tokens_limit = max_new_tokens_limit
        self.reset()

    @torch.no_grad()
    def prefill(
        self, input_ids: torch.Tensor
    ) -> torch.Tensor:  # [B,T] → 下一 token 的 logits [B,V]
        if self._state != "EMPTY":
            raise RuntimeError("Call reset() before another prefill.")
        logits, new_kv = self.model(input_ids, use_cache=True)
        logits = logits[:, -1, :]
        self._past_kv = new_kv
        self._state = "READY"
        self._seq_len = input_ids.shape[1]
        return logits

    @torch.no_grad()
    def step(self, token: torch.Tensor) -> torch.Tensor:  # [B] 或 [B,1] → logits [B,V]
        if self._state != "READY":
            raise RuntimeError("Call prefill() before step().")
        if token.ndim == 1:
            token = token.unsqueeze(-1)
        if token.ndim != 2 or token.shape[1] != 1:
            raise ValueError("step expects one token per sample.")
        if (
            self.max_new_tokens_limit is not None
            and self._step_count >= self.max_new_tokens_limit
        ):
            raise RuntimeError("Maximum new token limit reached.")
        logits, new_kv = self.model(token, past_kv=self._past_kv, use_cache=True)
        self._past_kv = new_kv
        logits = logits[:, -1, :]
        self._seq_len += 1
        self._step_count += 1
        return logits

    def reset(self) -> None:
        self._past_kv = []
        self._seq_len = 0
        self._step_count = 0
        self._state = "EMPTY"

    @property
    def seq_len(self) -> int:
        return self._seq_len
